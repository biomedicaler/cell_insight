"""P1-04 real control actor with bounded fixed fake Workers, never training."""
from __future__ import annotations

import json
import os
from dataclasses import replace
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import unittest
import threading
from concurrent.futures import ThreadPoolExecutor
from uuid import uuid4

from workbench.contracts import HeartbeatFile, ProtocolError, ResourceRequest, TaskState
from workbench.repository import TrainSubmission, VersionConflict
from workbench.supervisor import Supervisor
from workbench.tasks import SupervisorUnavailable, TaskServiceUnavailable
from workbench.worker_io import AttemptFiles, config_digest

if os.name == "nt":
    from workbench.processes.identity import inspect, observe_spawn, terminate_verified
    from workbench.processes.windows import worker_creation_flags


ROOT = Path(__file__).resolve().parents[1]
HARNESS = ROOT / "workbench_tests" / "fixtures" / "protocol_worker.py"
FINGERPRINT = "a" * 64
TERMINAL = {TaskState.COMPLETED, TaskState.FAILED, TaskState.CANCELLED, TaskState.INTERRUPTED}


class BackendCrash(BaseException):
    """Bypass ordinary operation-error handling at a durable crash boundary."""


@unittest.skipUnless(os.name == "nt", "Supervisor integration requires Windows; skip is not validation")
class SupervisorTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(prefix="cellinsight supervisor ")
        self.workspace = Path(self.temporary.name).resolve() / "工作区 with spaces"
        self.supervisors = []
        self.processes = []
        self.spawned = []
        self.mode = "quick"
        self.gpu = ResourceRequest(requires_gpu=True, gpu_uuid=str(uuid4()))

    def tearDown(self):
        for supervisor in reversed(self.supervisors):
            supervisor.close()
        for process, identity, _ in self.processes:
            observation = inspect(identity)
            if observation.state == "matched":
                terminate_verified(identity, timeout=5)
            elif observation.state == "unknown":
                self.fail("Unable to establish fixture process identity during cleanup")
            process.wait(timeout=8)
            self.assertIn(inspect(identity).state, {"exited", "mismatch"})
        self.temporary.cleanup()

    def preflight(self, payload):
        return {"passed": True, "fingerprint": FINGERPRINT}

    def launch(self, launch, workspace):
        files = AttemptFiles(workspace, launch.task_id, launch.attempt_nonce)
        environment = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", PYTHONIOENCODING="utf-8")
        with files.path("stdout.log").open("ab", buffering=0) as out, files.path("stderr.log").open("ab", buffering=0) as err:
            process = subprocess.Popen(
                [sys.executable, "-B", "-u", str(HARNESS), str(workspace.root), launch.task_id,
                 launch.attempt_nonce, self.mode, "12"], cwd=ROOT, env=environment,
                stdin=subprocess.DEVNULL, stdout=out, stderr=err, shell=False, close_fds=True,
                creationflags=worker_creation_flags())
        identity = observe_spawn(process, launch.executable)
        self.processes.append((process, identity, files))
        self.spawned.append((launch.task_id, launch.attempt_nonce))
        return process

    def start(self, *, default_preflight=False, fault_hook=None, **options):
        options.setdefault("poll_interval", 0.03)
        supervisor = Supervisor(self.workspace, preflight=None if default_preflight else self.preflight,
                                launcher=self.launch, fault_hook=fault_hook, **options)
        self.supervisors.append(supervisor)
        supervisor.start()
        return supervisor

    def create(self, supervisor, *, priority=0, resource=None):
        resolved = {"fixture": True}
        return supervisor.call("create_train", submission=TrainSubmission(
            model_name="fake-model", pipeline_type="fake-pipeline", input_config=resolved,
            resolved_config=resolved, config_digest=config_digest(resolved), priority=priority,
            resource=resource or self.gpu), idempotency_key=str(uuid4()))

    def submit(self, supervisor, created):
        return supervisor.call("submit", task_id=created.task.id, expected_version=created.task.version)

    def wait_for(self, predicate, description, timeout=12):
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            value = predicate()
            if value:
                return value
            time.sleep(0.025)
        diagnostics = []
        for supervisor in self.supervisors:
            diagnostics.append(f"actor running={supervisor.running} failure={supervisor._failure!r}")
            try:
                with supervisor.database.read() as connection:
                    diagnostics.extend(str(dict(row)) for row in connection.execute(
                        "SELECT id,state,health,version,reserved_resource,error_json FROM tasks"))
            except Exception:
                pass
        for _, _, files in self.processes:
            if files.path("stderr.log").exists():
                diagnostics.append(files.path("stderr.log").read_text(encoding="utf-8", errors="replace")[-1200:])
        self.fail(description + "\n" + "\n".join(diagnostics))

    def wait_task(self, supervisor, task_id, predicate, description="task state"):
        def current():
            task = supervisor.repository.get_task(task_id)
            return task if predicate(task) else None
        return self.wait_for(current, description)

    def files(self, task):
        return AttemptFiles(self.workspace, task.id, task.attempt_nonce)

    def release(self, task):
        self.files(task).path("fixture.release.json").write_text('{"release":true}', encoding="utf-8")

    def control(self, supervisor, task_id, action, **kwargs):
        deadline = time.monotonic() + 3
        while time.monotonic() < deadline:
            task = supervisor.call("get_task", task_id=task_id)
            try:
                return supervisor.call(action, task_id=task_id, expected_version=task.version, **kwargs)
            except VersionConflict:
                continue
        self.fail("Repeated concurrent version changes prevented a control request")

    def crash_at(self, stage):
        observed = []
        def crash(point, task_id):
            if point == stage:
                observed.append(task_id)
                raise BackendCrash(stage)
        return crash, observed

    def test_normal_train_projection_completes_and_releases_reservation(self):
        supervisor = self.start()
        created = self.create(supervisor)
        queued = self.submit(supervisor, created)
        self.assertEqual(queued.state, TaskState.QUEUED)
        done = self.wait_task(supervisor, created.task.id,
                              lambda task: task.state in TERMINAL and task.reserved_resource is None)
        self.assertEqual(done.state, TaskState.COMPLETED)
        run = supervisor.repository.get_run(created.run.id)
        self.assertEqual(run.status, done.state)
        self.assertEqual(len(self.spawned), 1)
        states = [event.payload.get("to") for event in supervisor.repository.list_events(done.id)
                  if event.type == "task.state_changed"]
        self.assertEqual(states, ["CREATED", "PREFLIGHT", "QUEUED", "RUNNING", "FINALIZING", "COMPLETED"])
        self.assertTrue(self.files(done).path("execution.claim").exists())
        self.assertEqual(run.pipeline_run_id, "fixture-" + created.run.id)

    def test_read_snapshots_remain_responsive_during_reconciliation_but_writes_wait(self):
        supervisor = self.start()
        created = self.create(supervisor)
        entered, release = threading.Event(), threading.Event()
        original = supervisor._reconcile_all
        def blocked(**options):
            entered.set()
            if not release.wait(5):
                raise TimeoutError('Bounded fixture reconciliation was not released')
            return original(**options)
        supervisor._reconcile_all = blocked
        with ThreadPoolExecutor(max_workers=2) as callers:
            try:
                self.assertTrue(entered.wait(2))
                mutation = callers.submit(supervisor.call, 'cancel', task_id=created.task.id,
                    expected_version=created.task.version, request_id=str(uuid4()))
                reading = callers.submit(lambda: (
                    supervisor.call('get_task', task_id=created.task.id),
                    supervisor.call('list_tasks', limit=10),
                    supervisor.call('preflight_report', task_id=created.task.id)))
                task, listing, preflight = reading.result(timeout=1)
                self.assertEqual(task.state, TaskState.CREATED)
                self.assertEqual([item.id for item in listing], [created.task.id])
                self.assertEqual(preflight['state'], 'CREATED')
                self.assertFalse(mutation.done(), 'A mutation must still wait for its single writer')
            finally:
                release.set()
                supervisor._reconcile_all = original
            self.assertEqual(mutation.result(timeout=3).state, TaskState.CANCELLED)
        supervisor.close()
        with self.assertRaises(SupervisorUnavailable):
            supervisor.call('get_task', task_id=created.task.id)

    def test_singleton_rejects_second_backend_without_disrupting_owner(self):
        first = self.start()
        second = Supervisor(self.workspace, preflight=self.preflight, launcher=self.launch)
        self.supervisors.append(second)
        with self.assertRaises(SupervisorUnavailable):
            second.start()
        self.assertTrue(first.running)
        created = self.create(first)
        self.assertEqual(first.call("get_task", task_id=created.task.id).state, TaskState.CREATED)
        first.close()
        third = self.start()
        self.assertEqual(third.call("get_task", task_id=created.task.id).id, created.task.id)
        self.assertFalse(self.spawned)

    def test_default_preflight_unavailable_keeps_created_draft(self):
        supervisor = self.start(default_preflight=True)
        created = self.create(supervisor)
        with self.assertRaises(TaskServiceUnavailable) as unavailable:
            self.submit(supervisor, created)
        self.assertEqual(unavailable.exception.code, "PREFLIGHT_UNAVAILABLE")
        current = supervisor.call("get_task", task_id=created.task.id)
        self.assertEqual(current, created.task)
        self.assertFalse(self.spawned)
        self.assertEqual(len(supervisor.repository.list_events(current.id)), 1)

    def test_real_asgi_lifespan_rejects_unprepared_draft_without_launching(self):
        from fastapi.testclient import TestClient
        from workbench.app import AppSettings, create_app
        token = "supervisor_api_session_" + "a" * 40
        app = create_app(AppSettings(self.workspace, session_token=token, enable_task_management=True))
        supervisor = app.state.supervisor
        self.supervisors.append(supervisor)
        self.assertFalse(self.workspace.exists())
        with TestClient(app, base_url="http://127.0.0.1:8765", client=("127.0.0.1", 51000),
                        raise_server_exceptions=False) as client:
            self.assertTrue(supervisor.running)
            self.assertTrue(supervisor.database.path.is_file())
            health = client.get("/api/v1/health")
            self.assertEqual(health.status_code, 200, health.text)
            self.assertEqual(health.json()["stage"], "P1-13")
            self.assertTrue(health.json()["capabilities"]["task_management"])
            self.assertTrue(health.json()["capabilities"]["training_execution"])
            response = client.post("/api/v1/tasks", json={"model_name": "fake", "pipeline_type": "fake"})
            self.assertEqual(response.status_code, 401)
            headers = {"X-Workbench-Session": token, "Idempotency-Key": "metadata-draft"}
            response = client.post("/api/v1/tasks", headers=headers,
                                   json={"model_name": "fake", "pipeline_type": "fake"})
            self.assertEqual(response.status_code, 201, response.text)
            task = response.json()["task"]
            response = client.post(f"/api/v1/tasks/{task['id']}/submit", headers=headers,
                                   json={"expected_version": task["version"]})
            self.assertEqual(response.status_code, 202, response.text)
            self.wait_task(supervisor, task["id"], lambda current: current.state == TaskState.FAILED)
            current = client.get(f"/api/v1/tasks/{task['id']}", headers=headers)
            self.assertEqual(current.status_code, 200)
            self.assertEqual(current.json()["state"], "FAILED")
            self.assertIsNone(current.json()["attempt_nonce"])
        self.assertFalse(supervisor.running)
        self.assertFalse(self.spawned)
        self.assertEqual(supervisor.repository.get_task(task["id"]).state, TaskState.FAILED)

    def test_close_preserves_worker_and_new_supervisor_reassociates_without_spawn(self):
        self.mode = "wait"
        first = self.start()
        created = self.create(first)
        self.submit(first, created)
        task = self.wait_task(first, created.task.id, lambda task: task.state == TaskState.RUNNING)
        files = self.files(task)
        self.wait_for(lambda: files.path("fixture.executed.json").exists(), "fake executor entry")
        heartbeat = files.read_model("heartbeat.json", HeartbeatFile)
        first.close()
        self.wait_for(lambda: files.read_model("heartbeat.json", HeartbeatFile).heartbeat_seq > heartbeat.heartbeat_seq + 1,
                      "heartbeat continues after backend shutdown")
        self.assertEqual(inspect(self.processes[0][1]).state, "matched")
        second = self.start()
        observed = self.wait_task(second, task.id, lambda item: item.state == TaskState.RUNNING and item.health == "healthy")
        self.assertEqual(observed.attempt_nonce, task.attempt_nonce)
        self.assertEqual(len(self.spawned), 1)
        self.release(observed)
        done = self.wait_task(second, task.id, lambda item: item.state in TERMINAL and item.reserved_resource is None)
        self.assertEqual(done.state, TaskState.COMPLETED)

    def test_crash_windows_recover_same_attempt_without_duplicate_execution(self):
        base = self.workspace
        for stage in ("after_reserve", "after_spawn", "after_running", "after_finalizing"):
            with self.subTest(stage=stage):
                self.workspace = base / stage
                crash, hits = self.crash_at(stage)
                first = self.start(fault_hook=crash)
                created = self.create(first)
                before_count = len(self.spawned)
                self.submit(first, created)
                self.wait_for(lambda: not first.running, "injected backend crash at " + stage)
                self.assertEqual(hits, [created.task.id])
                record = first.repository.get_task(created.task.id)
                nonce = record.attempt_nonce
                self.assertIsNotNone(nonce)
                if stage == "after_reserve":
                    self.assertEqual(len(self.spawned), before_count)
                elif stage == "after_running":
                    self.assertEqual(record.state, TaskState.RUNNING)
                    self.assertFalse(self.files(record).path("execution.claim").exists())
                elif stage == "after_finalizing":
                    self.assertEqual(record.state, TaskState.FINALIZING)
                second = self.start()
                done = self.wait_task(second, created.task.id,
                                      lambda task: task.state in TERMINAL and task.reserved_resource is None)
                self.assertEqual(done.state, TaskState.COMPLETED)
                self.assertEqual(done.attempt_nonce, nonce)
                self.assertEqual(len(self.spawned), before_count + 1)
                states = [event.payload.get("to") for event in second.repository.list_events(done.id)
                          if event.type == "task.state_changed"]
                self.assertEqual(states.count("RUNNING"), 1)
                self.assertEqual(states.count("FINALIZING"), 1)
                self.assertEqual(states.count("COMPLETED"), 1)
                before_events = second.repository.list_events(done.id)
                second.close()
                third = self.start()
                self.assertEqual(third.repository.list_events(done.id), before_events)
                third.close()
        self.workspace = base

    def test_ambiguous_spawn_intent_blocks_resource_instead_of_respawning(self):
        crash, hits = self.crash_at("before_spawn")
        first = self.start(fault_hook=crash)
        created = self.create(first)
        self.submit(first, created)
        self.wait_for(lambda: not first.running, "crash after durable spawn intent")
        self.assertEqual(hits, [created.task.id])
        second = self.start()
        blocked = self.wait_task(second, created.task.id, lambda task: task.health == "blocked")
        self.assertEqual(blocked.state, TaskState.QUEUED)
        self.assertIsNotNone(blocked.reserved_resource)
        self.assertIsNotNone(blocked.attempt_nonce)
        self.assertFalse(self.spawned)
        competing = self.create(second)
        self.submit(second, competing)
        self.wait_for(lambda: second.call("get_task", task_id=competing.task.id).state == TaskState.QUEUED,
                      "competing task remains queued")
        self.assertIsNone(second.repository.get_task(competing.task.id).attempt_nonce)
        self.assertFalse(self.spawned)

    def test_queued_cancel_does_not_start_a_competing_worker(self):
        self.mode = "wait"
        supervisor = self.start()
        owner = self.create(supervisor)
        self.submit(supervisor, owner)
        running = self.wait_task(supervisor, owner.task.id, lambda task: task.state == TaskState.RUNNING)
        waiting = self.create(supervisor)
        self.submit(supervisor, waiting)
        cancelled = self.control(supervisor, waiting.task.id, "cancel", request_id=str(uuid4()))
        self.assertEqual(cancelled.state, TaskState.CANCELLED)
        self.assertIsNone(cancelled.attempt_nonce)
        self.assertEqual(len(self.spawned), 1)
        self.release(running)
        self.wait_task(supervisor, owner.task.id, lambda task: task.state == TaskState.COMPLETED)
        self.assertEqual(len(self.spawned), 1)

    def test_ready_worker_cancel_before_start_never_enters_executor(self):
        self.mode = "wait"
        crash, _ = self.crash_at("after_pid")
        first = self.start(fault_hook=crash)
        created = self.create(first)
        self.submit(first, created)
        self.wait_for(lambda: not first.running, "backend stops before ready authorization")
        queued = first.repository.get_task(created.task.id)
        files = self.files(queued)
        self.wait_for(lambda: files.path("identity.json").exists(), "Worker ready while backend absent")
        second = self.start(poll_interval=1.0)
        queued = second.repository.get_task(created.task.id)
        self.assertEqual(queued.state, TaskState.QUEUED)
        request_id = str(uuid4())
        requested = second.call("cancel", task_id=queued.id, expected_version=queued.version, request_id=request_id)
        self.assertEqual(requested.stop_request_id, request_id)
        done = self.wait_task(second, queued.id, lambda task: task.state in TERMINAL and task.reserved_resource is None)
        self.assertEqual(done.state, TaskState.CANCELLED)
        self.assertIsNone(done.started_at)
        self.assertIsNotNone(done.stop_ack_at)
        self.assertFalse(files.path("fixture.executed.json").exists())
        self.assertFalse(files.path("execution.claim").exists())

    def test_running_boundary_and_force_stop_have_distinct_confirmation(self):
        self.mode = "wait"
        supervisor = self.start()
        for mode in ("boundary", "force"):
            with self.subTest(mode=mode):
                created = self.create(supervisor)
                self.submit(supervisor, created)
                task = self.wait_task(supervisor, created.task.id, lambda task: task.state == TaskState.RUNNING)
                self.wait_for(lambda: self.files(task).path("fixture.executed.json").exists(), "executor entered before stop")
                request_id = str(uuid4())
                requested = self.control(supervisor, task.id, "stop", request_id=request_id,
                                         mode=mode, save_checkpoint=False)
                self.assertEqual(requested.stop_request_id, request_id)
                done = self.wait_task(supervisor, task.id, lambda task: task.state in TERMINAL and task.reserved_resource is None)
                self.assertEqual(done.state, TaskState.CANCELLED)
                if mode == "boundary":
                    self.assertIsNotNone(done.stop_seen_at)
                    self.assertIsNotNone(done.stop_ack_at)
                else:
                    self.assertIsNone(done.stop_ack_at)
                    self.assertIn("force_termination", supervisor.repository.payload(task.id))
                    self.assertFalse(self.files(task).path("result.json").exists())

    def test_gpu_queue_orders_priority_then_queued_time_and_keeps_single_reservation(self):
        self.mode = "wait"
        supervisor = self.start()
        owner = self.create(supervisor)
        self.submit(supervisor, owner)
        running = self.wait_task(supervisor, owner.task.id, lambda task: task.state == TaskState.RUNNING)
        low, first_high, second_high = [self.create(supervisor, priority=priority) for priority in (0, 5, 5)]
        for created in (low, first_high, second_high):
            self.submit(supervisor, created)
        self.assertEqual(len(self.spawned), 1)
        for expected in (first_high, second_high, low):
            self.release(running)
            running = self.wait_task(supervisor, expected.task.id, lambda task: task.state == TaskState.RUNNING,
                                     "stable-priority queue selection")
            with supervisor.database.read() as connection:
                self.assertEqual(connection.execute("SELECT count(*) FROM tasks WHERE reserved_resource IS NOT NULL").fetchone()[0], 1)
        self.release(running)
        self.wait_task(supervisor, low.task.id, lambda task: task.state == TaskState.COMPLETED and task.reserved_resource is None)
        self.assertEqual([task_id for task_id, _ in self.spawned], [owner.task.id, first_high.task.id, second_high.task.id, low.task.id])

    def test_exit_without_result_distinguishes_owned_exit_code_from_restart_unknown(self):
        self.mode = "wait"
        base = self.workspace
        for restart in (False, True):
            with self.subTest(restart=restart):
                self.workspace = base / str(restart)
                self.gpu = ResourceRequest(requires_gpu=True, gpu_uuid=str(uuid4()))
                first = self.start()
                created = self.create(first)
                self.submit(first, created)
                task = self.wait_task(first, created.task.id, lambda task: task.state == TaskState.RUNNING)
                self.wait_for(lambda: self.files(task).path("fixture.executed.json").exists(), "execution before external termination")
                if restart:
                    first.close()
                process, identity, _ = next(item for item in self.processes if item[2].task_id == task.id)
                self.assertTrue(terminate_verified(identity, timeout=5, exit_code=91))
                process.wait(timeout=5)
                supervisor = self.start() if restart else first
                done = self.wait_task(supervisor, task.id, lambda item: item.state in TERMINAL and item.reserved_resource is None)
                self.assertEqual(done.state, TaskState.INTERRUPTED if restart else TaskState.FAILED)
                self.assertFalse(self.files(task).path("result.json").exists())
                supervisor.close()
        self.workspace = base

    def test_exit_between_initial_poll_and_inspection_rechecks_owned_exit_code(self):
        from workbench.reconcile import inspect_attempt
        self.mode = "wait"
        raced = []
        decisions = []

        def exit_during_inspection(row, workspace, **kwargs):
            files = AttemptFiles(workspace, row["id"], row["attempt_nonce"])
            if row["state"] == "RUNNING" and files.path("fixture.executed.json").exists() and not raced:
                # Supervisor's initial Popen.poll has already reported None.
                # End the actual owned process now, before OS inspection, to
                # deterministically reproduce the observed race window.
                self.assertIsNone(kwargs["owned_exit_code"])
                process, identity, _ = next(item for item in self.processes if item[2].task_id == row["id"])
                self.assertTrue(terminate_verified(identity, timeout=5, exit_code=91))
                self.assertEqual(process.wait(timeout=5), 91)
                raced.append(row["id"])
            observation = inspect_attempt(row, workspace, **kwargs)
            if raced and observation.status == "exited":
                decisions.append((kwargs["owned_exit_code"], observation.terminal_state))
            return observation

        supervisor = self.start(inspector=exit_during_inspection)
        created = self.create(supervisor)
        self.submit(supervisor, created)
        done = self.wait_task(supervisor, created.task.id,
                              lambda task: task.state in TERMINAL and task.reserved_resource is None)
        self.assertEqual(raced, [created.task.id])
        self.assertEqual(decisions[0], (None, TaskState.INTERRUPTED))
        self.assertIn((91, TaskState.FAILED), decisions)
        self.assertEqual(done.state, TaskState.FAILED)
        self.assertEqual(supervisor.repository.task_record(done.id)["exit_code"], 91)
        self.assertFalse(self.files(done).path("result.json").exists())

    def test_unknown_identity_and_stale_heartbeat_do_not_release_live_worker(self):
        from workbench.reconcile import inspect_attempt
        self.mode = "wait"
        supervisor = self.start()
        created = self.create(supervisor)
        self.submit(supervisor, created)
        task = self.wait_task(supervisor, created.task.id, lambda item: item.state == TaskState.RUNNING)
        def blocked(row, workspace, **kwargs):
            observed = inspect_attempt(row, workspace, **kwargs)
            return replace(observed, status="blocked", health="blocked", release_evidence=None,
                           terminal_state=None, error=ProtocolError(code="RECONCILE_BLOCKED", message="Injected unknown identity"))
        supervisor.inspector = blocked
        blocked_task = self.wait_task(supervisor, task.id, lambda item: item.health == "blocked")
        self.assertEqual(blocked_task.state, TaskState.RUNNING)
        self.assertIsNotNone(blocked_task.reserved_resource)
        self.assertEqual(len(self.spawned), 1)
        self.assertEqual(inspect(self.processes[0][1]).state, "matched")
        def stale(row, workspace, **kwargs):
            observed = inspect_attempt(row, workspace, **kwargs)
            return replace(observed, health="unresponsive") if observed.status == "live" else observed
        supervisor.inspector = stale
        unresponsive = self.wait_task(supervisor, task.id, lambda item: item.health == "unresponsive")
        self.assertEqual(unresponsive.state, TaskState.RUNNING)
        self.assertIsNotNone(unresponsive.reserved_resource)
        self.assertEqual(len(self.spawned), 1)
        supervisor.inspector = None
        self.release(task)
        done = self.wait_task(supervisor, task.id, lambda item: item.state in TERMINAL and item.reserved_resource is None)
        self.assertEqual(done.state, TaskState.COMPLETED)


if __name__ == "__main__":
    unittest.main()
