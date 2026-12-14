"""P1-04 control transactions; only temporary SQLite and fictional identities."""
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import tempfile
import threading
import unittest
from unittest.mock import patch
from uuid import uuid4

from workbench.contracts import ControlAck, ControlFile, IdentityFile, LaunchFile, ResourceRequest, ResultFile, TaskState
from workbench.db import Database
from workbench.repository import (Conflict, IdempotencyConflict, ReleaseEvidence, Repository,
                                  TrainSubmission, VersionConflict)
from workbench.worker_io import config_digest, launch_digest


NOW = "2026-12-11T00:00:00Z"


class TaskRepositoryTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(prefix="cellinsight control transactions ")
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name).resolve()
        self.database = Database(self.root)
        self.database.initialize()
        self.repo = Repository(self.database)

    def create(self, priority=0):
        return self.repo.create_train(TrainSubmission(model_name="fake", pipeline_type="fake",
            resolved_config={"fixture": True}, config_digest=config_digest({"fixture": True}),
            priority=priority, resource=ResourceRequest()), idempotency_key=str(uuid4())).task

    def move(self, task, state, evidence=None):
        return self.repo.transition(task.id, expected_state=task.state, expected_version=task.version,
            expected_nonce=task.attempt_nonce, target=state, reason="fixture", exit_evidence=evidence)

    def queued(self, priority=0):
        task = self.move(self.create(priority), "PREFLIGHT")
        return self.repo.complete_preflight(task.id, expected_version=task.version,
                                            report={"validator": "fake"}, passed=True)

    def reserved(self):
        task = self.queued()
        nonce = str(uuid4())
        directory = self.root / "tasks" / task.id / "attempts" / nonce
        values = dict(schema_version=1, task_id=task.id, run_id=task.run_id, attempt_nonce=nonce,
                      kind="train", created_at=NOW, executable=str(self.root / "python.exe"), cwd=str(self.root),
                      task_dir=str(directory), submission_path=str(directory / "submission.json"),
                      resource=task.resource.model_dump(mode="json"), config_digest=config_digest({"fixture": True}))
        values["launch_digest"] = launch_digest(values)
        launch = LaunchFile(**values)
        task = self.repo.reserve(task.id, expected_version=task.version, attempt_nonce=nonce,
                                 launch_digest=launch.launch_digest, launch=launch)
        return task, launch

    def identity(self, task, launch, **changes):
        values = dict(schema_version=1, task_id=task.id, run_id=task.run_id, attempt_nonce=task.attempt_nonce,
                      pid=424242, process_create_time="134000000000000001", executable=launch.executable,
                      cwd=launch.cwd, launch_digest=launch.launch_digest, created_at=NOW)
        values.update(changes)
        return IdentityFile(**values)

    def ready(self):
        task, launch = self.reserved()
        task = self.repo.begin_spawn(task.id, expected_version=task.version, expected_nonce=task.attempt_nonce)
        identity = self.identity(task, launch)
        task = self.repo.bind_spawn_identity(task.id, expected_version=task.version, identity=identity)
        task = self.repo.record_identity(task.id, expected_version=task.version, identity=identity)
        return task, identity

    def running(self):
        task, identity = self.ready()
        task = self.repo.authorize_start(task.id, expected_version=task.version, expected_nonce=task.attempt_nonce)
        return task, identity

    def evidence(self, identity):
        return ReleaseEvidence(attempt_nonce=identity.attempt_nonce, kind="exited", checked_at=NOW,
            reason="fictional root and tree exit", pid=identity.pid, process_create_time=identity.process_create_time,
            root_exited=True, children_exited=True)

    def stop(self, task, mode="boundary", request_id=None, save=False):
        return self.repo.request_stop(task.id, expected_version=task.version, expected_nonce=task.attempt_nonce,
            request_id=request_id or str(uuid4()), mode=mode, save_checkpoint=save)

    def ack(self, task, request_id, stage="applied", mode="boundary", **extra):
        return ControlAck(schema_version=1, task_id=task.id, run_id=task.run_id, attempt_nonce=task.attempt_nonce,
                          request_id=request_id, action="stop", stage=stage, mode=mode, timestamp=NOW, **extra)

    def success(self, task):
        return ResultFile(schema_version=1, task_id=task.id, run_id=task.run_id, attempt_nonce=task.attempt_nonce,
            outcome="success", finished_at=NOW, cleanup_complete=True, final_source_seq=2,
            pipeline_run_id="fake-" + task.run_id, run_dir=str(self.root / "runs" / task.run_id))

    def test_preflight_report_and_projection_commit_together(self):
        task = self.move(self.create(), "PREFLIGHT")
        with patch.object(self.repo, "_event", side_effect=RuntimeError("late event failure")):
            with self.assertRaises(RuntimeError):
                self.repo.complete_preflight(task.id, expected_version=task.version, report={"source": "fake"}, passed=True)
        self.assertEqual(self.repo.get_task(task.id), task)
        self.assertEqual(self.repo.get_run(task.run_id).status, TaskState.PREFLIGHT)
        self.assertEqual(json.loads(self.repo.task_record(task.id)["preflight_report_json"]), {})
        failed = self.repo.complete_preflight(task.id, expected_version=task.version, report={"source": "fake"}, passed=False)
        self.assertEqual(failed.state, TaskState.FAILED)
        self.assertEqual(self.repo.task_record(task.id)["execution_outcome"], "failed")
        self.assertEqual(self.repo.complete_preflight(task.id, expected_version=task.version,
            report={"source": "fake"}, passed=False), failed)

    def test_task_listing_uses_stable_priority_queue_order_and_bounded_paging(self):
        low, high = self.queued(priority=1), self.queued(priority=9)
        draft = self.create(priority=10)
        self.assertEqual([item.id for item in self.repo.list_tasks(["QUEUED"])], [high.id, low.id])
        self.assertEqual([item.id for item in self.repo.list_tasks(limit=1)], [draft.id])
        self.assertEqual(self.repo.list_tasks([]), [])
        self.assertEqual([item.id for item in self.repo.list_tasks(["QUEUED"], offset=1)], [low.id])
        with self.assertRaises(ValueError):
            self.repo.list_tasks(limit=1001)

    def test_launch_reservation_and_spawn_fence_are_durable_and_single_use(self):
        task, launch = self.reserved()
        self.assertEqual(self.repo.payload(task.id)["prepared_launch"], launch.model_dump(mode="json"))
        self.assertNotIn("spawn_intent", self.repo.payload(task.id))
        barrier = threading.Barrier(2)

        def begin():
            repository = Repository(Database(self.root))
            barrier.wait(timeout=5)
            try:
                return repository.begin_spawn(task.id, expected_version=task.version, expected_nonce=task.attempt_nonce)
            except Conflict as error:
                return error
        with ThreadPoolExecutor(max_workers=2) as pool:
            results = [future.result(timeout=10) for future in [pool.submit(begin), pool.submit(begin)]]
        self.assertEqual(sum(isinstance(result, Conflict) for result in results), 1)
        current = self.repo.get_task(task.id)
        self.assertIn("spawn_intent", self.repo.payload(task.id))
        with self.assertRaises(Conflict):
            self.repo.begin_spawn(task.id, expected_version=current.version, expected_nonce=current.attempt_nonce)

    def test_spawn_registration_is_distinct_from_ready_and_rejects_reused_pid(self):
        task, launch = self.reserved()
        identity = self.identity(task, launch)
        task = self.repo.bind_spawn_identity(task.id, expected_version=task.version, identity=identity)
        row = self.repo.task_record(task.id)
        self.assertEqual(row["worker_identity_json"], "{}")
        self.assertEqual(self.repo.payload(task.id)["spawn_identity"], identity.model_dump(mode="json"))
        with self.assertRaises(Conflict):
            self.repo.record_identity(task.id, expected_version=task.version,
                identity=self.identity(task, launch, process_create_time="134000000000000002"))
        ready = self.repo.record_identity(task.id, expected_version=task.version, identity=identity)
        self.assertEqual(json.loads(self.repo.task_record(task.id)["worker_identity_json"]), identity.model_dump(mode="json"))
        self.assertEqual(ready.version, task.version + 1)

    def test_start_control_and_running_projection_are_atomic_and_replayable(self):
        task, _ = self.ready()
        with patch.object(self.repo, "_event", side_effect=RuntimeError("late event failure")):
            with self.assertRaises(RuntimeError):
                self.repo.authorize_start(task.id, expected_version=task.version, expected_nonce=task.attempt_nonce)
        self.assertEqual(self.repo.get_task(task.id), task)
        self.assertNotIn("start_control", self.repo.payload(task.id))
        self.assertEqual(self.repo.get_run(task.run_id).status, TaskState.QUEUED)
        running = self.repo.authorize_start(task.id, expected_version=task.version, expected_nonce=task.attempt_nonce)
        control = ControlFile.model_validate(self.repo.payload(task.id)["start_control"])
        self.assertEqual(control.action, "start")
        self.assertEqual(control.requested_at, running.started_at)
        self.assertEqual(self.repo.authorize_start(task.id, expected_version=task.version,
            expected_nonce=task.attempt_nonce), running)

    def test_queued_cancellation_fences_start_authorization(self):
        task, _ = self.ready()
        task = self.stop(task)
        with self.assertRaises(Conflict):
            self.repo.authorize_start(task.id, expected_version=task.version, expected_nonce=task.attempt_nonce)
        self.assertNotIn("start_control", self.repo.payload(task.id))

    def test_stop_request_idempotency_and_escalation_preserve_boundary_ack_history(self):
        task, identity = self.running()
        task = self.stop(task)
        boundary = task.stop_request_id
        replay = self.repo.request_stop(task.id, expected_version=1, expected_nonce=task.attempt_nonce,
            request_id=boundary, mode="boundary", save_checkpoint=False)
        self.assertEqual(replay, task)
        with self.assertRaises(IdempotencyConflict):
            self.repo.request_stop(task.id, expected_version=task.version, expected_nonce=task.attempt_nonce,
                request_id=boundary, mode="force", save_checkpoint=False)
        task = self.stop(task, mode="force")
        force = task.stop_request_id
        applied = self.ack(task, boundary)
        task = self.repo.observe_stop(task.id, expected_version=task.version, ack=applied)
        self.assertIsNone(task.stop_ack_at)
        self.assertEqual(task.stop_request_id, force)
        self.assertIn(boundary, self.repo.payload(task.id)["control_requests"])
        self.assertEqual(self.repo.payload(task.id)["control_acks"][boundary]["applied"], applied.model_dump(mode="json"))
        result = ResultFile(schema_version=1, task_id=task.id, run_id=task.run_id, attempt_nonce=task.attempt_nonce,
            outcome="cancelled", finished_at=NOW, cleanup_complete=True, final_source_seq=4,
            stop_request_id=boundary, stop_ack_at=applied.timestamp)
        task = self.move(task, "FINALIZING", self.evidence(identity))
        task = self.repo.finalize(task.id, expected_version=task.version, expected_nonce=task.attempt_nonce,
            target="CANCELLED", outcome="cancelled", result=result, exit_evidence=self.evidence(identity))
        self.assertEqual(task.state, TaskState.CANCELLED)

    def test_stop_observations_are_immutable_and_unknown_requests_are_rejected(self):
        task, _ = self.running()
        with self.assertRaises(Conflict):
            self.repo.observe_stop(task.id, expected_version=task.version, ack=self.ack(task, str(uuid4())))
        task = self.stop(task)
        ack = self.ack(task, task.stop_request_id, stage="seen")
        task = self.repo.observe_stop(task.id, expected_version=task.version, ack=ack)
        self.assertEqual(task.stop_seen_at, NOW)
        self.assertEqual(self.repo.observe_stop(task.id, expected_version=1, ack=ack), task)
        changed = ack.model_copy(update={"timestamp": "2026-12-11T00:00:01Z"})
        with self.assertRaises(Conflict):
            self.repo.observe_stop(task.id, expected_version=task.version, ack=changed)

    def test_saving_ack_without_checkpoint_is_preserved_for_execution_evidence_validation(self):
        task, _ = self.running()
        task = self.stop(task, save=True)
        # RUNNING means start was authorized, but the Worker may have received
        # stop before entering execution.claim. The DB cannot infer execution
        # from start_control; the file inspector owns that separate decision.
        ack = self.ack(task, task.stop_request_id, reason="Cancelled before execution; no checkpoint created")
        observed = self.repo.observe_stop(task.id, expected_version=task.version, ack=ack)
        self.assertEqual(observed.stop_ack_at, NOW)
        self.assertEqual(observed.state, TaskState.RUNNING)
        self.assertIsNotNone(observed.reserved_resource)
        self.assertEqual(self.repo.payload(task.id)["control_acks"][task.stop_request_id]["applied"], ack.model_dump(mode="json"))

    def test_force_request_alone_cannot_prove_cancellation(self):
        task, identity = self.running()
        task = self.stop(task, mode="force")
        task = self.move(task, "FINALIZING", self.evidence(identity))
        with self.assertRaises(Conflict):
            self.repo.finalize(task.id, expected_version=task.version, expected_nonce=task.attempt_nonce,
                target="CANCELLED", outcome="cancelled", exit_evidence=self.evidence(identity))
        self.assertEqual(self.repo.get_task(task.id), task)

    def test_force_receipt_matches_native_identity_and_never_fabricates_ack(self):
        task, identity = self.running()
        task = self.stop(task, mode="force")
        with self.assertRaises(Conflict):
            self.repo.record_force_termination(task.id, expected_version=task.version, expected_nonce=task.attempt_nonce,
                request_id=task.stop_request_id, pid=identity.pid + 1, process_create_time=identity.process_create_time, terminated_at=NOW)
        task = self.repo.record_force_termination(task.id, expected_version=task.version, expected_nonce=task.attempt_nonce,
            request_id=task.stop_request_id, pid=identity.pid, process_create_time=identity.process_create_time, terminated_at=NOW)
        self.assertIsNone(task.stop_ack_at)
        task = self.move(task, "FINALIZING", self.evidence(identity))
        done = self.repo.finalize(task.id, expected_version=task.version, expected_nonce=task.attempt_nonce,
            target="CANCELLED", outcome="cancelled", exit_code=91, exit_evidence=self.evidence(identity))
        self.assertEqual(done.state, TaskState.CANCELLED)
        self.assertIsNotNone(done.reserved_resource)

    def test_health_changes_do_not_create_versions_for_each_heartbeat_tick(self):
        task, _ = self.running()
        task = self.repo.set_health(task.id, expected_version=task.version, expected_nonce=task.attempt_nonce,
            health="unresponsive", reason="stale heartbeat", heartbeat_at=NOW)
        self.assertEqual(task.state, TaskState.RUNNING)
        self.assertIsNotNone(task.reserved_resource)
        same = self.repo.set_health(task.id, expected_version=task.version, expected_nonce=task.attempt_nonce,
            health="unresponsive", reason="stale heartbeat", heartbeat_at="2026-12-11T00:00:01Z")
        self.assertEqual(same.version, task.version)
        with self.assertRaises(VersionConflict):
            self.repo.set_health(task.id, expected_version=task.version - 1, expected_nonce=task.attempt_nonce,
                health="healthy", reason="heartbeat returned")

    def test_finalization_projects_binding_outcome_and_event_atomically_and_reenters(self):
        task, identity = self.running()
        task = self.move(task, "FINALIZING", self.evidence(identity))
        result = self.success(task)
        arguments = dict(expected_version=task.version, expected_nonce=task.attempt_nonce, target="COMPLETED",
                         outcome="success", result=result, exit_code=0, summary={"fixture": "complete"},
                         exit_evidence=self.evidence(identity))
        with patch.object(self.repo, "_event", side_effect=RuntimeError("late event failure")):
            with self.assertRaises(RuntimeError):
                self.repo.finalize(task.id, **arguments)
        self.assertEqual(self.repo.get_task(task.id), task)
        self.assertIsNone(self.repo.get_run(task.run_id).pipeline_run_id)
        done = self.repo.finalize(task.id, **arguments)
        before_events = self.repo.list_events(task.id)
        self.assertEqual(self.repo.finalize(task.id, **arguments), done)
        self.assertEqual(self.repo.list_events(task.id), before_events)
        self.assertEqual(self.repo.task_record(task.id)["execution_outcome"], "success")
        self.assertEqual(self.repo.get_run(task.run_id).pipeline_run_id, result.pipeline_run_id)
        self.assertEqual(self.repo.get_run(task.run_id).summary, {"fixture": "complete"})
        self.assertIsNotNone(done.reserved_resource)

    def test_success_result_cannot_override_nonzero_exit_or_wrong_attempt(self):
        task, identity = self.running()
        task = self.move(task, "FINALIZING", self.evidence(identity))
        for result, exit_code in ((self.success(task), 3), (self.success(task).model_copy(update={"attempt_nonce": str(uuid4())}), 0)):
            with self.subTest(exit_code=exit_code), self.assertRaises(Conflict):
                self.repo.finalize(task.id, expected_version=task.version, expected_nonce=task.attempt_nonce,
                    target="COMPLETED", outcome="success", result=result, exit_code=exit_code,
                    exit_evidence=self.evidence(identity))
        self.assertEqual(self.repo.get_task(task.id), task)

    def test_begin_finalizing_persists_exit_code_atomically_for_restart(self):
        task, identity = self.running()
        with patch.object(self.repo, "_event", side_effect=RuntimeError("late event failure")):
            with self.assertRaises(RuntimeError):
                self.repo.begin_finalizing(task.id, expected_version=task.version, expected_nonce=task.attempt_nonce,
                                          exit_code=91, exit_evidence=self.evidence(identity))
        self.assertEqual(self.repo.get_task(task.id), task)
        self.assertIsNone(self.repo.task_record(task.id)["exit_code"])
        task = self.repo.begin_finalizing(task.id, expected_version=task.version, expected_nonce=task.attempt_nonce,
                                         exit_code=91, exit_evidence=self.evidence(identity))
        restarted = Repository(Database(self.root))
        self.assertEqual(restarted.task_record(task.id)["exit_code"], 91)
        self.assertEqual(restarted.get_run(task.run_id).status, TaskState.FINALIZING)
        self.assertEqual(restarted.begin_finalizing(task.id, expected_version=task.version,
            expected_nonce=task.attempt_nonce, exit_code=91, exit_evidence=self.evidence(identity)), task)


if __name__ == "__main__":
    unittest.main()
