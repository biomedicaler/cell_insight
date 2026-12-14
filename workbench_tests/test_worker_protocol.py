"""P1-03 real Windows processes with bounded, injected fake executors only."""
from __future__ import annotations

from dataclasses import replace
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import unittest
from uuid import uuid4

from workbench.contracts import (ControlAck, ControlFile, HeartbeatFile, IdentityFile,
                                 LaunchFile, ResourceRequest, ResultFile, WorkerEvent)
from workbench.paths import WorkspacePaths
from workbench.worker_io import AttemptFiles, config_digest, launch_digest

if os.name == "nt":
    from workbench.processes.identity import ProcessIdentity, inspect, observe, terminate_verified
    from workbench.processes.locks import ResourceLock
    from workbench.processes.windows import launch_worker, worker_creation_flags

ROOT = Path(__file__).resolve().parents[1]
FIXTURES = ROOT / "workbench_tests" / "fixtures"


def now():
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


@unittest.skipUnless(os.name == "nt", "P1-03 process protocol requires Windows; skipped is not validation")
class WorkerProtocolTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(prefix="cellinsight worker ")
        self.root = Path(self.temporary.name).resolve() / "工作区 with spaces"
        self.processes = []
        self.identities = []
        self.attempts = []

    def tearDown(self):
        # Kill only identities captured from this test's own creation handles.
        for identity in reversed(self.identities):
            observation = inspect(identity)
            if observation.state == "matched":
                terminate_verified(identity, timeout=5)
            elif observation.state == "unknown":
                self.fail("Cannot prove test process exit: " + str(observation.error))
        for process in self.processes:
            process.wait(timeout=8)
        for files, _ in self.attempts:
            for role in ("child", "grandchild", "spawn"):
                record = self.read_json(files.path("fixture_children") / (role + ".identity.json"))
                if record:
                    identity = ProcessIdentity(record["pid"], record["create_time"], record["exe"])
                    self.wait_for(lambda identity=identity: inspect(identity).state == "exited", "owned child exit")
        self.temporary.cleanup()

    def wait_for(self, predicate, description, timeout=10):
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            value = predicate()
            if value:
                return value
            time.sleep(0.025)
        logs = []
        for files, _ in self.attempts:
            path = files.path("stderr.log")
            if path.exists():
                logs.append(path.read_text(encoding="utf-8", errors="replace")[-1500:])
        self.fail("Timed out waiting for " + description + ": " + "\n".join(logs))

    @staticmethod
    def read_json(path):
        try:
            with Path(path).open(encoding="utf-8") as stream:
                return json.load(stream)
        except (FileNotFoundError, PermissionError, json.JSONDecodeError):
            return None

    @staticmethod
    def raw_json(path, value):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_name(path.name + ".fixture.tmp")
        temporary.write_text(json.dumps(value, ensure_ascii=False), encoding="utf-8")
        os.replace(temporary, path)

    def prepare(self, *, resource=None, train=False):
        task_id, nonce = str(uuid4()), str(uuid4())
        files = AttemptFiles(WorkspacePaths(self.root), task_id, nonce)
        submission = {"resolved_config": {"fixture": True}}
        values = dict(schema_version=1, task_id=task_id, run_id=str(uuid4()) if train else None,
                      attempt_nonce=nonce, kind="train" if train else "asset_prepare", created_at=now(),
                      executable=str(Path(sys.executable).resolve()), cwd=str(ROOT), task_dir=str(files.directory),
                      submission_path=str(files.path("submission.json")),
                      resource=(resource or ResourceRequest(requires_gpu=True, gpu_uuid=str(uuid4()))).model_dump(mode="json"),
                      config_digest=config_digest(submission["resolved_config"]) if train else None)
        values["launch_digest"] = launch_digest(values)
        launch = LaunchFile(**values)
        files.prepare(launch, submission)
        self.attempts.append((files, launch))
        return files, launch

    def spawn(self, files, launch, mode="wait", ready_timeout=8):
        environment = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", PYTHONIOENCODING="utf-8")
        with files.path("stdout.log").open("ab", buffering=0) as out, files.path("stderr.log").open("ab", buffering=0) as err:
            process = subprocess.Popen(
                [sys.executable, "-B", "-u", str(FIXTURES / "protocol_worker.py"),
                 str(self.root), launch.task_id, launch.attempt_nonce, mode, str(ready_timeout)],
                cwd=ROOT, env=environment, stdin=subprocess.DEVNULL, stdout=out, stderr=err,
                shell=False, close_fds=True, creationflags=worker_creation_flags(),
            )
        self.processes.append(process)
        self.identities.append(observe(process.pid))
        return process

    def ready(self, files):
        return self.wait_for(lambda: files.read_model("identity.json", IdentityFile, missing_ok=True), "Worker ready")

    def control(self, files, launch, action="start", **extra):
        control = ControlFile(schema_version=1, task_id=launch.task_id, run_id=launch.run_id,
                              attempt_nonce=launch.attempt_nonce, request_id=str(uuid4()),
                              action=action, requested_at=now(), **extra)
        files.write_control(control)
        return control

    def release(self, files):
        self.raw_json(files.path("fixture.release.json"), {"release": True})

    def result(self, files):
        return self.wait_for(lambda: files.read_model("result.json", ResultFile, missing_ok=True), "result")

    def events(self, files):
        return [WorkerEvent.model_validate_json(line) for line in files.path("events.jsonl").read_text(encoding="utf-8").splitlines()]

    def test_no_authorization_times_out_without_execution(self):
        files, launch = self.prepare()
        process = self.spawn(files, launch, ready_timeout=0.8)
        self.ready(files)
        result = self.result(files)
        self.assertEqual(result.outcome.value, "failed")
        self.assertTrue(result.cleanup_complete)
        self.assertFalse(files.path("fixture.executed.json").exists())
        self.assertNotEqual(process.wait(timeout=8), 0)

    def test_start_once_logs_heartbeat_and_complete_event_sequence(self):
        files, launch = self.prepare(train=True)
        process = self.spawn(files, launch, mode="logs")
        identity = self.ready(files)
        self.assertEqual(identity.attempt_nonce, launch.attempt_nonce)
        self.assertFalse(files.path("fixture.executed.json").exists())
        first = self.control(files, launch)
        self.wait_for(lambda: files.path("fixture.executed.json").exists(), "executor entry")
        before = files.read_model("heartbeat.json", HeartbeatFile)
        second = self.control(files, launch)
        acknowledgement = self.wait_for(
            lambda: files.read_model(f"ack/{second.request_id}.too_late.json", ControlAck, missing_ok=True),
            "second start rejection")
        self.assertEqual(acknowledgement.action, "start")
        self.wait_for(lambda: (hb := files.read_model("heartbeat.json", HeartbeatFile)).heartbeat_seq > before.heartbeat_seq,
                      "independent heartbeat growth")
        self.release(files)
        result = self.result(files)
        self.assertEqual(process.wait(timeout=8), 0)
        self.assertEqual(result.outcome.value, "success")
        self.assertTrue(result.cleanup_complete)
        self.assertIsNotNone(result.pipeline_run_id)
        events = self.events(files)
        self.assertEqual([event.source_seq for event in events], list(range(1, len(events) + 1)))
        self.assertEqual(result.final_source_seq, events[-1].source_seq)
        self.assertEqual(sum(event.payload.get("fixture") == "entered" for event in events), 1)
        for name, label in (("stdout.log", "STDOUT"), ("stderr.log", "STDERR")):
            log = files.path(name).read_text(encoding="utf-8")
            self.assertGreater(len(log), 512 * 1024)
            self.assertIn("中文日志 " + label + "_END", log)
        observation = self.read_json(files.path("fixture.before_result.json"))
        self.assertFalse(observation["pipeline_imported"])
        self.assertFalse(observation["torch_imported"])
        self.assertFalse(observation["sqlite_imported"])

    def test_unknown_launch_version_or_digest_never_executes(self):
        for field, invalid in (("schema_version", 2), ("launch_digest", "f" * 64)):
            with self.subTest(field=field):
                files, launch = self.prepare()
                value = launch.model_dump(mode="json")
                value[field] = invalid
                self.raw_json(files.path("launch.json"), value)
                process = self.spawn(files, launch, mode="quick")
                self.assertNotEqual(process.wait(timeout=8), 0)
                self.assertFalse(files.path("fixture.executed.json").exists())
                self.assertFalse(files.path("identity.json").exists())

    def test_wrong_control_nonce_or_version_cannot_authorize_execution(self):
        for field, invalid in (("attempt_nonce", str(uuid4())), ("schema_version", 2)):
            with self.subTest(field=field):
                files, launch = self.prepare()
                process = self.spawn(files, launch, ready_timeout=1.2)
                self.ready(files)
                control = dict(schema_version=1, task_id=launch.task_id, run_id=launch.run_id,
                               attempt_nonce=launch.attempt_nonce, request_id=str(uuid4()), action="start", requested_at=now())
                control[field] = invalid
                self.raw_json(files.path("control/" + control["request_id"] + ".json"), control)
                self.assertNotEqual(process.wait(timeout=8), 0)
                self.assertFalse(files.path("fixture.executed.json").exists())

    def test_config_digest_mismatch_is_rejected_before_ready(self):
        files, launch = self.prepare(train=True)
        self.raw_json(files.path("submission.json"), {"resolved_config": {"fixture": False}})
        process = self.spawn(files, launch, mode="quick")
        self.assertNotEqual(process.wait(timeout=8), 0)
        self.assertFalse(files.path("identity.json").exists())
        self.assertFalse(files.path("fixture.executed.json").exists())

    def test_complete_job_cleanup_precedes_result_publication(self):
        files, launch = self.prepare()
        process = self.spawn(files, launch, mode="children")
        self.ready(files)
        self.control(files, launch)
        children = self.wait_for(lambda: self.read_json(files.path("fixture.children_ready.json")), "fake child tree")
        self.assertEqual(len(children["children"]), 3)
        self.assertTrue(all(child["state"] == "matched" for child in children["children"]))
        self.assertEqual(children["job_handle_flags"] & 1, 0)
        self.release(files)
        result = self.result(files)
        before = self.read_json(files.path("fixture.before_result.json"))
        self.assertTrue(result.cleanup_complete, {"result": result.model_dump(mode="json"), "before": before})
        self.assertEqual(len(before["children"]), 3)
        self.assertTrue(all(child["state"] == "exited" for child in before["children"]), before)
        self.assertEqual(before["job_pids"], [process.pid])
        self.assertEqual(before["final_source_seq"], result.final_source_seq)
        self.assertEqual(process.wait(timeout=8), 0)

    def test_gpu_mutex_blocks_other_worker_but_cpu_uses_its_own_slot(self):
        resource = ResourceRequest(requires_gpu=True, gpu_uuid=str(uuid4()))
        first_files, first_launch = self.prepare(resource=resource)
        first = self.spawn(first_files, first_launch)
        self.ready(first_files)
        second_files, second_launch = self.prepare(resource=resource)
        second = self.spawn(second_files, second_launch, ready_timeout=1)
        self.assertNotEqual(second.wait(timeout=8), 0)
        self.assertEqual(self.result(second_files).error.code, "RESOURCE_BUSY")
        self.assertFalse(second_files.path("identity.json").exists())
        self.assertFalse(second_files.path("fixture.executed.json").exists())
        cpu_files, cpu_launch = self.prepare(resource=ResourceRequest())
        cpu = self.spawn(cpu_files, cpu_launch, mode="quick")
        self.ready(cpu_files)
        self.control(cpu_files, cpu_launch)
        self.assertEqual(self.result(cpu_files).outcome.value, "success")
        self.assertEqual(cpu.wait(timeout=8), 0)
        self.assertIsNone(first.poll())
        self.control(first_files, first_launch)
        self.release(first_files)
        self.assertEqual(self.result(first_files).outcome.value, "success")
        self.assertEqual(first.wait(timeout=8), 0)

    def test_os_identity_mismatch_cannot_terminate_ready_worker(self):
        files, launch = self.prepare()
        process = self.spawn(files, launch)
        self.ready(files)
        expected = self.identities[-1]
        forged = replace(expected, process_create_time=str(int(expected.process_create_time) + 1))
        self.assertEqual(inspect(forged).state, "mismatch")
        self.assertFalse(terminate_verified(forged))
        self.assertEqual(inspect(expected).state, "matched")
        self.control(files, launch)
        self.release(files)
        self.assertEqual(self.result(files).outcome.value, "success")
        self.assertEqual(process.wait(timeout=8), 0)

    def test_duplicate_worker_cannot_overwrite_the_attempt_owner(self):
        files, launch = self.prepare()
        owner = self.spawn(files, launch)
        self.ready(files)
        owner_identity = self.identities[-1]
        identity_bytes = files.path("identity.json").read_bytes()
        duplicate = self.spawn(files, launch, mode="quick")
        self.assertNotEqual(duplicate.wait(timeout=8), 0)
        self.assertEqual(files.path("identity.json").read_bytes(), identity_bytes)
        self.assertFalse(files.path("result.json").exists())
        self.assertEqual(inspect(owner_identity).state, "matched")
        self.control(files, launch)
        self.release(files)
        self.assertEqual(self.result(files).outcome.value, "success")
        self.assertEqual(owner.wait(timeout=8), 0)
        self.assertEqual(sum(event.payload.get("fixture") == "entered" for event in self.events(files)), 1)

    def test_forced_worker_exit_cleans_job_children_without_fabricated_result(self):
        files, launch = self.prepare()
        process = self.spawn(files, launch, mode="children")
        self.ready(files)
        root_identity = self.identities[-1]
        self.control(files, launch)
        children = self.wait_for(lambda: self.read_json(files.path("fixture.children_ready.json")), "child tree before force")
        self.assertTrue(terminate_verified(root_identity))
        self.assertNotEqual(process.wait(timeout=8), 0)
        for child in children["children"]:
            identity = ProcessIdentity(**child["identity"])
            self.wait_for(lambda identity=identity: inspect(identity).state == "exited", "Job killed exact child")
        self.assertFalse(files.path("result.json").exists())
        lock = ResourceLock(launch.resource.resource_key)
        self.assertTrue(lock.acquire())
        lock.release()

    def test_boundary_stop_acknowledgement_and_force_rejection_are_distinct(self):
        files, launch = self.prepare()
        process = self.spawn(files, launch)
        self.ready(files)
        self.control(files, launch)
        self.wait_for(lambda: files.path("fixture.executed.json").exists(), "executor entry")
        forced = self.control(files, launch, "stop", mode="force", save_checkpoint=False)
        self.wait_for(lambda: files.read_model(f"ack/{forced.request_id}.rejected.json", ControlAck, missing_ok=True),
                      "Worker force rejection")
        self.assertFalse(files.path(f"ack/{forced.request_id}.applied.json").exists())
        boundary = self.control(files, launch, "stop", mode="boundary", save_checkpoint=False)
        result = self.result(files)
        self.assertEqual(result.outcome.value, "cancelled")
        self.assertEqual(result.stop_request_id, boundary.request_id)
        self.assertIsNotNone(result.stop_ack_at)
        self.assertTrue(result.cleanup_complete)
        self.assertEqual(process.wait(timeout=8), 0)

    def test_executor_failure_is_recorded_without_success(self):
        files, launch = self.prepare()
        process = self.spawn(files, launch, mode="raise")
        self.ready(files)
        self.control(files, launch)
        result = self.result(files)
        self.assertEqual(result.outcome.value, "failed")
        self.assertIsNotNone(result.error)
        self.assertTrue(result.cleanup_complete)
        self.assertNotEqual(process.wait(timeout=8), 0)

    def test_saving_stop_without_checkpoint_does_not_claim_applied_cancellation(self):
        files, launch = self.prepare()
        process = self.spawn(files, launch)
        self.ready(files)
        self.control(files, launch)
        self.wait_for(lambda: files.path("fixture.executed.json").exists(), "executor entry")
        request = self.control(files, launch, "stop", mode="boundary", save_checkpoint=True)
        result = self.result(files)
        self.assertEqual(result.outcome.value, "failed")
        self.assertIsNone(result.stop_ack_at)
        self.assertFalse(files.path(f"ack/{request.request_id}.applied.json").exists())
        self.assertNotEqual(process.wait(timeout=8), 0)

    def test_product_cli_rejects_missing_frozen_training_input_without_training(self):
        files, launch = self.prepare(train=True)
        process = launch_worker(launch, self.root)
        self.processes.append(process)
        self.identities.append(observe(process.pid))
        self.ready(files)
        self.control(files, launch)
        result = self.result(files)
        self.assertEqual(result.outcome.value, "failed")
        self.assertEqual(result.error.code, "WORKER_FAILED")
        self.assertTrue(result.cleanup_complete)
        self.assertFalse(files.path("fixture.executed.json").exists())
        self.assertFalse(files.path("pipeline_runs").exists())
        self.assertFalse(any(event.type == "run.bound" for event in self.events(files)))
        self.assertNotEqual(process.wait(timeout=8), 0)

    def test_stop_before_authorization_has_consistent_ack_and_event(self):
        for save in (False, True):
            with self.subTest(save_checkpoint=save):
                files, launch = self.prepare(train=True)
                process = self.spawn(files, launch)
                self.ready(files)
                request = self.control(files, launch, "stop", mode="boundary", save_checkpoint=save)
                result = self.result(files)
                self.assertEqual(process.wait(timeout=8), 0)
                self.assertEqual(result.outcome.value, "cancelled")
                self.assertFalse(files.path("execution.claim").exists())
                self.assertFalse(files.path("fixture.executed.json").exists())
                ack = files.read_model(f"ack/{request.request_id}.applied.json", ControlAck)
                applied = [event for event in self.events(files) if event.type == "task.stop_acknowledged"]
                self.assertEqual(len(applied), 1)
                self.assertEqual(ack.checkpoint_status, "not_started")
                self.assertEqual(applied[0].payload["checkpoint_status"], ack.checkpoint_status)
                self.assertIsNone(ack.checkpoint_artifact_id)

    def test_malformed_executor_result_or_swallowed_stop_cannot_report_success(self):
        for mode in ("bad_result", "swallow_stop"):
            with self.subTest(mode=mode):
                files, launch = self.prepare()
                process = self.spawn(files, launch, mode=mode)
                self.ready(files)
                self.control(files, launch)
                if mode == "swallow_stop":
                    self.wait_for(lambda: files.path("fixture.executed.json").exists(), "executor entry")
                    self.control(files, launch, "stop", mode="boundary", save_checkpoint=False)
                result = self.result(files)
                self.assertEqual(result.outcome.value, "failed")
                self.assertIsNotNone(result.error)
                self.assertIsNone(result.pipeline_run_id)
                self.assertIsNone(result.run_dir)
                if mode == "swallow_stop":
                    self.assertEqual(result.error.code, "INVALID_EXECUTOR_RESULT")
                self.assertNotEqual(process.wait(timeout=8), 0)

    def test_parent_normal_and_forced_exit_do_not_stop_worker(self):
        for mode in ("normal", "forced"):
            with self.subTest(mode=mode):
                files, launch = self.prepare()
                environment = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", PYTHONIOENCODING="utf-8")
                with files.path("host.stdout.log").open("ab", buffering=0) as out, files.path("host.stderr.log").open("ab", buffering=0) as err:
                    host = subprocess.Popen(
                        [sys.executable, "-B", "-u", str(FIXTURES / "protocol_host.py"),
                         str(self.root), launch.task_id, launch.attempt_nonce, mode],
                        cwd=ROOT, env=environment, stdin=subprocess.DEVNULL, stdout=out, stderr=err,
                        shell=False, close_fds=True, creationflags=worker_creation_flags())
                self.processes.append(host)
                self.identities.append(observe(host.pid))
                receipt = self.wait_for(lambda: self.read_json(files.path("fixture.host_spawn.json")), "fake API spawn receipt")
                worker_identity = ProcessIdentity(**receipt["worker"])
                self.identities.append(worker_identity)
                self.ready(files)
                self.wait_for(lambda: files.path("fixture.host_ready.json").exists(), "fake API ready")
                if mode == "forced":
                    self.assertTrue(terminate_verified(ProcessIdentity(**receipt["host"])))
                host.wait(timeout=8)
                self.assertEqual(inspect(worker_identity).state, "matched")
                contender = ResourceLock(launch.resource.resource_key)
                self.assertFalse(contender.acquire())
                contender.release()
                before = files.read_model("heartbeat.json", HeartbeatFile)
                self.control(files, launch)
                self.wait_for(lambda: files.path("fixture.executed.json").exists(), "executor after parent exit")
                self.wait_for(lambda: (hb := files.read_model("heartbeat.json", HeartbeatFile)).heartbeat_seq > before.heartbeat_seq,
                              "heartbeat after parent exit")
                self.assertEqual(inspect(worker_identity).state, "matched")
                self.release(files)
                self.assertEqual(self.result(files).outcome.value, "success")
                self.wait_for(lambda: inspect(worker_identity).state == "exited", "orphan Worker natural exit")


if __name__ == "__main__":
    unittest.main()
