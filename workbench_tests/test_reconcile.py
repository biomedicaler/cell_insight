"""Read-only reconciliation evidence; no model, training or network service."""
from __future__ import annotations

import ctypes
from datetime import datetime, timedelta, timezone
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch
from uuid import uuid4

from workbench.contracts import (ControlAck, ControlFile, HeartbeatFile, IdentityFile,
                                LaunchFile, ResourceRequest, ResultFile, TaskState)
from workbench.processes.identity import ProcessObservation, ProcessState, observe_spawn
from workbench.processes.locks import SingletonLock
from workbench.processes import windows as native
from workbench.reconcile import inspect_attempt
from workbench.repository import ReleaseEvidence
from workbench.worker_io import AttemptFiles, EventWriter, launch_digest


ROOT = Path(__file__).resolve().parents[1]
NOW = datetime(2026, 12, 11, 0, 0, tzinfo=timezone.utc)
STAMP = NOW.isoformat().replace("+00:00", "Z")


class ReconcileTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(prefix="cellinsight reconcile ")
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name).resolve() / "workspace"
        self.task_id, self.nonce = str(uuid4()), str(uuid4())
        self.files = AttemptFiles(self.root, self.task_id, self.nonce)
        self.resource = ResourceRequest(requires_gpu=True, gpu_uuid=str(uuid4()))
        values = dict(schema_version=1, task_id=self.task_id, run_id=None,
                      attempt_nonce=self.nonce, kind="asset_prepare", created_at=STAMP,
                      executable=str(Path(sys.executable).resolve()), cwd=str(ROOT),
                      task_dir=str(self.files.directory), submission_path=str(self.files.path("submission.json")),
                      resource=self.resource.model_dump(mode="json"), config_digest=None)
        values["launch_digest"] = launch_digest(values)
        self.launch = LaunchFile(**values)
        self.identity = IdentityFile(schema_version=1, task_id=self.task_id, run_id=None,
            attempt_nonce=self.nonce, pid=333333, process_create_time="134000000000000001",
            executable=self.launch.executable, cwd=self.launch.cwd,
            launch_digest=self.launch.launch_digest, created_at=STAMP)
        self.payload = {"resource": self.resource.model_dump(mode="json"),
                        "prepared_launch": self.launch.model_dump(mode="json"),
                        "spawn_intent": {"created_at": STAMP, "attempt_nonce": self.nonce,
                                         "launch_digest": self.launch.launch_digest}}
        self.row = {"id": self.task_id, "run_id": None, "kind": "asset_prepare", "state": "QUEUED",
                    "attempt_nonce": self.nonce, "launch_digest": self.launch.launch_digest,
                    "worker_identity_json": self.identity.model_dump_json(),
                    "worker_pid": self.identity.pid, "process_create_time": self.identity.process_create_time,
                    "executable": self.identity.executable, "cwd": self.identity.cwd,
                    "stop_request_id": None}
        self.files.prepare(self.launch, {})
        self.files.claim_worker(self.identity)
        self.files.write_identity(self.identity)

    def row_value(self):
        return dict(self.row, payload_json=json.dumps(self.payload))

    def observe(self, *, state=ProcessState.EXITED, tree=True, code=None, **options):
        with patch("workbench.reconcile.inspect_worker", return_value=ProcessObservation(state)) as process, \
                patch("workbench.reconcile.job_tree_exited", return_value=tree) as job:
            observed = inspect_attempt(self.row_value(), self.root, owned_exit_code=code, now=NOW, **options)
        return observed, process, job

    def control(self, action="start", **options):
        control = ControlFile(schema_version=1, task_id=self.task_id, run_id=None,
            attempt_nonce=self.nonce, request_id=str(uuid4()), requested_at=STAMP, action=action, **options)
        self.payload.setdefault("control_requests", {})[control.request_id] = control.model_dump(mode="json")
        self.files.write_control(control)
        if action == "start":
            self.payload["start_control"] = control.model_dump(mode="json")
            self.files.claim_execution(control.request_id)
            self.row["state"] = "RUNNING"
        else:
            self.row["stop_request_id"] = control.request_id
        return control

    def ack(self, control, stage="applied", **options):
        ack = ControlAck(schema_version=1, task_id=self.task_id, run_id=None,
            attempt_nonce=self.nonce, request_id=control.request_id, action=control.action,
            mode=control.mode, stage=stage, timestamp=STAMP, **options)
        self.files.write_ack(ack)
        return ack

    def finish(self, *, outcome="success", count=2, **options):
        with EventWriter(self.files, self.launch) as events:
            for index in range(count):
                events.append("task.progress", {"value": index})
        result = ResultFile(schema_version=1, task_id=self.task_id, run_id=None,
                            attempt_nonce=self.nonce, outcome=outcome, finished_at=STAMP,
                            cleanup_complete=True, final_source_seq=count, **options)
        self.files.write_result(result)
        return result

    def test_without_attempt_is_unlaunched_and_does_not_touch_files(self):
        row = self.row_value()
        row["attempt_nonce"] = None
        with patch("workbench.reconcile.AttemptFiles") as files:
            observed = inspect_attempt(row, self.root)
        self.assertEqual(observed.status, "unlaunched")
        files.assert_not_called()

    def test_prepared_files_without_spawn_intent_are_conclusively_unlaunched(self):
        for filename in ("worker.claim", "identity.json"):
            self.files.path(filename).unlink()
        self.row.update(worker_identity_json="{}", worker_pid=None, process_create_time=None)
        self.payload.pop("spawn_intent")
        observed, process, job = self.observe()
        self.assertEqual(observed.status, "unlaunched")
        self.assertEqual(observed.release_evidence.kind, "never_spawned")
        process.assert_not_called()
        job.assert_not_called()

    def test_spawn_intent_without_process_evidence_is_blocked(self):
        for filename in ("worker.claim", "identity.json"):
            self.files.path(filename).unlink()
        self.row.update(worker_identity_json="{}", worker_pid=None, process_create_time=None)
        observed, process, job = self.observe()
        self.assertEqual(observed.status, "blocked")
        self.assertIsNone(observed.release_evidence)
        process.assert_not_called()
        job.assert_not_called()

    def test_malformed_spawn_intent_is_not_mistaken_for_no_spawn(self):
        self.payload["spawn_intent"] = {}
        observed, _, _ = self.observe()
        self.assertEqual(observed.status, "blocked")

    def test_terminal_never_spawned_receipt_recovers_crash_before_release(self):
        for filename in ("worker.claim", "identity.json"):
            self.files.path(filename).unlink()
        self.row.update(state="FAILED", worker_identity_json="{}", worker_pid=None, process_create_time=None)
        evidence = ReleaseEvidence(attempt_nonce=self.nonce, kind="never_spawned", checked_at=STAMP,
                                   reason="Original CreateProcess failed synchronously")
        self.payload["finalization"] = {"exit_evidence": evidence.model_dump(mode="json")}
        observed, process, job = self.observe()
        self.assertEqual(observed.status, "unlaunched")
        self.assertEqual(observed.release_evidence, evidence)
        process.assert_not_called()
        job.assert_not_called()
        self.files.claim_worker(self.identity)
        observed, _, _ = self.observe()
        self.assertEqual(observed.status, "blocked")
        self.assertIsNone(observed.release_evidence)

    def test_worker_claim_bridges_spawn_before_pid_registration(self):
        self.row.update(worker_identity_json="{}", worker_pid=None, process_create_time=None)
        observed, process, _ = self.observe(state=ProcessState.MATCHED)
        self.assertEqual(observed.status, "live")
        self.assertEqual(observed.identity, self.identity)
        self.assertTrue(observed.ready)
        process.assert_called_once()

    def test_spawn_registration_before_ready_is_preserved(self):
        self.row["worker_identity_json"] = "{}"
        self.payload["spawn_identity"] = self.identity.model_dump(mode="json")
        self.files.path("identity.json").unlink()
        observed, _, _ = self.observe(state=ProcessState.MATCHED)
        self.assertEqual(observed.status, "live")
        self.assertFalse(observed.ready)
        self.assertEqual(observed.identity.pid, self.identity.pid)

    def test_wrong_identity_or_launch_never_opens_process_or_job(self):
        self.row["worker_pid"] += 1
        observed, process, job = self.observe()
        self.assertEqual(observed.status, "blocked")
        process.assert_not_called()
        job.assert_not_called()

    def test_live_stale_heartbeat_is_unresponsive_not_interrupted(self):
        heartbeat = HeartbeatFile(schema_version=1, task_id=self.task_id, run_id=None,
            attempt_nonce=self.nonce, pid=self.identity.pid, heartbeat_seq=1, last_source_seq=0,
            timestamp=(NOW - timedelta(seconds=30)).isoformat())
        self.files.write_heartbeat(heartbeat)
        observed, _, job = self.observe(state=ProcessState.MATCHED)
        self.assertEqual(observed.status, "live")
        self.assertEqual(observed.health, "unresponsive")
        self.assertIsNone(observed.terminal_state)
        self.assertIsNone(observed.release_evidence)
        job.assert_not_called()

    def test_unknown_process_never_opens_job_or_releases(self):
        observed, _, job = self.observe(state=ProcessState.UNKNOWN)
        self.assertEqual(observed.status, "blocked")
        self.assertIsNone(observed.release_evidence)
        job.assert_not_called()

    def test_live_process_with_result_is_not_finalized(self):
        self.control()
        self.finish()
        observed, _, job = self.observe(state=ProcessState.MATCHED)
        self.assertEqual(observed.status, "live")
        self.assertIsNotNone(observed.result)
        self.assertIsNone(observed.terminal_state)
        job.assert_not_called()

    def test_root_exit_without_confirmed_job_exit_stays_blocked(self):
        for tree in (None, False):
            with self.subTest(tree=tree):
                observed, _, job = self.observe(tree=tree)
                self.assertEqual(observed.status, "blocked")
                self.assertIsNone(observed.release_evidence)
                job.assert_called_once_with(self.task_id, self.nonce)

    def test_success_needs_complete_events_root_and_tree_exit(self):
        self.control()
        self.finish()
        observed, _, _ = self.observe(code=0)
        self.assertEqual(observed.status, "exited")
        self.assertEqual(observed.terminal_state, TaskState.COMPLETED)
        self.assertTrue(observed.events_complete)
        self.assertTrue(observed.release_evidence.children_exited)

    def test_reused_pid_is_old_root_exit_not_new_process_ownership(self):
        self.control()
        self.finish()
        observed, _, job = self.observe(state=ProcessState.MISMATCH)
        self.assertEqual(observed.terminal_state, TaskState.COMPLETED)
        self.assertEqual(observed.process_state, ProcessState.MISMATCH)
        job.assert_called_once()

    def test_nonzero_exit_contradicts_success(self):
        self.control()
        self.finish()
        observed, _, _ = self.observe(code=91)
        self.assertEqual(observed.terminal_state, TaskState.FAILED)
        self.assertEqual(observed.error.code, "INVALID_FINAL_EVIDENCE")

    def test_missing_result_known_exit_failed_unknown_exit_interrupted(self):
        self.row["state"] = "RUNNING"
        observed, _, _ = self.observe(code=0)
        self.assertEqual(observed.terminal_state, TaskState.FAILED)
        observed, _, _ = self.observe()
        self.assertEqual(observed.terminal_state, TaskState.INTERRUPTED)
        self.row["state"] = "QUEUED"
        observed, _, _ = self.observe()
        self.assertEqual(observed.terminal_state, TaskState.FAILED)
        self.assertEqual(observed.error.code, "LAUNCH_ENDED")

    def test_success_without_db_start_authorization_is_failed(self):
        self.finish()
        observed, _, _ = self.observe()
        self.assertEqual(observed.terminal_state, TaskState.FAILED)

    def test_torn_or_wrong_sequence_cannot_complete(self):
        self.control()
        self.finish()
        original = self.files.path("events.jsonl").read_bytes()
        for broken in (original[:-1], original.replace(b'"source_seq":2', b'"source_seq":3'),
                       original.replace(self.nonce.encode(), str(uuid4()).encode())):
            with self.subTest(broken=broken[-50:]):
                self.files.path("events.jsonl").write_bytes(broken)
                observed, _, _ = self.observe()
                self.assertEqual(observed.terminal_state, TaskState.FAILED)
                self.assertFalse(observed.events_complete)

    def test_cancelled_requires_matching_persisted_request_and_applied_ack(self):
        self.control()
        stop = self.control("stop", mode="boundary", save_checkpoint=False)
        ack = self.ack(stop)
        self.finish(outcome="cancelled", stop_request_id=stop.request_id, stop_ack_at=ack.timestamp)
        observed, _, _ = self.observe()
        self.assertEqual(observed.terminal_state, TaskState.CANCELLED)
        self.files.path(f"ack/{stop.request_id}.applied.json").unlink()
        observed, _, _ = self.observe()
        self.assertEqual(observed.terminal_state, TaskState.FAILED)

    def test_late_old_boundary_ack_survives_force_upgrade(self):
        self.control()
        boundary = self.control("stop", mode="boundary", save_checkpoint=False)
        applied = self.ack(boundary)
        force = self.control("stop", mode="force", save_checkpoint=False)
        self.finish(outcome="cancelled", stop_request_id=boundary.request_id, stop_ack_at=applied.timestamp)
        observed, _, _ = self.observe()
        self.assertEqual(observed.terminal_state, TaskState.CANCELLED)
        self.assertEqual(observed.stop_ack.request_id, boundary.request_id)
        self.assertNotEqual(observed.stop_ack.request_id, force.request_id)

    def test_force_request_alone_is_not_forced_cancellation(self):
        self.row["state"] = "RUNNING"
        stop = self.control("stop", mode="force", save_checkpoint=False)
        observed, _, _ = self.observe()
        self.assertEqual(observed.terminal_state, TaskState.INTERRUPTED)
        self.payload["force_termination"] = {"request_id": stop.request_id, "attempt_nonce": self.nonce,
            "pid": self.identity.pid, "process_create_time": self.identity.process_create_time,
            "terminated_at": STAMP}
        observed, _, _ = self.observe()
        self.assertEqual(observed.terminal_state, TaskState.CANCELLED)
        self.payload["force_termination"]["pid"] += 1
        observed, _, _ = self.observe()
        self.assertEqual(observed.terminal_state, TaskState.FAILED)

    def test_unpersisted_disk_control_is_not_authorization(self):
        control = self.control()
        self.payload.pop("control_requests")
        self.payload.pop("start_control")
        observed, _, _ = self.observe(state=ProcessState.MATCHED)
        self.assertEqual(observed.status, "blocked")
        self.assertIsNone(observed.release_evidence)


@unittest.skipUnless(os.name == "nt", "Native process evidence requires Windows")
class ReconcileNativeTests(unittest.TestCase):
    def test_singleton_is_workspace_scoped_and_nonrecursive(self):
        with tempfile.TemporaryDirectory(prefix="cellinsight singleton ") as directory:
            first, same = SingletonLock(Path(directory).resolve()), SingletonLock(Path(directory).resolve())
            other = SingletonLock(Path(directory).resolve() / "other")
            try:
                self.assertTrue(first.acquire())
                self.assertEqual(first.handle_flags, 0)
                self.assertFalse(same.acquire())
                self.assertTrue(other.acquire())
            finally:
                other.release()
                same.release()
                first.release()
            self.assertTrue(same.acquire())
            same.release()

    def test_missing_or_empty_job_is_gone_and_access_error_is_unknown(self):
        task, nonce = str(uuid4()), str(uuid4())
        self.assertTrue(native.job_tree_exited(task, nonce))
        handle = native._CreateJob(None, f"Local\\CellInsightWorkbench.Worker.{task}.{nonce}")
        self.assertTrue(handle)
        try:
            self.assertTrue(native.job_tree_exited(task, nonce))
        finally:
            native._close(handle)
        with patch.object(native, "_OpenJob", return_value=None), patch("ctypes.get_last_error", return_value=5):
            self.assertIsNone(native.job_tree_exited(task, nonce))

    def test_spawn_identity_survives_fast_exit_through_original_handle(self):
        process = subprocess.Popen([sys.executable, "-B", "-c", "raise SystemExit(7)"],
            stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
            shell=False, close_fds=True, creationflags=subprocess.CREATE_NO_WINDOW)
        try:
            self.assertEqual(process.wait(timeout=5), 7)
            identity = observe_spawn(process, sys.executable)
            self.assertEqual(identity.pid, process.pid)
            self.assertTrue(identity.process_create_time.isdecimal())
            self.assertEqual(Path(identity.executable), Path(sys.executable).resolve())
        finally:
            process.wait(timeout=5)


if __name__ == "__main__":
    unittest.main()
