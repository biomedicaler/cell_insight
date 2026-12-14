"""Windows adapter checks: actual self identity/mutex plus isolated OS mocks.

These tests never assign the test runner to a kill Job or launch training.
Real hidden Worker/process-tree integration lives in test_worker_protocol.py.
"""
from __future__ import annotations

from contextlib import contextmanager
import ctypes
from dataclasses import replace
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
import unittest
from unittest.mock import patch
from uuid import uuid4

from workbench.contracts import IdentityFile, LaunchFile, ResourceRequest
from workbench.paths import WorkspacePaths
from workbench.processes import windows
from workbench.processes.identity import (ProcessIdentity, ProcessState, inspect, inspect_worker,
                                          observe, terminate_verified, terminate_worker)
from workbench.processes.locks import ResourceLock
from workbench.worker_io import AttemptFiles, launch_digest


ROOT = Path(__file__).resolve().parents[1]
NOW = "2026-12-11T00:00:00Z"


@contextmanager
def fake_handle(handle):
    yield handle


class ProcessAdapterTests(unittest.TestCase):
    def launch_fixture(self, workspace):
        task, nonce = str(uuid4()), str(uuid4())
        files = AttemptFiles(workspace, task, nonce)
        values = dict(schema_version=1, task_id=task, run_id=None, attempt_nonce=nonce,
                      kind="asset_prepare", created_at=NOW, executable=str(Path(sys.executable).resolve()),
                      cwd=str(ROOT), task_dir=str(files.directory), submission_path=str(files.path("submission.json")),
                      resource=ResourceRequest(), launch_digest="a" * 64)
        values["launch_digest"] = launch_digest(LaunchFile(**values))
        launch = LaunchFile(**values)
        files.prepare(launch, {"purpose": "metadata fixture only"})
        return launch, files

    def registration(self, launch):
        current = observe()
        return IdentityFile(schema_version=1, task_id=launch.task_id, run_id=launch.run_id,
                            attempt_nonce=launch.attempt_nonce, pid=current.pid,
                            process_create_time=current.process_create_time, executable=current.executable,
                            cwd=launch.cwd, launch_digest=launch.launch_digest, created_at=NOW)

    def test_live_self_identity_is_exact_and_mismatches_are_distinct(self):
        current = observe()
        self.assertEqual(current.pid, os.getpid())
        self.assertEqual(inspect(current).state, ProcessState.MATCHED)
        self.assertTrue(current.process_create_time.isdecimal())
        self.assertEqual(inspect(replace(current, process_create_time=str(int(current.process_create_time) + 1))).state,
                         ProcessState.MISMATCH)
        self.assertEqual(inspect(replace(current, executable=str(ROOT / "wrong.exe"))).state, ProcessState.MISMATCH)

    def test_pid_only_and_imprecise_creation_time_are_rejected(self):
        for values in ((True, "123", str(ROOT)), (1, 123.0, str(ROOT)), (1, "00123", str(ROOT)),
                       (1, str(2**64), str(ROOT)), (1, "123", "relative.exe")):
            with self.subTest(values=values), self.assertRaises(ValueError):
                ProcessIdentity(*values)
        with self.assertRaises(TypeError):
            terminate_verified(os.getpid())
        with self.assertRaises(ValueError):
            terminate_verified(observe())

    def test_access_denied_is_unknown_not_exited(self):
        current = observe()
        with patch.object(windows, "_opened_process", side_effect=PermissionError("access denied")):
            observed = inspect(current)
        self.assertEqual(observed.state, ProcessState.UNKNOWN)
        self.assertIn("access denied", observed.error)
        with patch.object(windows, "_opened_process", side_effect=ProcessLookupError("gone")):
            self.assertEqual(inspect(current).state, ProcessState.EXITED)

    def test_termination_verifies_and_controls_the_same_handle(self):
        expected = ProcessIdentity(123456, "134000000000000001", str(Path(sys.executable).resolve()))
        with patch.object(windows, "_opened_process", return_value=fake_handle(991)) as opened, \
                patch("workbench.processes.identity._running_handle", return_value=expected), \
                patch.object(windows, "_Terminate", return_value=True) as terminate, \
                patch.object(windows, "_Wait", return_value=windows.WAIT_OBJECT_0):
            self.assertTrue(terminate_verified(expected))
        opened.assert_called_once_with(expected.pid, windows.PROCESS_TERMINATE)
        terminate.assert_called_once_with(991, 91)
        with patch.object(windows, "_opened_process", return_value=fake_handle(992)), \
                patch("workbench.processes.identity._running_handle", return_value=replace(expected, process_create_time="134000000000000002")), \
                patch.object(windows, "_Terminate") as terminate:
            self.assertFalse(terminate_verified(expected))
            terminate.assert_not_called()

    def test_image_query_failure_needs_signaled_handle_to_prove_exit(self):
        expected = observe()
        for wait_result, expected_state in ((windows.WAIT_TIMEOUT, ProcessState.UNKNOWN),
                                            (windows.WAIT_OBJECT_0, ProcessState.EXITED)):
            with self.subTest(wait_result=wait_result), \
                    patch.object(windows, "_opened_process", return_value=fake_handle(991)), \
                    patch.object(windows, "_is_alive", return_value=True), \
                    patch("workbench.processes.identity._read_handle", side_effect=PermissionError("tearing down")), \
                    patch.object(windows, "_Wait", return_value=wait_result):
                self.assertEqual(inspect(expected).state, expected_state)

    def test_registered_protocol_identity_is_required_before_process_control(self):
        with tempfile.TemporaryDirectory(prefix="workbench process metadata ") as directory:
            launch, _ = self.launch_fixture(WorkspacePaths(Path(directory).resolve()))
            identity = self.registration(launch)
            self.assertEqual(inspect_worker(identity, identity, launch).state, ProcessState.MATCHED)
            for changes in ({"task_id": str(uuid4())}, {"attempt_nonce": str(uuid4())},
                            {"pid": identity.pid + 1}, {"process_create_time": "134000000000000002"},
                            {"executable": str(ROOT / "wrong.exe")}, {"cwd": str(ROOT.parent)},
                            {"launch_digest": "b" * 64}, {"host_boot_id": "different-boot"}):
                candidate = identity.model_copy(update=changes)
                with self.subTest(changes=changes), patch("workbench.processes.identity.terminate_verified") as terminate:
                    with self.assertRaises(ValueError):
                        terminate_worker(candidate, identity, launch)
                    terminate.assert_not_called()
            bad_launch = launch.model_copy(update={"launch_digest": "c" * 64})
            with self.assertRaises(ValueError):
                inspect_worker(identity, identity, bad_launch)

    def test_resource_mutex_excludes_duplicates_and_is_noninheritable(self):
        key = "gpu:" + str(uuid4())
        first, second, distinct = ResourceLock(key), ResourceLock(key), ResourceLock("gpu:" + str(uuid4()))
        try:
            self.assertTrue(first.acquire())
            self.assertEqual(first.handle_flags & windows.HANDLE_FLAG_INHERIT, 0)
            self.assertFalse(first.abandoned)
            self.assertFalse(second.acquire())
            self.assertFalse(second.acquired)
            self.assertTrue(distinct.acquire())
            first.release()
            self.assertTrue(second.acquire())
        finally:
            first.release()
            second.release()
            distinct.release()

    def test_resource_mutex_requires_owner_thread_to_release(self):
        lock = ResourceLock("gpu:" + str(uuid4()))
        lock.acquire()
        errors = []

        def wrong_owner():
            try:
                lock.release()
            except RuntimeError as error:
                errors.append(error)

        try:
            thread = threading.Thread(target=wrong_owner)
            thread.start()
            thread.join(5)
            self.assertFalse(thread.is_alive())
            self.assertEqual(len(errors), 1)
            self.assertTrue(lock.acquired)
        finally:
            lock.release()

    def test_resource_key_validation_and_cpu_gpu_names(self):
        self.assertNotEqual(ResourceLock("cpu:heavy").name, ResourceLock("gpu:" + str(uuid4())).name)
        for value in ("", "gpu:0", "cpu:any", "gpu:AAAAAAAA-AAAA-4AAA-8AAA-AAAAAAAAAAAA", "Local\\injection", None):
            with self.subTest(value=value), self.assertRaises((ValueError, TypeError, AttributeError)):
                ResourceLock(value)

    def test_creation_flags_require_breakaway_without_fallback(self):
        with patch.object(windows, "in_job", return_value=True):
            self.assertEqual(windows.worker_creation_flags(), subprocess.CREATE_NO_WINDOW | subprocess.CREATE_BREAKAWAY_FROM_JOB)
        with patch.object(windows, "in_job", return_value=False):
            self.assertEqual(windows.worker_creation_flags(), subprocess.CREATE_NO_WINDOW)

    def test_fixed_launcher_uses_files_and_validated_launch_not_arbitrary_argv(self):
        with tempfile.TemporaryDirectory(prefix="workbench launcher 中文 ") as directory:
            workspace = WorkspacePaths(Path(directory).resolve())
            launch, files = self.launch_fixture(workspace)
            with patch.object(windows, "worker_creation_flags", return_value=0x09000000), \
                    patch.object(windows.subprocess, "Popen") as popen:
                windows.launch_worker(launch, workspace)
            args, kwargs = popen.call_args
            self.assertEqual(args[0], [str(Path(sys.executable).resolve()), "-B", "-u", "-m", "workbench.worker",
                                       "--workspace", str(workspace.root), "--task-id", launch.task_id,
                                       "--attempt-nonce", launch.attempt_nonce])
            self.assertFalse(kwargs["shell"])
            self.assertTrue(kwargs["close_fds"])
            self.assertEqual(kwargs["creationflags"], 0x09000000)
            self.assertEqual(kwargs["stdin"], subprocess.DEVNULL)
            for name in ("stdout", "stderr"):
                self.assertEqual(Path(kwargs[name].name), files.path(name + ".log"))
            with patch.object(windows.subprocess, "Popen", side_effect=OSError("breakaway denied")) as popen:
                with self.assertRaisesRegex(OSError, "breakaway denied"):
                    windows.launch_worker(launch, workspace)
                self.assertEqual(popen.call_count, 1)
            wrong = launch.model_copy(update={"cwd": str(ROOT.parent)})
            with self.assertRaises(ValueError):
                windows.launch_worker(wrong, workspace)
            files.path("launch.json").write_text("{}", encoding="utf-8")
            with self.assertRaises(Exception), patch.object(windows.subprocess, "Popen") as popen:
                windows.launch_worker(launch, workspace)
            popen.assert_not_called()

    def test_job_cleanup_checks_same_handle_membership_before_termination(self):
        job = object.__new__(windows.WorkerJob)
        job.owner_pid, job._handle = os.getpid(), 801
        for membership in (True, False):
            with self.subTest(membership=membership), \
                    patch.object(job, "members", side_effect=[[job.owner_pid, 99999], [job.owner_pid]]), \
                    patch.object(windows, "_opened_process", return_value=fake_handle(901)), \
                    patch.object(windows, "_is_alive", return_value=True), \
                    patch.object(windows, "_in_job_handle", return_value=membership) as membership_check, \
                    patch.object(windows, "_Terminate", return_value=True) as terminate, \
                    patch.object(windows, "_Wait", return_value=windows.WAIT_OBJECT_0):
                self.assertTrue(job.cleanup_children())
                membership_check.assert_called_once_with(901, 801)
                if membership:
                    terminate.assert_called_once_with(901, 91)
                else:
                    terminate.assert_not_called()

    def test_job_cleanup_uncertainty_does_not_claim_completion(self):
        job = object.__new__(windows.WorkerJob)
        job.owner_pid, job._handle = os.getpid(), 801
        with patch.object(job, "members", return_value=[job.owner_pid, 99999]), \
                patch.object(windows, "_opened_process", side_effect=PermissionError("cannot confirm child")):
            self.assertFalse(job.cleanup_children(timeout=0.05))
            self.assertIn("cannot confirm", job.cleanup_error)


if __name__ == "__main__":
    unittest.main()
