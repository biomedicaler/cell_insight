"""P1-00 integration cases. Run via windows_probe.py, not Pipeline test runner."""
from __future__ import annotations

import json
import errno
import os
from pathlib import Path
import sys
import time
import unittest
import uuid

from windows_probe import HERE, atomic_json, read_json, launch, wait_for, guarded_terminate
from windows_native import process_identity, is_alive, identity_match, terminate_verified


class EvidenceResult(unittest.TextTestResult):
    def __init__(self, *args):
        super().__init__(*args)
        self.evidence = []

    def record(self, test, status, error=None):
        value = {"case": test.id(), "status": status, "directory": str(test.directory),
                 "checks": test.checks, "cleanup": getattr(test, "cleanup", [])}
        if error:
            value["error"] = self._exc_info_to_string(error, test)
        atomic_json(test.directory / "case_result.json", value)
        self.evidence.append(value)

    def addSuccess(self, test):
        super().addSuccess(test)
        self.record(test, "PASS")

    def addFailure(self, test, err):
        super().addFailure(test, err)
        self.record(test, "FAIL", err)

    def addError(self, test, err):
        super().addError(test, err)
        self.record(test, "ERROR", err)


class LifecycleCase(unittest.TestCase):
    def __init__(self, methodName, root, mode, repetition):
        super().__init__(methodName)
        self.mode, self.repetition = mode, repetition
        self.directory = Path(root) / (f"{repetition:02d}_{mode}_{methodName} 中文 空格")
        self.checks = []

    def id(self):
        return f"{self._testMethodName}[{self.mode},repeat={self.repetition}]"

    def setUp(self):
        self.directory.mkdir()
        self.nonce = uuid.uuid4().hex
        self.lock_path = self.directory / "test-only-gpu-slot.lock"
        self.lock_path.write_bytes(b"0")
        self.processes, self.registered, self.fixture_dirs = [], [], []
        self.job_members = []
        self.cleanup = []

    def note(self, check, **evidence):
        self.checks.append({"check": check, "observed_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), **evidence})

    def register(self, identity):
        self.assertEqual(os.path.normcase(identity["exe"]), os.path.normcase(sys.executable))
        self.registered.append(dict(identity))
        return identity

    def spec(self, directory, nonce, timeout=12):
        directory.mkdir(exist_ok=True)
        self.fixture_dirs.append((directory, nonce))
        atomic_json(directory / "launch.json", {"nonce": nonce, "lock_path": str(self.lock_path), "start_timeout": timeout})

    def start_host(self, authorize=True, timeout=12):
        self.spec(self.directory, self.nonce, timeout)
        proc = self.launch_host()
        self.processes.append(proc)
        self.host = self.register(wait_for(lambda: read_json(self.directory / "host.identity.json"), "host identity"))
        self.worker = self.register(wait_for(lambda: read_json(self.directory / "identity.json"), "worker identity"))
        self.assertTrue(is_alive(self.worker))
        self.assertEqual(self.worker["job_handle_flags"] & 1, 0)
        self.assertEqual(self.worker["console_window"], 0)
        self.note("worker_ready", host=self.host, worker=self.worker)
        if authorize:
            atomic_json(self.directory / "start.json", {"nonce": self.nonce})
            started = wait_for(lambda: read_json(self.directory / "started.json"), "worker children start")
            self.children = [self.register(item) for item in started["children"]]
            # OS Job snapshots can include auxiliary console/runtime processes.
            # Observe all exact identities, but never control extras by PID alone.
            self.job_members = started["job_members"]
            expected_pids = {self.worker["pid"], *(item["pid"] for item in self.children)}
            self.assertTrue(expected_pids.issubset(set(started["job_pids"])))
            self.assertTrue(all(item["in_job"] for item in self.children))
            self.assertTrue(all(is_alive(item) for item in self.children))
            self.assertFalse(started["escape_attempt"]["allowed"])
            self.assertEqual(started["escape_attempt"]["winerror"], 5)
            wait_for(lambda: read_json(self.directory / "progress.json"), "progress")
            self.note("children_inside_worker_job", children=self.children, job_pids=started["job_pids"],
                      job_members=self.job_members, vanished_during_snapshot=started["vanished_during_snapshot"],
                      escape_attempt=started["escape_attempt"])
        return proc

    def launch_host(self):
        return launch(HERE / "windows_probe.py", ["--role", "host", "--directory", self.directory,
                                                 "--mode", self.mode], self.directory, "host")

    def check_blocked(self, label):
        directory = self.directory / label
        nonce = uuid.uuid4().hex
        self.spec(directory, nonce)
        proc = launch(HERE / "fixtures" / "fake_worker.py", [directory], directory, "worker")
        self.processes.append(proc)
        blocked = wait_for(lambda: read_json(directory / "blocked.json"), "contender must be blocked")
        proc.wait(timeout=8)
        self.assertEqual(proc.returncode, 0)
        self.assertEqual(blocked["nonce"], nonce)
        self.assertIn(blocked["errno"], {errno.EACCES, errno.EDEADLK})
        self.assertFalse((directory / "started.json").exists())
        self.note(label, lock_blocked=blocked, executed=False)

    def assert_exit_tree(self, normal):
        if normal:
            atomic_json(self.directory / "stop.json", {"nonce": self.nonce})
            wait_for(lambda: read_json(self.directory / "exit_intent.json"), "normal worker exit intent")
        else:
            self.assertTrue(guarded_terminate(self.worker, self.worker))
        wait_for(lambda: not is_alive(self.worker), "worker exit")
        wait_for(lambda: all(not is_alive(item) for item in self.children), "Job must clean all children")
        wait_for(lambda: all(not is_alive(item) for item in self.job_members), "Job must clean auxiliary members")
        self.note("worker_exit_and_job_cleanup", normal_exit=normal,
                  worker_alive=is_alive(self.worker), child_alive=[is_alive(item) for item in self.children],
                  job_member_alive=[is_alive(item) for item in self.job_members])
        directory = self.directory / "lock_after_release"
        nonce = uuid.uuid4().hex
        self.spec(directory, nonce)
        proc = launch(HERE / "fixtures" / "fake_worker.py", [directory], directory, "worker")
        self.processes.append(proc)
        winner = self.register(wait_for(lambda: read_json(directory / "identity.json"), "lock must become available"))
        self.assertTrue(is_alive(winner))
        self.note("lock_reacquired_after_cleanup", identity=winner)
        self.assertTrue(guarded_terminate(winner, winner))
        proc.wait(timeout=8)

    def parent_case(self, forced):
        host_proc = self.start_host()
        self.check_blocked("lock_before_parent_exit")
        if forced:
            self.assertTrue(guarded_terminate(self.host, self.host))
        else:
            atomic_json(self.directory / "host.exit.json", {"nonce": self.nonce})
            wait_for(lambda: read_json(self.directory / "host.exit_intent.json"), "host normal exit intent")
        host_proc.wait(timeout=8)
        self.observe_after_parent_exit(forced, host_proc.returncode)

    def observe_after_parent_exit(self, forced, host_exit_code):
        baseline = read_json(self.directory / "progress.json")["seq"]
        beat = read_json(self.directory / "heartbeat.json")["seq"]
        after = wait_for(lambda: (v if v and v["seq"] >= baseline + 3 else None)
                         if (v := read_json(self.directory / "progress.json")) else None, "progress after parent exit")
        wait_for(lambda: (v and v["seq"] > beat) if (v := read_json(self.directory / "heartbeat.json")) else False,
                 "heartbeat after parent exit")
        self.assertTrue(identity_match(self.worker))
        self.assertTrue(is_alive(self.worker))
        self.assertTrue(all(is_alive(item) for item in self.children))
        self.note("parent_exit_survival", forced=forced, host_exit_code=host_exit_code,
                  before_seq=baseline, after_seq=after["seq"], identity_unchanged=True,
                  child_alive=[is_alive(item) for item in self.children])
        adopter = launch(HERE / "windows_probe.py", ["--role", "adopt", "--directory", self.directory], self.directory, "adopter")
        self.processes.append(adopter)
        adopter.wait(timeout=8)
        adopted = read_json(self.directory / "adopt.json")
        self.assertTrue(adopted["matched"])
        self.assertEqual(adopted["worker_pid"], self.worker["pid"])
        self.assertFalse(adopted["spawned_worker"])
        self.note("new_host_observation", **adopted)
        self.check_blocked("lock_after_parent_exit")

        # Caller registration rejects application identity tampering before OS control.
        forged = dict(self.worker, nonce="wrong-nonce")
        self.assertFalse(guarded_terminate(forged, self.worker))
        self.assertTrue(is_alive(self.worker))
        # Native same-handle checks must also reject stale creation time / other PID.
        forged_time = dict(self.worker, create_time=str(int(self.worker["create_time"]) + 1))
        self.assertFalse(terminate_verified(forged_time))
        forged_pid = dict(self.worker, pid=self.children[0]["pid"])
        self.assertFalse(terminate_verified(forged_pid))
        self.assertFalse(terminate_verified(dict(self.worker, exe="C:\\not-the-fixture\\python.exe")))
        with self.assertRaises(ValueError):
            terminate_verified({"pid": self.worker["pid"]})
        self.assertTrue(is_alive(self.worker))
        self.assertTrue(is_alive(self.children[0]))
        self.note("identity_rejections", bad_nonce=True, bad_create_time=True, substituted_pid=True,
                  bad_executable=True, pid_only=True, no_control_side_effect=True)

        atomic_json(self.directory / "freeze_heartbeat.json", {"nonce": self.nonce})
        frozen = wait_for(lambda: read_json(self.directory / "heartbeat_frozen.json"), "heartbeat frozen")
        baseline = read_json(self.directory / "progress.json")["seq"]
        self.check_blocked("lock_while_heartbeat_frozen")
        wait_for(lambda: (v and v["seq"] >= baseline + 3) if (v := read_json(self.directory / "progress.json")) else False,
                 "worker executes while heartbeat frozen")
        self.assertEqual(read_json(self.directory / "heartbeat.json")["seq"], frozen["seq"])
        self.note("stale_heartbeat_not_dead", heartbeat_seq=frozen["seq"], process_alive=is_alive(self.worker))
        for label in ("stdout", "stderr"):
            log = self.directory / ("worker." + label + ".log")
            data = log.read_bytes()
            self.assertGreater(len(data), 2 * 1024 * 1024)
            self.assertIn(("中文日志 " + label.upper() + "_END").encode(), data)
        self.note("redirected_large_logs", stdout_bytes=(self.directory / "worker.stdout.log").stat().st_size,
                  stderr_bytes=(self.directory / "worker.stderr.log").stat().st_size)
        self.assertTrue(all(is_alive(item) for item in self.children))
        self.assert_exit_tree(normal=not forced)
        events = [json.loads(line) for line in (self.directory / "events.jsonl").read_text().splitlines()]
        self.assertEqual([v["seq"] for v in events], list(range(1, len(events) + 1)))
        self.assertTrue(all(v["nonce"] == self.nonce for v in events))
        self.note("jsonl_contiguous", count=len(events))

    def test_parent_normal_exit(self):
        self.parent_case(forced=False)

    def test_parent_forced_exit(self):
        self.parent_case(forced=True)

    def test_unauthorized_timeout(self):
        host_proc = self.start_host(authorize=False, timeout=2.5)
        atomic_json(self.directory / "start.json", {"nonce": "wrong-start-token"})
        atomic_json(self.directory / "host.exit.json", {"nonce": self.nonce})
        host_proc.wait(timeout=8)
        timeout = wait_for(lambda: read_json(self.directory / "timeout.json"), "ready timeout without valid authorization")
        wait_for(lambda: not is_alive(self.worker), "unauthorized worker exit")
        self.assertFalse(timeout["executed"])
        self.assertFalse((self.directory / "started.json").exists())
        self.assertFalse((self.directory / "events.jsonl").exists())
        self.note("unauthorized_never_executes", timeout=timeout)

    def test_outer_job_negative_control(self):
        host_proc = self.start_host()
        self.assertTrue(self.worker["inherited_job"])
        atomic_json(self.directory / "host.exit.json", {"nonce": self.nonce})
        host_proc.wait(timeout=8)
        wait_for(lambda: not is_alive(self.worker), "outer Job must kill non-breakaway worker")
        wait_for(lambda: all(not is_alive(item) for item in self.children), "outer Job descendant cleanup")
        wait_for(lambda: all(not is_alive(item) for item in self.job_members), "outer Job auxiliary member cleanup")
        self.note("negative_control", hidden_window_is_not_job_detachment=True, worker_killed_by_outer_job=True)

    def tearDown(self):
        # Collect only files under this case's created directories and expected nonces.
        for directory, nonce in self.fixture_dirs:
            for name in ("identity.json", "worker.spawn.json", "child.identity.json", "grandchild.identity.json", "spawn.identity.json", "escape.identity.json"):
                value = read_json(directory / name)
                if value and value.get("nonce") == nonce:
                    if os.path.normcase(value["exe"]) == os.path.normcase(sys.executable):
                        self.registered.append(value)
        seen = set()
        for identity in self.registered:
            key = (identity["pid"], identity["create_time"])
            if key in seen:
                continue
            seen.add(key)
            if is_alive(identity):
                terminate_verified(identity)
                self.cleanup.append({"terminated_fixture": identity})
        for proc in self.processes:
            if proc.poll() is None:
                # Popen retains the original OS process handle; never PID-only kill.
                proc.terminate()
                self.cleanup.append({"terminated_owned_popen_handle": proc.pid})
            proc.wait(timeout=8)
        wait_for(lambda: all(not is_alive(item) for item in self.registered), "fixture cleanup verification")
        wait_for(lambda: all(not is_alive(item) for item in self.job_members), "auxiliary cleanup verification")
        atomic_json(self.directory / "cleanup.json", {"all_registered_exited": True, "actions": self.cleanup,
                    "identities": self.registered, "all_job_members_exited": True, "job_members": self.job_members})
