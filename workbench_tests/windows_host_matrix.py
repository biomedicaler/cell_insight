"""G0 real PowerShell + selected release launch contract; fake processes only.

Run with -B. --suite all repeats the baseline and the real-host cases.
Visible test-owned consoles are intentional; no existing window is controlled.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import time
import unittest
import uuid

from windows_probe import HERE, atomic_json, read_json, launch, wait_for, guarded_terminate
from windows_native import process_identity, in_job, is_alive, abi_sizes
from windows_console import (console_snapshot, install_close_recorder, close_verified_console,
                             window_exists, ProcessObservation)
from test_windows_lifecycle import LifecycleCase, EvidenceResult


def fixture_role(role, directory):
    directory = Path(directory)
    spec = read_json(directory / "shell_launch.json")
    nonce = spec["nonce"]
    if role == "shell-snapshot":
        shell = {**process_identity(os.getppid()), "nonce": nonce, "in_job": in_job(os.getppid())}
        atomic_json(directory / "shell.identity.json", shell)
        atomic_json(directory / "shell.console.json", console_snapshot())
        return
    refs = install_close_recorder(directory / (role + ".console_events.jsonl"), nonce)
    identity = {**process_identity(), "nonce": nonce, "in_job": in_job(), "parent_pid": os.getppid()}
    atomic_json(directory / (role + ".identity.json"), identity)
    atomic_json(directory / (role + ".console.json"), console_snapshot())
    if role == "release-launch":
        flags = subprocess.CREATE_NO_WINDOW | subprocess.CREATE_BREAKAWAY_FROM_JOB
        api = launch(HERE / "windows_probe.py", ["--role", "host", "--directory", directory,
                                               "--mode", "selected_launch"], directory, "api", flags)
        atomic_json(directory / "release.receipt.json", {"nonce": nonce, "api": process_identity(api.pid),
                    "api_flags": flags, "cwd": str(HERE), "single_launch": True})
        wait_for(lambda: read_json(directory / "identity.json"), "release worker ready")
        # Fault-injection latch only. The selected real launch contract returns
        # immediately after readiness; this latch lets tests kill that interval.
        request = "release.exit.json"
    else:
        request = "shell.exit.json"
    deadline = time.monotonic() + 40
    while time.monotonic() < deadline:
        control = read_json(directory / request)
        if control and control.get("nonce") == nonce:
            atomic_json(directory / (role + ".exit_intent.json"), {"nonce": nonce, "normal": True})
            return
        time.sleep(0.05)
    raise TimeoutError("Bounded console fixture deadline")


class HostCase(LifecycleCase):
    def setUp(self):
        super().setUp()
        self.observations = []
        self.console_owners = []

    def launch_host(self):
        spec = read_json(self.directory / "launch.json")
        spec["console_evidence"] = True
        atomic_json(self.directory / "launch.json", spec)
        shell_exe = Path(os.environ["SystemRoot"]) / "System32/WindowsPowerShell/v1.0/powershell.exe"
        atomic_json(self.directory / "shell_launch.json", {
            "nonce": self.nonce, "python": sys.executable, "probe": str(HERE / "windows_probe.py"),
            "host_matrix": str(Path(__file__).resolve()), "powershell": str(shell_exe),
        })
        flags = subprocess.CREATE_NEW_CONSOLE | subprocess.CREATE_BREAKAWAY_FROM_JOB
        console_exe = Path(os.environ["SystemRoot"]) / "System32/conhost.exe"
        command = [str(console_exe), str(shell_exe), "-NoLogo", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File",
                   str(HERE / "fixtures/powershell_host.ps1"), "-Directory", str(self.directory), "-Kind", self.mode]
        self.console_proc = subprocess.Popen(
            command,
            cwd=HERE, env=dict(os.environ, PYTHONDONTWRITEBYTECODE="1", PYTHONIOENCODING="utf-8"),
            shell=False, close_fds=True, creationflags=flags,
        )
        self.processes.append(self.console_proc)
        console_process = {**process_identity(self.console_proc.pid), "nonce": self.nonce,
                           "in_job": in_job(self.console_proc.pid)}
        self.assertFalse(console_process["in_job"], "Console Host still belongs to automation Job")
        atomic_json(self.directory / "console.launch.json", {"command": command, "flags": flags,
                    "cwd": str(HERE), "process": console_process})
        self.shell_identity = wait_for(lambda: read_json(self.directory / "shell.identity.json"), "PowerShell identity")
        self.shell_proc = ProcessObservation(self.shell_identity)
        self.observations.append(self.shell_proc)
        self.processes.append(self.shell_proc)
        self.assertFalse(self.shell_identity["in_job"], "PowerShell still belongs to automation Job")
        shell_console = wait_for(lambda: read_json(self.directory / "shell.console.json"), "PowerShell console")
        self.assertTrue(shell_console["visible"], "Not a visible classic console; cannot count ConPTY as this case")
        self.assertGreater(shell_console["hwnd"], 0)
        self.assertEqual(shell_console["class"], "ConsoleWindowClass")
        self.console_owners.append(shell_console["owner"])
        # Windows may report the attached client as the console HWND owner.
        # Both permitted identities here are processes created by this fixture.
        self.assertIn(shell_console["owner"]["pid"], {self.console_proc.pid, self.shell_identity["pid"]})
        expected_owner = console_process if shell_console["owner"]["pid"] == self.console_proc.pid else self.shell_identity
        self.assertEqual(shell_console["owner"]["create_time"], expected_owner["create_time"])
        atomic_json(self.directory / "shell.allow_api.json", {"nonce": self.nonce})
        host_id = self.register(wait_for(lambda: read_json(self.directory / "host.identity.json"), "API identity"))
        self.assertFalse(host_id["in_job"], "Selected API contract must be outside launcher Jobs")
        observation = ProcessObservation(host_id)
        self.observations.append(observation)
        if self.mode == "release":
            bridge = self.register(wait_for(lambda: read_json(self.directory / "release-launch.identity.json"), "bootstrap identity"))
            self.bridge = ProcessObservation(bridge)
            self.observations.append(self.bridge)
            self.processes.append(self.bridge)
            api_console = wait_for(lambda: read_json(self.directory / "host.console.json"), "hidden API console evidence")
            self.assertEqual(api_console["hwnd"], 0)
        self.note("real_shell", shell=self.shell_identity, console=shell_console, shell_flags=flags,
                  console_process=console_process, command=command,
                  version=read_json(self.directory / "powershell.version.json"), launch_kind=self.mode)
        return observation

    def close_console(self, role):
        snapshot = wait_for(lambda: read_json(self.directory / (role + ".console.json")), "current attached console")
        expected = self.register(wait_for(lambda: read_json(self.directory / (role + ".identity.json")), "attached recorder identity"))
        attached_pids = {v["pid"] for v in snapshot["attached"]}
        self.assertEqual(attached_pids, {self.shell_identity["pid"], expected["pid"]})
        self.assertNotIn(self.worker["pid"], attached_pids)
        self.assertTrue(is_alive(self.shell_identity))
        self.assertTrue(is_alive(expected))
        # Wrong application identity must never post a window-control message.
        self.assertFalse(close_verified_console(snapshot, self.nonce, "wrong-nonce"))
        self.assertTrue(close_verified_console(snapshot, self.nonce, self.nonce))
        def close_event():
            path = self.directory / (role + ".console_events.jsonl")
            if not path.exists():
                return None
            try:
                entries = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
            except (json.JSONDecodeError, PermissionError):
                return None
            return next((v for v in entries if v["event"] == 2 and v["nonce"] == self.nonce and v["pid"] == expected["pid"]), None)
        event = wait_for(close_event, "actual CTRL_CLOSE_EVENT=2")
        self.shell_proc.wait(timeout=12)
        self.console_proc.wait(timeout=12)
        wait_for(lambda: not is_alive(expected), "attached recorder exit")
        wait_for(lambda: not window_exists(snapshot["hwnd"]), "console window disappearance")
        wait_for(lambda: not is_alive(snapshot["owner"]), "console owner exit")
        self.note("real_console_closed", role=role, event=event, console=snapshot,
                  powershell_exit_code=self.shell_proc.returncode, conhost_exit_code=self.console_proc.returncode,
                  window_gone=True)

    def normal_shell_exit(self):
        observer = self.register(wait_for(lambda: read_json(self.directory / "console-wait.identity.json"), "return to PowerShell prompt"))
        snapshot = wait_for(lambda: read_json(self.directory / "console-wait.console.json"), "prompt console")
        atomic_json(self.directory / "shell.exit.json", {"nonce": self.nonce})
        self.shell_proc.wait(timeout=12)
        self.console_proc.wait(timeout=12)
        self.assertEqual(self.shell_proc.returncode, 0)
        wait_for(lambda: not is_alive(observer), "prompt helper exit")
        wait_for(lambda: not window_exists(snapshot["hwnd"]), "normally exited shell console gone")
        self.note("powershell_normal_exit", exit_code=0, conhost_exit_code=self.console_proc.returncode, window_gone=True)

    def stop_api(self, api, forced):
        if forced:
            self.assertTrue(api.terminate())
        else:
            atomic_json(self.directory / "host.exit.json", {"nonce": self.nonce})
        api.wait(timeout=12)
        self.assertEqual(api.returncode, 91 if forced else 0)

    def host_case(self, action):
        api = self.start_host()
        self.assertFalse(self.worker["inherited_job"])
        self.check_blocked("lock_before_parent_exit")
        if self.mode == "terminal":
            if action == "console":
                self.close_console("host")
                api.wait(timeout=12)
            else:
                self.stop_api(api, forced=action == "force")
                self.normal_shell_exit()
            forced = action != "normal"
        else:
            if action == "bootstrap_console":
                self.close_console("release-launch")
                self.bridge.wait(timeout=12)
            else:
                if action == "bootstrap_force":
                    self.assertTrue(self.bridge.terminate())
                    self.bridge.wait(timeout=12)
                else:
                    atomic_json(self.directory / "release.exit.json", {"nonce": self.nonce})
                    self.bridge.wait(timeout=12)
                    self.assertEqual(self.bridge.returncode, 0)
                wait_for(lambda: read_json(self.directory / "powershell.returned.json"), "one-shot entry returned")
                self.close_console("console-wait")
            baseline = read_json(self.directory / "progress.json")["seq"]
            wait_for(lambda: (v and v["seq"] >= baseline + 3) if (v := read_json(self.directory / "progress.json")) else False,
                     "progress after release entry and console disappeared")
            self.assertTrue(is_alive(self.host))
            self.assertTrue(is_alive(self.worker))
            self.assertTrue(all(is_alive(v) for v in self.children))
            self.check_blocked("lock_after_launcher_console_exit")
            self.note("release_entry_independence", bootstrap_exit=self.bridge.returncode,
                      api_alive=True, worker_alive=True, child_alive=[is_alive(v) for v in self.children],
                      receipt=read_json(self.directory / "release.receipt.json"), action=action)
            forced = action != "normal"
            self.stop_api(api, forced=forced)
        self.observe_after_parent_exit(forced, api.returncode)

    def test_api_normal(self):
        self.host_case("normal")

    def test_api_force(self):
        self.host_case("force")

    def test_console_close(self):
        self.host_case("console")

    def test_bootstrap_force(self):
        self.host_case("bootstrap_force")

    def test_bootstrap_console_close(self):
        self.host_case("bootstrap_console")

    def tearDown(self):
        try:
            for role in ("release-launch", "console-wait"):
                value = read_json(self.directory / (role + ".identity.json"))
                if value and value.get("nonce") == self.nonce:
                    self.register(value)
            super().tearDown()
            wait_for(lambda: all(not is_alive(v) for v in self.console_owners), "test-owned console processes exit")
            self.assertEqual(self.cleanup, [], "Passing host scenarios must not rely on teardown kills")
            self.note("host_fixture_cleanup", shell_exited=True, console_owners_exited=True)
        finally:
            for observation in self.observations:
                observation.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--role", choices=("run", "shell-snapshot", "release-launch", "console-wait"), default="run")
    parser.add_argument("--directory")
    parser.add_argument("--output")
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--suite", choices=("all", "hosts", "baseline"), default="all")
    args = parser.parse_args()
    if args.role != "run":
        fixture_role(args.role, args.directory)
        return
    if args.repeats < 1:
        parser.error("repeats must be positive")
    root = (Path(args.output) if args.output else Path(os.environ["LOCALAPPDATA"]) /
            "CellInsightWorkbenchValidation" / ("host_g0_" + uuid.uuid4().hex)).resolve()
    root.mkdir(parents=True, exist_ok=False)
    hashes = {str(p.relative_to(HERE)): hashlib.sha256(p.read_bytes()).hexdigest()
              for p in sorted(HERE.rglob("*")) if p.suffix in (".py", ".ps1")}
    environment = {"python": sys.version, "executable": sys.executable, "platform": platform.platform(),
                   "runner": process_identity(), "runner_in_job": in_job(), "abi_sizes": abi_sizes(),
                   "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                   "repeats": args.repeats, "suite": args.suite, "script_sha256": hashes,
                   "scope": "real visible Windows PowerShell 5.1 outside Codex Job; foreground API and one-shot hidden API launch contract; all fake"}
    atomic_json(root / "environment.json", environment)
    suite = unittest.TestSuite()
    for repeat in range(1, args.repeats + 1):
        if args.suite in ("all", "baseline"):
            for mode in ("inherited_host", "outer_breakaway"):
                for method in ("test_parent_normal_exit", "test_parent_forced_exit", "test_unauthorized_timeout"):
                    suite.addTest(LifecycleCase(method, root, mode, repeat))
            suite.addTest(LifecycleCase("test_outer_job_negative_control", root, "outer_no_escape", repeat))
        if args.suite in ("all", "hosts"):
            for mode, methods in (("terminal", ("test_api_normal", "test_api_force", "test_console_close")),
                                  ("release", ("test_api_normal", "test_api_force", "test_bootstrap_force", "test_bootstrap_console_close"))):
                for method in methods:
                    suite.addTest(HostCase(method, root, mode, repeat))
    started = time.monotonic()
    result = unittest.TextTestRunner(verbosity=2, resultclass=EvidenceResult).run(suite)
    unchanged = all(hashlib.sha256((HERE / p).read_bytes()).hexdigest() == h for p, h in hashes.items())
    summary = {"tests": result.testsRun, "failures": len(result.failures), "errors": len(result.errors),
               "success": result.wasSuccessful() and unchanged, "scripts_unchanged_during_run": unchanged,
               "duration_seconds": round(time.monotonic() - started, 3), "evidence_root": str(root),
               "cases": result.evidence, "finished_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
               "limitations": ["Classic visible Windows PowerShell console, not Windows Terminal/ConPTY or arbitrary IDE",
                               "Launch contract fixture, not implemented FastAPI/installer; no training/CUDA/DataLoader",
                               "Bootstrap readiness latch is test-only fault injection"]}
    atomic_json(root / "summary.json", summary)
    print(json.dumps({k: v for k, v in summary.items() if k != "cases"}, ensure_ascii=False))
    raise SystemExit(0 if summary["success"] else 1)


if __name__ == "__main__":
    main()
