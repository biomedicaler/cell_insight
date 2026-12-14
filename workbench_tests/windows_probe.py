"""P1-00 standalone Windows probe; standard library only, never imports src.

Run: python -B workbench_tests/windows_probe.py --repeats 3 --output <new-dir>
The host/adopt modes are internal test fixtures, not a Workbench service.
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
import uuid

HERE = Path(__file__).resolve().parent


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + "." + uuid.uuid4().hex + ".tmp")
    with temporary.open("w", encoding="utf-8") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2)
        stream.flush()
        os.fsync(stream.fileno())
    # Readers open briefly and close before replace; retry Windows sharing races.
    for attempt in range(40):
        try:
            os.replace(temporary, path)
            return
        except PermissionError:
            if attempt == 39:
                raise
            time.sleep(0.025)


def read_json(path):
    try:
        with Path(path).open(encoding="utf-8") as stream:
            return json.load(stream)
    except (FileNotFoundError, json.JSONDecodeError, PermissionError):
        return None


def wait_for(predicate, description, timeout=12):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        value = predicate()
        if value:
            return value
        time.sleep(0.05)
    raise TimeoutError(description)


def launch(script, args, directory, label, flags=None):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    environment = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", PYTHONIOENCODING="utf-8")
    with (directory / (label + ".stdout.log")).open("ab", buffering=0) as out, \
            (directory / (label + ".stderr.log")).open("ab", buffering=0) as err:
        return subprocess.Popen(
            [sys.executable, "-B", "-u", str(script), *map(str, args)],
            cwd=HERE, env=environment, stdin=subprocess.DEVNULL,
            stdout=out, stderr=err, shell=False, close_fds=True,
            creationflags=subprocess.CREATE_NO_WINDOW if flags is None else flags,
        )


def guarded_terminate(identity, registered):
    """Only a caller-held registration is authority; disk records aren't trusted."""
    from windows_native import terminate_verified
    keys = ("pid", "create_time", "exe", "nonce")
    if any(identity.get(key) != registered.get(key) for key in keys):
        return False
    return terminate_verified(identity)


def host(directory, mode):
    from windows_native import create_kill_job, assign_job, process_identity, in_job, handle_flags
    directory = Path(directory)
    config = read_json(directory / "launch.json")
    if not config:
        raise ValueError("missing launch specification")
    inherited = in_job()
    console_refs = None
    if config.get("console_evidence"):
        from windows_console import console_snapshot, install_close_recorder
        console_refs = install_close_recorder(directory / "host.console_events.jsonl", config["nonce"])
        atomic_json(directory / "host.console.json", console_snapshot())
    outer = None
    if mode in ("outer_breakaway", "outer_no_escape"):
        outer = create_kill_job("Local\\P100_host_" + config["nonce"], allow_breakaway=True)
        assign_job(outer)
    flags = subprocess.CREATE_NO_WINDOW
    if mode == "outer_breakaway" or (mode == "selected_launch" and inherited):
        flags |= subprocess.CREATE_BREAKAWAY_FROM_JOB
    identity = {**process_identity(), "nonce": config["nonce"], "inherited_job": inherited,
                "mode": mode, "in_job": in_job(), "worker_flags": flags,
                "outer_handle_flags": handle_flags(outer) if outer else None}
    atomic_json(directory / "host.identity.json", identity)
    worker = launch(HERE / "fixtures" / "fake_worker.py", [directory], directory, "worker", flags)
    atomic_json(directory / "worker.spawn.json", {**process_identity(worker.pid), "nonce": config["nonce"]})
    deadline = time.monotonic() + 45
    while time.monotonic() < deadline:
        control = read_json(directory / "host.exit.json")
        if control and control.get("nonce") == config["nonce"]:
            atomic_json(directory / "host.exit_intent.json", {"nonce": config["nonce"], "normal": True})
            # Own outer Job remains open until OS process teardown. Do not wait for Worker.
            os._exit(0)
        time.sleep(0.05)
    os._exit(88)  # Bounded fixture lifetime if the runner is interrupted.


def adopt(directory):
    from windows_native import identity_match
    directory = Path(directory)
    config = read_json(directory / "launch.json")
    identity = read_json(directory / "identity.json")
    result = {"adopter_pid": os.getpid(), "worker_pid": identity["pid"],
              "matched": identity["nonce"] == config["nonce"] and identity_match(identity),
              "spawned_worker": False}
    atomic_json(directory / "adopt.json", result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--role", choices=("run", "host", "adopt"), default="run")
    parser.add_argument("--directory")
    parser.add_argument("--mode", default="inherited_host", choices=("inherited_host", "outer_breakaway", "outer_no_escape", "selected_launch"))
    parser.add_argument("--output")
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()
    if sys.platform != "win32":
        parser.error("Windows only; no skip counted as a pass")
    if args.role == "host":
        host(args.directory, args.mode)
        return
    if args.role == "adopt":
        adopt(args.directory)
        return
    if args.repeats < 1:
        parser.error("--repeats must be positive")
    from windows_native import process_identity, in_job, abi_sizes
    import unittest
    from test_windows_lifecycle import LifecycleCase, EvidenceResult
    root = Path(args.output) if args.output else Path(os.environ["LOCALAPPDATA"]) / "CellInsightWorkbenchValidation" / uuid.uuid4().hex
    root = root.resolve()
    root.mkdir(parents=True, exist_ok=False)
    environment = {"python": sys.version, "executable": sys.executable,
                   "platform": platform.platform(), "runner": process_identity(),
                   "runner_parent_pid": os.getppid(), "runner_in_job": in_job(),
                   "creation_flags": {"CREATE_NO_WINDOW": subprocess.CREATE_NO_WINDOW,
                                      "CREATE_BREAKAWAY_FROM_JOB": subprocess.CREATE_BREAKAWAY_FROM_JOB},
                   "repeats": args.repeats, "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                   "scope": "Codex exec -> PowerShell -> Python runner -> hidden fake host -> fake Worker"}
    environment["abi_sizes"] = abi_sizes()
    environment["script_sha256"] = {str(path.relative_to(HERE)): hashlib.sha256(path.read_bytes()).hexdigest()
                                    for path in sorted(HERE.rglob("*.py"))}
    atomic_json(root / "environment.json", environment)
    suite = unittest.TestSuite()
    for repetition in range(1, args.repeats + 1):
        for mode in ("inherited_host", "outer_breakaway"):
            for method in ("test_parent_normal_exit", "test_parent_forced_exit", "test_unauthorized_timeout"):
                suite.addTest(LifecycleCase(method, root, mode, repetition))
        suite.addTest(LifecycleCase("test_outer_job_negative_control", root, "outer_no_escape", repetition))
    started = time.monotonic()
    result = unittest.TextTestRunner(verbosity=2, resultclass=EvidenceResult).run(suite)
    summary = {"tests": result.testsRun, "failures": len(result.failures), "errors": len(result.errors),
               "success": result.wasSuccessful(), "evidence_root": str(root), "duration_seconds": round(time.monotonic() - started, 3),
               "cases": result.evidence, "finished_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
               "limitations": ["No manual terminal or final packaged launcher tested", "No FastAPI, CUDA, PyTorch, training or real DataLoader", "PID reuse simulated via mismatched identity; not forced OS PID recycling"]}
    atomic_json(root / "summary.json", summary)
    print(json.dumps({key: value for key, value in summary.items() if key != "cases"}, ensure_ascii=False))
    raise SystemExit(0 if result.wasSuccessful() else 1)


if __name__ == "__main__":
    main()
