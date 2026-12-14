"""Bounded P1-00 fake Worker; OS ownership, heartbeat and JSONL, never training."""
from pathlib import Path
import json
import multiprocessing
import msvcrt
import os
import subprocess
import sys
import threading
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from windows_probe import atomic_json, read_json, launch, wait_for
from windows_native import create_kill_job, assign_job, process_identity, in_job, handle_flags, job_process_ids, get_console_window
from fake_child import run as spawn_child


def main(directory):
    directory = Path(directory)
    spec = read_json(directory / "launch.json")
    nonce = spec["nonce"]
    inherited_job = in_job()
    job = create_kill_job("Local\\P100_worker_" + nonce)
    assign_job(job)
    identity = {**process_identity(), "nonce": nonce, "parent_pid": os.getppid(),
                "inherited_job": inherited_job, "in_job": in_job(job=job),
                "job_handle_flags": handle_flags(job), "console_window": get_console_window()}
    # Existence is not ownership. Always lock byte 0 of the same test-only file.
    lock = open(spec["lock_path"], "r+b", buffering=0)
    os.set_inheritable(lock.fileno(), False)
    lock.seek(0)
    try:
        msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
    except OSError as error:
        atomic_json(directory / "blocked.json", {"nonce": nonce, "error": str(error),
                    "errno": error.errno, "winerror": getattr(error, "winerror", None), "identity": identity})
        os._exit(0)
    atomic_json(directory / "identity.json", identity)
    stop_heartbeat = threading.Event()

    def heartbeat():
        seq = 0
        while not stop_heartbeat.is_set():
            freeze = read_json(directory / "freeze_heartbeat.json")
            if freeze and freeze.get("nonce") == nonce:
                atomic_json(directory / "heartbeat_frozen.json", {"nonce": nonce, "seq": seq})
            else:
                seq += 1
                atomic_json(directory / "heartbeat.json", {"nonce": nonce, "seq": seq})
            stop_heartbeat.wait(0.1)

    thread = threading.Thread(target=heartbeat, daemon=True)
    thread.start()
    deadline = time.monotonic() + spec.get("start_timeout", 12)
    while time.monotonic() < deadline:
        start = read_json(directory / "start.json")
        if start and start.get("nonce") == nonce:
            break
        time.sleep(0.05)
    else:
        atomic_json(directory / "timeout.json", {"nonce": nonce, "executed": False})
        os._exit(0)
    # A child must not escape this Worker's non-breakaway Job. If it succeeds,
    # publish the unexpected child's identity so the runner can clean it safely.
    try:
        escaped = launch(Path(__file__).with_name("fake_child.py"), [directory, nonce, "escape"],
                         directory, "escape", subprocess.CREATE_NO_WINDOW | subprocess.CREATE_BREAKAWAY_FROM_JOB)
    except OSError as error:
        escape = {"allowed": False, "winerror": getattr(error, "winerror", None), "error": str(error)}
    else:
        escaped_identity = {**process_identity(escaped.pid), "nonce": nonce}
        atomic_json(directory / "escape.identity.json", escaped_identity)
        escape = {"allowed": True, "identity": escaped_identity}
    atomic_json(directory / "escape_attempt.json", escape)
    launch(Path(__file__).with_name("fake_child.py"), [directory, nonce, "child"], directory, "child")
    spawned = multiprocessing.get_context("spawn").Process(target=spawn_child, args=(str(directory), nonce, "spawn"))
    spawned.start()
    children = [wait_for(lambda r=role: read_json(directory / (r + ".identity.json")), role)
                for role in ("child", "grandchild", "spawn")]
    # >2 MiB on each redirected stream, without any API reader.
    for stream, label in ((sys.stdout, "STDOUT"), (sys.stderr, "STDERR")):
        stream.write(label + "_BEGIN\n" + "x" * (2 * 1024 * 1024) + "\n中文日志 " + label + "_END\n")
        stream.flush()
    members, vanished = [], []
    member_pids = job_process_ids(job)
    for pid in member_pids:
        try:
            members.append({**process_identity(pid), "nonce": nonce})
        except ProcessLookupError:
            vanished.append(pid)
    atomic_json(directory / "started.json", {"nonce": nonce, "children": children,
                "job_pids": member_pids, "job_members": members, "vanished_during_snapshot": vanished,
                "escape_attempt": escape})
    deadline = time.monotonic() + 35
    seq = 0
    with (directory / "events.jsonl").open("a", encoding="utf-8", buffering=1) as events:
        while time.monotonic() < deadline:
            seq += 1
            events.write(json.dumps({"nonce": nonce, "seq": seq, "pid": os.getpid()}) + "\n")
            atomic_json(directory / "progress.json", {"nonce": nonce, "seq": seq})
            stop = read_json(directory / "stop.json")
            if stop and stop.get("nonce") == nonce:
                events.flush()
                os.fsync(events.fileno())
                atomic_json(directory / "exit_intent.json", {"nonce": nonce, "normal": True, "seq": seq,
                            "cleanup_expected_by_job": True})
                # Test OS teardown on normal exit; do not join/kill the children ourselves.
                os._exit(0)
            time.sleep(0.1)
    os._exit(89)


if __name__ == "__main__":
    main(sys.argv[1])
