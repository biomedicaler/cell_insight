"""Bounded fake API parent for P1-03; never runs an HTTP server."""
from dataclasses import asdict
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from protocol_worker import read_fixture, wait_for, write_fixture
from workbench.processes.identity import observe
from workbench.processes.windows import worker_creation_flags
from workbench.worker_io import AttemptFiles


def main():
    workspace, task_id, nonce, mode = sys.argv[1:]
    files = AttemptFiles(workspace, task_id, nonce)
    environment = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", PYTHONIOENCODING="utf-8")
    with files.path("stdout.log").open("ab", buffering=0) as out, files.path("stderr.log").open("ab", buffering=0) as err:
        worker = subprocess.Popen(
            [sys.executable, "-B", "-u", str(Path(__file__).with_name("protocol_worker.py")),
             workspace, task_id, nonce, "wait", "12"],
            cwd=ROOT, env=environment, stdin=subprocess.DEVNULL, stdout=out, stderr=err,
            close_fds=True, shell=False, creationflags=worker_creation_flags(),
        )
    worker_identity = observe(worker.pid)
    write_fixture(files.path("fixture.host_spawn.json"), {
        "host": asdict(observe()), "worker": asdict(worker_identity), "mode": mode,
    })
    wait_for(lambda: read_fixture(files.path("identity.json")))
    write_fixture(files.path("fixture.host_ready.json"), {"pid": os.getpid()})
    if mode == "normal":
        os._exit(0)
    deadline = time.monotonic() + 18
    while time.monotonic() < deadline:
        if files.path("fixture.host_release.json").exists():
            os._exit(0)
        time.sleep(0.04)
    os._exit(81)


if __name__ == "__main__":
    main()
