"""P1-03 test-only executor injection; no CLI route exists for this in product.

Every mode is bounded. Child fixtures are the unchanged G0 Python fixtures.
Neither this harness nor its injected executor imports a model or SQLite.
"""
from __future__ import annotations

from dataclasses import asdict
import json
import multiprocessing
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from workbench.processes.identity import ProcessIdentity, inspect
from workbench.worker_io import AttemptFiles
from workbench.worker import ExecutionCancelled, ExecutionResult, run_worker


def write_fixture(path, value):
    """Test evidence is distinct from the production protocol files."""
    path = Path(path)
    temporary = path.with_name(path.name + ".fixture.tmp")
    with temporary.open("w", encoding="utf-8") as stream:
        json.dump(value, stream, ensure_ascii=False)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)


def read_fixture(path):
    try:
        with Path(path).open(encoding="utf-8") as stream:
            return json.load(stream)
    except (FileNotFoundError, PermissionError, json.JSONDecodeError):
        return None


def wait_for(predicate, timeout=8):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        result = predicate()
        if result:
            return result
        time.sleep(0.025)
    raise TimeoutError("fake child fixture did not become ready")


def child_observations(files):
    values = []
    directory = files.path("fixture_children")
    for role in ("child", "grandchild", "spawn"):
        recorded = read_fixture(directory / (role + ".identity.json"))
        if recorded:
            identity = ProcessIdentity(recorded["pid"], recorded["create_time"], recorded["exe"])
            observation = inspect(identity)
            values.append({"role": role, "identity": asdict(identity), "state": observation.state})
    return values


def install_result_observer():
    original = AttemptFiles.write_result

    def observe_before_publish(self, result):
        observations = child_observations(self)
        write_fixture(self.path("fixture.before_result.json"), {
            "children": observations,
            "cleanup_error": getattr(getattr(self, "_fixture_job", None), "cleanup_error", None),
            "job_pids": self._fixture_job.members() if hasattr(self, "_fixture_job") else [],
            "cleanup_complete": result.cleanup_complete,
            "final_source_seq": result.final_source_seq,
            "pipeline_imported": any(name == "src" or name.startswith("src.") for name in sys.modules),
            "sqlite_imported": "sqlite3" in sys.modules,
            "torch_imported": "torch" in sys.modules,
        })
        return original(self, result)

    AttemptFiles.write_result = observe_before_publish


def fake_executor(context, mode):
    context.files._fixture_job = context.job
    # An exclusive execution marker makes accidental re-entry observable.
    with context.files.path("fixture.executed.json").open("x", encoding="utf-8") as stream:
        json.dump({"pid": os.getpid(), "attempt_nonce": context.launch.attempt_nonce}, stream)
    context.set_phase("initializing")
    context.emit("task.progress", {"fixture": "entered"})
    if mode == "raise":
        raise RuntimeError("intentional fake executor failure")
    if mode == "bad_result":
        return ExecutionResult(pipeline_run_id="invalid-incomplete-binding")
    if mode == "children":
        directory = context.files.path("fixture_children")
        directory.mkdir()
        with (directory / "child.stdout.log").open("ab", buffering=0) as out, \
                (directory / "child.stderr.log").open("ab", buffering=0) as err:
            subprocess.Popen(
                [sys.executable, "-B", "-u", str(Path(__file__).with_name("fake_child.py")),
                 str(directory), context.launch.attempt_nonce, "child"],
                cwd=ROOT, stdin=subprocess.DEVNULL, stdout=out, stderr=err,
                shell=False, close_fds=True, creationflags=subprocess.CREATE_NO_WINDOW,
            )
        from fake_child import run as child_run
        spawned = multiprocessing.get_context("spawn").Process(
            target=child_run, args=(str(directory), context.launch.attempt_nonce, "spawn"))
        spawned.start()
        for role in ("child", "grandchild", "spawn"):
            wait_for(lambda role=role: read_fixture(directory / (role + ".identity.json")))
        write_fixture(context.files.path("fixture.children_ready.json"), {
            "children": child_observations(context.files), "job_pids": context.job.members(),
            "job_handle_flags": context.job.handle_flags,
        })
    if mode in {"children", "logs"}:
        for stream, label in ((sys.stdout, "STDOUT"), (sys.stderr, "STDERR")):
            stream.write(label + "_BEGIN\n" + "x" * (512 * 1024) + "\n中文日志 " + label + "_END\n")
            stream.flush()
    deadline = time.monotonic() + 16
    while mode != "quick":
        request = context.poll_controls()
        if request is not None:
            try:
                context.apply_stop(request)
            except ExecutionCancelled:
                if mode == "swallow_stop":
                    return ExecutionResult(completion_reason="invalid swallowed cancellation")
                raise
        if context.files.path("fixture.release.json").exists():
            break
        if time.monotonic() > deadline:
            raise TimeoutError("fake executor exceeded its bounded lifetime")
        context.emit("task.progress", {"fixture": "waiting"})
        time.sleep(0.04)
    context.poll_controls()
    if context.launch.run_id is not None:
        context.files.path("fixture_run").mkdir(exist_ok=True)
        context.emit("run.bound", {"pipeline_run_id": "fixture-" + context.launch.run_id,
                                   "run_dir": str(context.files.path("fixture_run"))})
        return ExecutionResult(pipeline_run_id="fixture-" + context.launch.run_id,
                               run_dir=str(context.files.path("fixture_run")),
                               completion_reason="fake executor completed")
    return ExecutionResult(completion_reason="fake executor completed")


def main():
    workspace, task_id, nonce, mode, timeout = sys.argv[1:]
    if mode not in {"quick", "wait", "children", "logs", "raise", "bad_result", "swallow_stop"}:
        raise ValueError("Unknown fixed test mode")
    install_result_observer()
    code = run_worker(workspace, task_id, nonce, executor=lambda context: fake_executor(context, mode),
                      ready_timeout=float(timeout), heartbeat_interval=0.05, cleanup_timeout=5.0)
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(code)  # Worker owns its kill-on-close Job until actual process exit.


if __name__ == "__main__":
    main()
