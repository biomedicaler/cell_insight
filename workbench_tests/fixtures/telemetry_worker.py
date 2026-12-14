"""Fixed, bounded P1-05 telemetry fixture. No Pipeline, ML or SQLite imports."""
from __future__ import annotations

import hashlib
import os
from pathlib import Path
import sys
import time
from uuid import uuid4

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from workbench.worker import ExecutionResult, run_worker
from workbench.worker_io import AttemptFiles


def execute(context, mode):
    directory = context.files.path("fixture_run")
    directory.mkdir()
    if mode != "missing_binding":
        context.emit("run.bound", {"pipeline_run_id": "telemetry-" + context.launch.run_id,
                                   "run_dir": str(directory)})
    deadline = time.monotonic() + 25
    for wave in range(3):
        for index in range(wave * 3, wave * 3 + 3):
            step = (index + 1) * 4
            context.emit("metric.batch", {"metrics": [
                {"series_key": "train/loss/step", "name": "loss", "split": "train",
                 "axis": "optimizer_step", "aggregation": "batch", "axis_value": step,
                 "global_step": step, "epoch": wave, "value": (9 - index) / 10,
                 "value_status": "VALID"},
                {"series_key": "train/lr/step", "name": "lr", "split": "train",
                 "axis": "optimizer_step", "aggregation": "last", "axis_value": step,
                 "global_step": step, "epoch": wave, "value": None if index == 4 else .001,
                 "value_status": "UNAVAILABLE" if index == 4 else "VALID"}]})
            print("中文指标 step=" + str(step), flush=True)
        context.files.path(f"fixture.wave{wave}.ready").write_text("ready", encoding="utf-8")
        if wave < 2 and mode == "normal":
            while not context.files.path(f"fixture.wave{wave}.continue").exists():
                request = context.poll_controls()
                if request is not None:
                    context.apply_stop(request)
                if time.monotonic() >= deadline:
                    raise TimeoutError("Telemetry fixture exceeded bounded lifetime")
                time.sleep(.025)
    # A final backlog exercises bounded multi-tick drain before terminalization.
    for index in range(280):
        context.emit("task.progress", {"fixture_index": index})
    report = directory / "fixture_report.txt"
    content = "fake result only\n".encode("utf-8")
    report.write_bytes(content)
    context.emit("artifact.committed", {"artifact_id": str(uuid4()), "kind": "report",
        "logical_name": "fixture_report", "version": "1", "path": str(report.relative_to(context.files.workspace.root)),
        "size_bytes": len(content), "sha256": hashlib.sha256(content).hexdigest(), "media_type": "text/plain"})
    if any(name == "src" or name.startswith("src.") or name in {"torch", "sqlite3", "wandb"} for name in sys.modules):
        raise AssertionError("Telemetry fixture loaded a forbidden dependency")
    print("FAKE_WORKER_COMPLETE", flush=True)
    return ExecutionResult(pipeline_run_id="telemetry-" + context.launch.run_id, run_dir=str(directory),
                           completion_reason="Known fake telemetry sequence completed")


if __name__ == "__main__":
    workspace, task_id, nonce, mode = sys.argv[1:]
    if mode not in {"normal", "quick", "final_ahead", "final_behind", "wrong_binding", "missing_binding"}:
        raise ValueError("Unknown fixed fixture mode")
    original_write = AttemptFiles.write_result

    def fixture_result(files, result):
        updates = {}
        if mode in {"final_ahead", "final_behind"}:
            updates["final_source_seq"] = result.final_source_seq + (1 if mode == "final_ahead" else -1)
        elif mode == "wrong_binding":
            updates["pipeline_run_id"] = "wrong-binding"
        return original_write(files, result.model_copy(update=updates))

    AttemptFiles.write_result = fixture_result
    code = run_worker(workspace, task_id, nonce, executor=lambda context: execute(context, mode),
                      ready_timeout=10, heartbeat_interval=.05)
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(code)
