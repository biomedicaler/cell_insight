"""Fixed test-only CPU training/fault harness; never selectable by product API."""
import os
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))


def main():
    from workbench.worker import run_worker, _default_executor
    from workbench.worker_io import AttemptFiles
    import torch
    torch.set_num_threads(1)
    workspace, task, nonce, mode = sys.argv[1:]
    files = AttemptFiles(workspace, task, nonce)

    def wait_boundary():
        files.path("fixture.ready").write_text("ready", encoding="utf-8")
        deadline = time.monotonic() + 35
        while not files.path("fixture.release").exists():
            if time.monotonic() > deadline:
                raise TimeoutError("CPU test harness boundary timed out")
            time.sleep(.025)

    from src.models.registry import ModelRegistry
    from src.pipeline.base_pipeline import BasePipeline
    from src.inference.predictor import Predictor
    from src.training import runner
    from workbench.processes.windows import WorkerJob

    class TinyModel(torch.nn.Conv2d):
        bsize = 32
        def __init__(self):
            super().__init__(1, 1, 1)

    def create_model(*args, **kwargs):
        if mode == "model_fail":
            raise RuntimeError("fixture model construction failed")
        if mode == "model_stop":
            wait_boundary()
        return TinyModel()
    ModelRegistry.create_model = create_model
    original_step = BasePipeline.train_step
    waited = False
    def step(self, batch):
        nonlocal waited
        if mode == "stop" and not waited:
            waited = True
            wait_boundary()
        if mode == "training_fail":
            raise RuntimeError("fixture training failed")
        return original_step(self, batch)
    BasePipeline.train_step = step
    if mode == "inference_fail":
        def fail(*args, **kwargs):
            raise RuntimeError("fixture inference failed")
        Predictor.predict_tensor = fail
    if mode == "report_fail":
        original_write = runner.write_record
        def write(directory, name, value):
            if name == "training_results.json":
                raise OSError("fixture report write failed")
            return original_write(directory, name, value)
        runner.write_record = write
    if mode == "cleanup_fail":
        WorkerJob.cleanup_children = lambda *args, **kwargs: False
    if mode == "result_fail":
        def fail_result(*args):
            raise OSError("fixture result publication failed")
        AttemptFiles.write_result = fail_result
    def executor(context):
        result = _default_executor(context)
        if mode == "late_stop":
            wait_boundary()
        return result
    return run_worker(workspace, task, nonce, executor=executor, heartbeat_interval=.2)


if __name__ == "__main__":
    os._exit(main())
