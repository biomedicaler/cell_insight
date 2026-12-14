"""P1-11 explicit synthetic CPU training/stop/resume; no Workbench executor.

W&B is an in-memory stub. The one persistent-loader test uses an owned CPU
DataLoader child; all files are temporary and no network/download is performed.
"""
import copy
from datetime import datetime, timezone
import json
from pathlib import Path
import random
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch
from uuid import uuid4

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from src.inference.predictor import Predictor
from src.pipeline.unet.unet_pipeline import UnetPipeline
from src.pipeline.cellpose.cellpose_pipeline import CellposePipeline
from src.training.execution_hooks import ExecutionControl, StopRequest, close_loaders
from src.training.checkpoint_bundle import verify_bundle
from src.utils.run_record import finish_run, write_record


class Rows(Dataset):
    def __init__(self, count, prefix, stochastic=False):
        self.count, self.prefix, self.stochastic = count, prefix, stochastic

    def __len__(self):
        return self.count

    def __getitem__(self, index):
        noise = (random.random() + float(np.random.random()) + float(torch.rand(()))) * .01 if self.stochastic else 0.
        image = torch.arange(64, dtype=torch.float32).reshape(1, 8, 8).repeat(3, 1, 1) / 64 + index * .03 + noise
        return {"image": image, "label": (torch.arange(64).reshape(1, 8, 8) > 24).float(),
                "flow": torch.full((2, 8, 8), .02), "image_path": f"{self.prefix}_{index}.tif"}


class TinyModel(torch.nn.Module):
    bsize = 32

    def __init__(self, kind):
        super().__init__()
        self.layer = torch.nn.Conv2d(1 if kind == "unet" else 3, 1 if kind == "unet" else 3, 1)
        self.dropout = torch.nn.Dropout(.15)
        self.calls = 0
        with torch.no_grad():
            self.layer.weight.fill_(.2)
            self.layer.bias.fill_(.1)

    def forward(self, inputs):
        self.calls += 1
        return self.dropout(self.layer(inputs))


class Scheduler:
    def __init__(self, optimizer):
        self.scheduler = torch.optim.lr_scheduler.ExponentialLR(optimizer, gamma=.8)

    def step(self, epoch, metrics):
        self.scheduler.step()

    def state_dict(self):
        return self.scheduler.state_dict()

    def load_state_dict(self, state):
        self.scheduler.load_state_dict(state)

    def get_lr(self):
        return self.scheduler.get_last_lr()[0]


class Manager:
    def __init__(self, workers=0):
        self.generator = torch.Generator().manual_seed(17)
        self.train_loader = DataLoader(Rows(5, "train", True), batch_size=2, shuffle=True,
            generator=self.generator, num_workers=workers, persistent_workers=bool(workers))
        self.val_loader = DataLoader(Rows(3, "val"), batch_size=2, num_workers=0)
        self.test_loader = DataLoader(Rows(2, "test"), batch_size=2, num_workers=0)
        self.modes = []

    def create_train_loader(self):
        return self.train_loader

    def create_val_loader(self):
        return self.val_loader

    def create_test_loader(self):
        return self.test_loader

    def set_training_mode(self, active):
        self.modes.append(active)
        self.train_loader.dataset.stochastic = active

    def set_epoch(self, epoch):
        self.generator.manual_seed(17 + epoch * 12345)

    def set_inference_mode(self):
        self.set_training_mode(False)


class MemoryRun:
    def __init__(self):
        self.finished = 0

    def log(self, *args, **kwargs):
        pass

    def finish(self):
        self.finished += 1


class SafeStopTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.threads = torch.get_num_threads()
        torch.set_num_threads(1)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.threads)

    def setUp(self):
        temporary = tempfile.TemporaryDirectory(prefix="ci safe stop ")
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.events, self.requests, self.memory_runs = [], [None], []
        def init(**kwargs):
            run = MemoryRun()
            self.memory_runs.append(run)
            return run
        # Restore only this entry: patch.dict(sys.modules) also removes lazily
        # imported PyTorch modules while their native registrations remain.
        previous = sys.modules.get("wandb")
        sys.modules["wandb"] = SimpleNamespace(init=init)
        def restore_wandb():
            if previous is None:
                sys.modules.pop("wandb", None)
            else:
                sys.modules["wandb"] = previous
        self.addCleanup(restore_wandb)

    def request(self, save=True):
        value = StopRequest(str(uuid4()), datetime.now(timezone.utc).isoformat(), save_checkpoint=save)
        self.requests[0] = value
        return value

    def pipeline(self, kind="unet", *, checkpoints=True, inference=False, epochs=3, controlled=True, workers=0):
        cls = UnetPipeline if kind == "unet" else CellposePipeline
        pipeline = cls({"device": "cpu", "seed": 17, "model": {"name": kind},
            "experiment": {"output_dir": str(self.root / "runs")},
            "training": {"epochs": epochs, "batch_size": 2, "num_workers": 0, "accumulation_steps": 2,
                         "use_amp": False, "use_bfloat16": False, "use_compile": False},
            "validation": {"frequency": 1, "validate_train": False},
            "logging": {"step_frequency": 1, "epoch_frequency": 1},
            "checkpoint": {"enabled": checkpoints, "save_frequency": 99, "save_last_epoch": False, "save_best": False,
                           "save_dir": str(self.root / ("checkpoints-" + uuid4().hex))},
            "wandb": {"enabled": True}, "visualization": {"enabled": False},
            "inference": {"run_after_train": inference, "output_dir": str(self.root / ("inference-" + uuid4().hex)),
                          "context_pad": 0, "compute_metrics": False}})
        pipeline.model = TinyModel(kind)
        pipeline.optimizer = torch.optim.Adam(pipeline.model.parameters(), lr=.01)
        pipeline.lr_scheduler = Scheduler(pipeline.optimizer)
        pipeline.data_manager = Manager(workers)
        pipeline.set_execution_sink(lambda kind, value: self.events.append((kind, value)))
        if controlled:
            pipeline.set_execution_control(ExecutionControl(lambda: self.requests[0],
                lambda kind, value: self.events.append((kind, value))))
        return pipeline

    def request_in_batch(self, pipeline, *, epoch=0, save=True):
        original = pipeline.train_step
        def step(batch):
            result = original(batch)
            if pipeline.epoch == epoch and self.requests[0] is None:
                self.request(save)
            return result
        pipeline.train_step = step

    def status(self, pipeline):
        return json.loads((pipeline.run_dir / "run.json").read_text(encoding="utf-8"))["status"]

    def assert_tree_equal(self, first, second):
        if isinstance(first, torch.Tensor):
            self.assertTrue(torch.equal(first, second))
        elif isinstance(first, np.ndarray):
            np.testing.assert_array_equal(first, second)
        elif isinstance(first, dict):
            self.assertEqual(first.keys(), second.keys())
            for key in first:
                self.assert_tree_equal(first[key], second[key])
        elif isinstance(first, (tuple, list)):
            self.assertEqual(len(first), len(second))
            for left, right in zip(first, second):
                self.assert_tree_equal(left, right)
        else:
            self.assertEqual(first, second)

    def test_no_request_preserves_weights_optimizer_results_and_callbacks(self):
        for kind in ("unet", "cellpose"):
            with self.subTest(kind=kind):
                baseline = self.pipeline(kind, controlled=False)
                expected = baseline.train()
                rng = (random.getstate(), np.random.get_state(), torch.get_rng_state())
                controlled = self.pipeline(kind)
                actual = controlled.train()
                self.assertEqual(expected, actual)
                self.assert_tree_equal(baseline.model.state_dict(), controlled.model.state_dict())
                self.assert_tree_equal(baseline.optimizer.state_dict(), controlled.optimizer.state_dict())
                self.assert_tree_equal(rng, (random.getstate(), np.random.get_state(), torch.get_rng_state()))
                self.assertEqual(baseline.model.calls, controlled.model.calls)
                self.assertEqual(controlled.data_manager.modes, [True, False])
                self.assertEqual(self.status(controlled), "completed")
                self.assertIsNone(controlled._execution_control.applied)

    def test_accumulation_request_waits_for_epoch_and_persisted_checkpoint(self):
        pipeline = self.pipeline()
        self.request_in_batch(pipeline)
        with patch.object(pipeline, "on_training_completion", wraps=pipeline.on_training_completion) as completion:
            result = pipeline.train()
        self.assertEqual(result["outcome"], "cancelled")
        self.assertEqual((result["epochs_trained"], pipeline.global_step), (1, 2))
        self.assertEqual(pipeline.model.calls, 5)  # 3 train + 2 validation, never a partial epoch.
        completion.assert_not_called()
        stop = result["stop"]
        self.assertEqual(stop["checkpoint_status"], "saved")
        self.assertEqual(stop["boundary"], "epoch_complete")
        verify_bundle(Path(stop["checkpoint_path"]).parent / "manifest.json")
        kinds = [(kind, value.get("stage")) for kind, value in self.events]
        seen = kinds.index(("task.progress", "stop_seen"))
        applied = kinds.index(("task.progress", "stop_applied"))
        self.assertTrue(any(kind == "artifact.committed" for kind, _ in self.events[seen:applied]))
        self.assertFalse(any(kind == "task.stop_acknowledged" for kind, _ in self.events))
        self.assertEqual(json.loads((pipeline.run_dir / "stop_receipt.json").read_text()), stop)
        self.assertEqual(self.status(pipeline), "cancelled")
        self.assertTrue(all(run.finished == 1 for run in self.memory_runs))

    def test_validation_request_waits_for_scheduler_and_early_stop_state(self):
        pipeline = self.pipeline()
        validate = pipeline.validate_epoch
        def request_during_validation(loader, split):
            self.request()
            return validate(loader, split)
        pipeline.validate_epoch = request_during_validation
        result = pipeline.train()
        checkpoint = torch.load(result["stop"]["checkpoint_path"], weights_only=True)
        state = checkpoint["additional_info"]["training_state"]
        self.assertEqual(checkpoint["optimizer_state_dict"]["param_groups"][0]["lr"], .008)
        self.assertEqual(state["best_metric"], checkpoint["metrics"]["loss"])
        self.assertEqual(state["patience_counter"], 0)
        self.assertEqual(state["val_loss_history"], result["val_metrics"])

    def test_stop_during_checkpoint_write_saves_an_additional_complete_version(self):
        pipeline = self.pipeline()
        save = pipeline.checkpoint_manager.save_checkpoint
        versions = []
        def saving(*args, **kwargs):
            if self.requests[0] is None:
                self.request()
            result = save(*args, **kwargs)
            versions.append(pipeline.checkpoint_manager.last_commit["manifest"]["version"])
            return result
        with patch.object(pipeline.checkpoint_manager, "save_checkpoint", side_effect=saving):
            result = pipeline.train()
        self.assertEqual(len(versions), 2)
        self.assertNotEqual(versions[0], versions[1])
        self.assertEqual(result["stop"]["checkpoint_artifact_id"].replace("-", ""), versions[-1])

    def test_stop_save_does_not_depend_on_periodic_frequency(self):
        pipeline = self.pipeline()
        self.request_in_batch(pipeline, epoch=1)
        result = pipeline.train()
        checkpoint = torch.load(result["stop"]["checkpoint_path"], weights_only=True)
        self.assertEqual(checkpoint["epoch"], 1)  # 1 is not divisible by save_frequency=99.
        self.assertEqual(checkpoint["additional_info"]["training_state"]["global_step"], 4)

    def test_disabled_checkpoint_and_no_save_have_explicit_no_new_resume_point(self):
        for enabled, save, status in ((False, True, "checkpoint_disabled"), (True, False, "not_requested")):
            self.requests[0] = None
            pipeline = self.pipeline(checkpoints=enabled)
            self.request_in_batch(pipeline, epoch=1, save=save)
            result = pipeline.train()
            self.assertEqual(result["stop"]["checkpoint_status"], status)
            self.assertIsNone(result["stop"]["checkpoint_path"])
            self.assertIsNone(result["stop"]["checkpoint_artifact_id"])
            files = list(Path(pipeline.config["checkpoint"]["save_dir"]).glob("checkpoint_epoch_*.pth"))
            self.assertEqual(len(files), 1 if enabled else 0)  # Only the original epoch-0 periodic save.

    def test_save_failure_never_applies_cancellation(self):
        pipeline = self.pipeline()
        self.request_in_batch(pipeline)
        with patch.object(pipeline.checkpoint_manager, "should_save", return_value=False), patch.object(
                pipeline.checkpoint_manager, "save_checkpoint", side_effect=OSError("stop disk full")):
            with self.assertRaisesRegex(OSError, "stop disk full"):
                pipeline.train()
        self.assertIsNone(pipeline._execution_control.applied)
        self.assertFalse((pipeline.run_dir / "stop_receipt.json").exists())
        self.assertEqual(self.status(pipeline), "failed")
        self.assertEqual(pipeline.data_manager.modes, [True, False])
        self.assertTrue(all(run.finished == 1 for run in self.memory_runs))

    def test_receipt_write_failure_does_not_acknowledge_a_saved_checkpoint(self):
        pipeline = self.pipeline()
        self.request_in_batch(pipeline)
        def write(directory, filename, value):
            if filename == "stop_receipt.json":
                raise OSError("receipt disk full")
            return write_record(directory, filename, value)
        with patch("src.utils.run_record.write_record", side_effect=write):
            with self.assertRaisesRegex(OSError, "receipt disk full"):
                pipeline.train()
        self.assertIsNone(pipeline._execution_control.applied)
        self.assertEqual(self.status(pipeline), "failed")

    def test_cleanup_failure_overrides_cancelled_result_but_preserves_boundary_evidence(self):
        pipeline = self.pipeline()
        self.request_in_batch(pipeline)
        mode = pipeline.data_manager.set_training_mode
        def cleanup(active):
            if not active:
                raise OSError("cleanup failed")
            mode(active)
        pipeline.data_manager.set_training_mode = cleanup
        with self.assertRaisesRegex(RuntimeError, "cleanup failed"):
            pipeline.train()
        self.assertEqual(self.status(pipeline), "failed")
        self.assertTrue((pipeline.run_dir / "stop_receipt.json").exists())
        self.assertTrue(all(run.finished == 1 for run in self.memory_runs))
        self.assertEqual(len(pipeline.optimizer._optimizer_step_post_hooks), 0)

    def test_initialization_before_and_after_stop_without_forward(self):
        for timing in ("before", "after"):
            self.requests[0] = None
            pipeline = self.pipeline()
            if timing == "before":
                self.request()
                pipeline.model = pipeline.optimizer = None
            else:
                original = pipeline.on_training_start
                def start(config):
                    original(config)
                    self.request()
                pipeline.on_training_start = start
            result = pipeline.train()
            self.assertEqual(result["stop"]["checkpoint_status"], "not_started")
            self.assertEqual(result["epochs_trained"], 0)
            self.assertEqual(self.status(pipeline), "cancelled")
            if pipeline.model is not None:
                self.assertEqual(pipeline.model.calls, 0)

    def test_model_setup_observes_pending_request_before_device_or_optimizer_work(self):
        pipeline = self.pipeline()
        self.request()
        with patch.object(pipeline.model, "to", side_effect=AssertionError("must not initialize")):
            pipeline.setup_model(pipeline.model)
        self.assertEqual(pipeline.train()["stop"]["checkpoint_status"], "not_started")

    def test_stop_resume_matches_continuous_weights_optimizer_scheduler_and_rng(self):
        baseline = self.pipeline(controlled=False)
        expected = baseline.train()
        expected_rng = (random.getstate(), np.random.get_state(), torch.get_rng_state(), baseline.data_manager.generator.get_state())
        stopped = self.pipeline()
        self.request_in_batch(stopped, epoch=1)
        cancelled = stopped.train()
        checkpoint_path = cancelled["stop"]["checkpoint_path"]
        self.requests[0] = None
        resumed = self.pipeline()
        checkpoint = resumed.load_checkpoint(checkpoint_path, load_optimizer=True, load_lr_scheduler=True)
        resumed.start_epoch = checkpoint["epoch"] + 1
        resumed._resume_state = checkpoint["additional_info"]["training_state"]
        resumed._resume_checkpoint_path = Path(checkpoint_path)
        actual = resumed.train()
        self.assertEqual(expected, actual)
        self.assertEqual(resumed.global_step, baseline.global_step)
        self.assert_tree_equal(baseline.model.state_dict(), resumed.model.state_dict())
        self.assert_tree_equal(baseline.optimizer.state_dict(), resumed.optimizer.state_dict())
        self.assert_tree_equal(baseline.lr_scheduler.state_dict(), resumed.lr_scheduler.state_dict())
        self.assert_tree_equal(expected_rng, (random.getstate(), np.random.get_state(), torch.get_rng_state(), resumed.data_manager.generator.get_state()))

    def test_inference_stop_preserves_partial_manifest_and_training_anchor(self):
        pipeline = self.pipeline(inference=True, epochs=1)
        alternate = self.root / "inference-only.pth"
        alternate_model = TinyModel("unet")
        with torch.no_grad():
            alternate_model.layer.weight.fill_(5.)
        torch.save({"model_state_dict": alternate_model.state_dict()}, alternate)
        pipeline.inference_config["checkpoint_path"] = str(alternate)
        training_state = {}
        completed = pipeline.on_training_completion
        def training_done(result):
            training_state.update(copy.deepcopy(pipeline.model.state_dict()))
            completed(result)
        pipeline.on_training_completion = training_done
        saved = Predictor.save_prediction
        def save(prediction, path):
            saved(prediction, path)
            if self.requests[0] is None:
                self.request()
        with patch.object(Predictor, "save_prediction", side_effect=save), patch.object(
                pipeline, "on_inference_completion", wraps=pipeline.on_inference_completion) as completion:
            result = pipeline.train()
        completion.assert_not_called()
        self.assertEqual(result["stop"]["boundary"], "inference_sample")
        self.assertEqual(list(result["partial_inference"]), ["train"])
        report = result["partial_inference"]["train"]
        manifest = json.loads(Path(report["prediction_manifest"]).read_text())
        self.assertEqual((manifest["status"], manifest["samples"], manifest["predictions_saved"]), ("cancelled", 1, 1))
        checkpoint = torch.load(result["stop"]["checkpoint_path"], weights_only=True)
        self.assert_tree_equal(training_state, checkpoint["model_state_dict"])
        self.assertFalse(torch.equal(pipeline.model.layer.weight, checkpoint["model_state_dict"]["layer.weight"]))
        self.assertTrue(all(run.finished == 1 for run in self.memory_runs))

    def test_stop_before_inference_skips_prediction(self):
        pipeline = self.pipeline(inference=True, epochs=1)
        completion = pipeline.on_training_completion
        def done(result):
            completion(result)
            self.request()
        pipeline.on_training_completion = done
        with patch.object(pipeline, "run_inference", side_effect=AssertionError("inference must be skipped")):
            result = pipeline.train()
        self.assertEqual(result["stop"]["boundary"], "before_inference")
        self.assertEqual(result["stop"]["checkpoint_status"], "saved")

    def test_natural_completion_wins_after_last_stop_boundary(self):
        pipeline = self.pipeline(epochs=1)
        completion = pipeline.on_training_completion
        def late_request(result):
            completion(result)
            self.request()
        pipeline.on_training_completion = late_request
        result = pipeline.train()
        self.assertNotIn("outcome", result)
        self.assertIsNone(pipeline._execution_control.applied)
        self.assertTrue(pipeline._execution_control.sealed)
        self.assertEqual(self.status(pipeline), "completed")

    def test_last_epoch_and_early_stop_requests_win_before_completion_is_sealed(self):
        for early in (False, True):
            self.requests[0] = None
            pipeline = self.pipeline(epochs=2 if early else 1)
            if early:
                pipeline.config["early_stopping"].update(enabled=True, patience=1, min_delta=1e6)
            self.request_in_batch(pipeline, epoch=1 if early else 0)
            result = pipeline.train()
            self.assertEqual(result["outcome"], "cancelled")
            self.assertEqual(result["epochs_trained"], 2 if early else 1)
            self.assertEqual(result["early_stopping"]["triggered"], early)
            self.assertEqual(result["stop"]["checkpoint_status"], "saved")

    def test_request_during_inference_initialization_is_applied_before_prediction(self):
        pipeline = self.pipeline(inference=True, epochs=1)
        resolve = pipeline._resolve_inference_checkpoint
        def request_during_resolve(path):
            self.request()
            return resolve(path)
        with patch.object(pipeline, "_resolve_inference_checkpoint", side_effect=request_during_resolve), \
             patch.object(pipeline, "inference_dataset", side_effect=AssertionError("prediction must be skipped")):
            result = pipeline.train()
        self.assertEqual(result["stop"]["boundary"], "after_inference_initialization")
        self.assertEqual(result["stop"]["checkpoint_status"], "saved")

    def test_late_request_after_inference_completion_is_sealed_does_not_cancel(self):
        pipeline = self.pipeline(inference=True, epochs=1)
        complete = pipeline.on_inference_completion
        def late_request():
            complete()
            self.request()
        pipeline.on_inference_completion = late_request
        result = pipeline.train()
        self.assertNotIn("outcome", result)
        self.assertEqual(self.status(pipeline), "completed")
        self.assertTrue(pipeline._execution_control.sealed)
        self.assertTrue(all(report["samples"] > 0 for report in pipeline._inference_reports.values()))

    def test_stop_event_failure_cannot_report_successful_cancellation(self):
        pipeline = self.pipeline()
        self.request_in_batch(pipeline)
        def sink(kind, payload):
            if payload.get("stage") == "stop_applied":
                raise OSError("event disk full")
        pipeline._execution_control.sink = sink
        with self.assertRaisesRegex(OSError, "event disk full"):
            pipeline.train()
        self.assertIsNone(pipeline._execution_control.applied)
        self.assertEqual(self.status(pipeline), "failed")
        self.assertTrue((pipeline.run_dir / "stop_receipt.json").exists())

    def test_cancelled_run_is_not_overwritten_by_legacy_finish_call(self):
        pipeline = self.pipeline()
        self.request()
        pipeline.train()
        finish_run(pipeline.run_dir)
        self.assertEqual(self.status(pipeline), "cancelled")
        finish_run(pipeline.run_dir, OSError("late report failure"))
        self.assertEqual(self.status(pipeline), "failed")
        finish_run(pipeline.run_dir)
        self.assertEqual(self.status(pipeline), "failed")

    def test_force_and_mutating_requests_never_produce_applied_receipt(self):
        with self.assertRaisesRegex(ValueError, "OS controller"):
            StopRequest(str(uuid4()), datetime.now(timezone.utc).isoformat(), mode="force")
        self.request()
        control = ExecutionControl(lambda: self.requests[0])
        control.poll("batch")
        self.request(False)
        with self.assertRaisesRegex(ValueError, "cannot change"):
            control.poll("epoch")
        self.assertIsNone(control.applied)

    def test_base_exception_cleanup_is_failure_not_cancellation(self):
        pipeline = self.pipeline()
        with patch.object(pipeline, "compute_loss", side_effect=KeyboardInterrupt("external interrupt")):
            with self.assertRaises(KeyboardInterrupt):
                pipeline.train()
        self.assertEqual(self.status(pipeline), "failed")
        self.assertIsNone(pipeline._execution_control.applied)
        self.assertEqual(pipeline.data_manager.modes, [True, False])
        self.assertTrue(all(run.finished == 1 for run in self.memory_runs))

    def test_predictor_initial_stop_and_no_save_report_actual_results(self):
        pipeline = self.pipeline(checkpoints=False)
        predictor = Predictor(pipeline.model, pipeline.config)
        with patch.object(predictor, "predict_tensor", side_effect=AssertionError("must not forward")):
            report = predictor.predict_loader(pipeline.data_manager.val_loader, self.root / "early", stop_requested=lambda: True)
        self.assertEqual(report["samples"], 0)
        self.assertEqual(report["outcome"], "cancelled")
        predictor.inference["save_results"] = False
        calls = [0]
        def poll():
            calls[0] += 1
            return calls[0] >= 6
        report = predictor.predict_loader(pipeline.data_manager.val_loader, self.root / "nosave", stop_requested=poll)
        manifest = json.loads(Path(report["prediction_manifest"]).read_text())
        self.assertEqual(manifest["predictions_saved"], 0)
        self.assertTrue(all(entry["path"] is None for entry in manifest["entries"]))

    def test_prediction_write_error_keeps_only_completed_files_in_failed_manifest(self):
        pipeline = self.pipeline(checkpoints=False)
        predictor = Predictor(pipeline.model, pipeline.config)
        original = predictor.save_prediction
        calls = [0]
        def save(prediction, path):
            calls[0] += 1
            if calls[0] == 2:
                raise OSError("prediction disk full")
            original(prediction, path)
        with patch.object(predictor, "save_prediction", side_effect=save):
            with self.assertRaises(OSError):
                predictor.predict_loader(pipeline.data_manager.val_loader, self.root / "partial", stop_requested=lambda: False)
        manifest = json.loads((self.root / "partial" / "predictions_manifest.json").read_text())
        self.assertEqual(manifest["status"], "failed")
        self.assertEqual(manifest["predictions_saved"], 1)
        self.assertEqual(len(manifest["entries"]), 1)

    def test_real_persistent_cpu_loader_is_closed_after_cancellation(self):
        pipeline = self.pipeline(workers=1)
        workers = []
        original = pipeline.train_step
        def step(batch):
            workers.extend(pipeline.data_manager.train_loader._iterator._workers)
            result = original(batch)
            if self.requests[0] is None:
                self.request(False)
            return result
        pipeline.train_step = step
        result = pipeline.train()
        self.assertEqual(result["outcome"], "cancelled")
        self.assertTrue(workers)
        self.assertTrue(all(not worker.is_alive() for worker in workers))
        self.assertIsNone(pipeline.data_manager.train_loader._iterator)

    def test_nonpersistent_training_iterator_is_closed_even_with_live_exception_traceback(self):
        pipeline = self.pipeline()
        loader = DataLoader(Rows(5, "owned"), batch_size=2, num_workers=1)
        pipeline.data_manager.train_loader = loader
        workers = []
        get_iterator = loader._get_iterator
        def iterator():
            value = get_iterator()
            workers.extend(value._workers)
            return value
        with patch.object(loader, "_get_iterator", side_effect=iterator), \
             patch.object(pipeline, "compute_loss", side_effect=RuntimeError("loss failed")):
            try:
                pipeline.train()
            except RuntimeError as error:
                self.assertEqual(str(error), "loss failed")
                self.assertTrue(workers)
                self.assertTrue(all(not worker.is_alive() for worker in workers))
            else:
                self.fail("Expected training failure")
        self.assertEqual(self.status(pipeline), "failed")

    def test_nonpersistent_prediction_iterator_is_closed_on_write_failure(self):
        pipeline = self.pipeline(checkpoints=False)
        predictor = Predictor(pipeline.model, pipeline.config)
        loader = DataLoader(Rows(3, "owned"), batch_size=2, num_workers=1)
        workers = []
        get_iterator = loader._get_iterator
        def iterator():
            value = get_iterator()
            workers.extend(value._workers)
            return value
        with patch.object(loader, "_get_iterator", side_effect=iterator), \
             patch.object(predictor, "save_prediction", side_effect=OSError("prediction failed")):
            try:
                predictor.predict_loader(loader, self.root / "worker-failure", stop_requested=lambda: False)
            except OSError as error:
                self.assertEqual(str(error), "prediction failed")
                self.assertTrue(workers)
                self.assertTrue(all(not worker.is_alive() for worker in workers))
            else:
                self.fail("Expected prediction failure")


if __name__ == "__main__":
    unittest.main()
