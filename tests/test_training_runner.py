"""Shared CLI/runner contracts using temporary synthetic CPU data only."""
import copy
from datetime import datetime, timezone
import json
import logging
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch
from uuid import uuid4

import numpy as np
import pandas as pd
import tifffile
import torch

import train_models
from src.models.registry import ModelRegistry
from src.training.execution_hooks import ExecutionControl, StopRequest
from src.training.runner import run_training
from src.utils.config import resolve_config
from src.utils.run_record import write_record


class TinyModel(torch.nn.Conv2d):
    bsize = 32

    def __init__(self):
        super().__init__(1, 1, 1)


class RunnerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.threads = torch.get_num_threads()
        torch.set_num_threads(1)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.threads)

    def setUp(self):
        temporary = tempfile.TemporaryDirectory(prefix="ci runner ")
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        rows = []
        for index, split in enumerate(("train", "train", "val")):
            image, label = self.root / f"image{index}.tif", self.root / f"label{index}.tif"
            tifffile.imwrite(image, np.arange(1024, dtype=np.uint16).reshape(32, 32))
            tifffile.imwrite(label, (np.indices((32, 32))[0] > 16).astype(np.uint8))
            rows.append({"image_path": str(image), "mask_path": str(label), "split": split})
        pd.DataFrame(rows).to_csv(self.root / "data.csv", index=False)
        self.authored = {"device": "cpu", "seed": 23, "csv": {"csv_path": str(self.root / "data.csv")},
            "experiment": {"output_dir": str(self.root / "runs")}, "wandb": {"enabled": False},
            "transform": {"target_size": [32, 32], "enable_augmentation": False},
            "training": {"epochs": 1, "batch_size": 2, "num_workers": 0},
            "checkpoint": {"enabled": False}, "inference": {"context_pad": 0}}
        self.pipelines = []
        def create(kind, config):
            pipeline = ModelRegistry.create_pipeline(kind, config)
            self.pipelines.append(pipeline)
            return pipeline
        self.factory = SimpleNamespace(create_pipeline=create, create_model=lambda *args: TinyModel())

    def config(self):
        return resolve_config("unet", copy.deepcopy(self.authored), mode="train")

    def record(self):
        paths = list((self.root / "runs").glob("*/run.json"))
        self.assertEqual(len(paths), 1)
        return json.loads(paths[0].read_text()), paths[0].parent

    def test_cli_and_shared_runner_use_identical_configuration_objects_and_training(self):
        with patch.object(train_models, "ModelRegistry", self.factory):
            cli = train_models.train_single_model("unet", self.authored)
        baseline = copy.deepcopy(self.pipelines[-1].model.state_dict())
        resolved = self.config()
        bindings = []
        worker = run_training(resolved, registry=self.factory, on_run_created=lambda *args: bindings.append(args))
        self.assertIs(self.pipelines[-1].config, resolved)
        self.assertIs(bindings[0][1], resolved)
        self.assertEqual(len(bindings), 1)
        self.assertEqual(cli["results"], worker["results"])
        for name, value in baseline.items():
            self.assertTrue(torch.equal(value, self.pipelines[-1].model.state_dict()[name]))
        self.assertEqual(set(cli), set(worker))
        self.assertEqual(len(list((self.root / "runs").iterdir())), 2)

    def test_constructor_failure_is_recorded_and_cli_keeps_error_dictionary(self):
        with patch.object(self.factory, "create_model", side_effect=RuntimeError("model failed")), \
             patch.object(train_models, "ModelRegistry", self.factory):
            report = train_models.train_single_model("unet", self.authored)
        self.assertFalse(report["success"])
        self.assertEqual(report["error"], "model failed")
        record, directory = self.record()
        self.assertEqual(record["status"], "failed")
        self.assertEqual(str(directory), report["run_dir"])

    def test_pipeline_constructor_failure_keeps_one_bound_failed_run(self):
        bound = []
        with patch.object(self.factory, "create_pipeline", side_effect=RuntimeError("pipeline failed")):
            with self.assertRaisesRegex(RuntimeError, "pipeline failed"):
                run_training(self.config(), registry=self.factory, on_run_created=lambda *args: bound.append(args))
        self.assertEqual(len(bound), 1)
        self.assertEqual(self.record()[0]["status"], "failed")

    def test_stop_before_pipeline_creation_skips_both_factories_and_is_durable(self):
        request = StopRequest(str(uuid4()), datetime.now(timezone.utc).isoformat())
        control = ExecutionControl(lambda: request)
        with patch.object(self.factory, "create_pipeline", side_effect=AssertionError("must not construct")):
            report = run_training(self.config(), registry=self.factory, control=control)
        self.assertEqual(report["results"]["stop"]["checkpoint_status"], "not_started")
        self.assertEqual(self.record()[0]["status"], "cancelled")
        self.assertTrue((Path(report["run_dir"]) / "training_results.json").is_file())

    def test_request_during_model_creation_skips_setup_forward_and_closes_tracker(self):
        request = [None]
        control = ExecutionControl(lambda: request[0])
        def create(*args):
            request[0] = StopRequest(str(uuid4()), datetime.now(timezone.utc).isoformat())
            return TinyModel()
        with patch.object(self.factory, "create_model", side_effect=create):
            report = run_training(self.config(), registry=self.factory, control=control)
        self.assertEqual(report["results"]["outcome"], "cancelled")
        self.assertIsNone(self.pipelines[-1].optimizer)

    def test_training_keyboard_interrupt_propagates_and_records_failure(self):
        with patch("src.pipeline.base_pipeline.BasePipeline.train", side_effect=KeyboardInterrupt("interrupted")):
            with self.assertRaises(KeyboardInterrupt):
                run_training(self.config(), registry=self.factory)
        self.assertEqual(self.record()[0]["status"], "failed")

    def test_pipeline_error_dictionary_is_not_a_successful_report(self):
        with patch("src.pipeline.base_pipeline.BasePipeline.train", return_value={"error": "legacy error", "success": False}):
            with self.assertRaisesRegex(RuntimeError, "failed training result"):
                run_training(self.config(), registry=self.factory)
        self.assertEqual(self.record()[0]["status"], "failed")

    def test_results_write_failure_overrides_pipeline_completed(self):
        def write(directory, name, value):
            if name == "training_results.json":
                raise OSError("report disk full")
            return write_record(directory, name, value)
        with patch("src.training.runner.write_record", side_effect=write):
            with self.assertRaisesRegex(OSError, "report disk full"):
                run_training(self.config(), registry=self.factory)
        self.assertEqual(self.record()[0]["status"], "failed")

    def test_logging_failure_and_cleanup_failure_cannot_complete(self):
        def setup(*args):
            raise OSError("log disk full")
        with self.assertRaisesRegex(OSError, "log disk full"):
            run_training(self.config(), registry=self.factory, logging_setup=setup)
        self.assertEqual(self.record()[0]["status"], "failed")

    def test_owned_logging_handlers_are_closed_and_prior_handlers_preserved(self):
        root = logging.getLogger()
        prior, level = tuple(root.handlers), root.level
        run_training(self.config(), registry=self.factory)
        self.assertEqual(tuple(root.handlers), prior)
        self.assertEqual(root.level, level)
        directory = self.record()[1]
        # Windows rename is evidence that the owned FileHandler is closed.
        (directory / "logs" / "training.log").rename(directory / "training-closed.log")

    def test_handler_flush_failure_overrides_completed_pipeline(self):
        handler = logging.NullHandler()
        def setup(config, model_name):
            logging.getLogger().addHandler(handler)
            return logging.getLogger(model_name)
        with patch.object(handler, "flush", side_effect=OSError("flush failed")), \
             patch.object(handler, "close", wraps=handler.close) as close:
            with self.assertRaisesRegex(RuntimeError, "runner cleanup failed"):
                run_training(self.config(), registry=self.factory, logging_setup=setup)
            close.assert_called_once()
        self.assertEqual(self.record()[0]["status"], "failed")
        self.assertNotIn(handler, logging.getLogger().handlers)

    def test_model_setup_failure_still_closes_pipeline_tracker(self):
        from unittest.mock import Mock
        closed = Mock()
        create = self.factory.create_pipeline
        def pipeline(*args):
            instance = create(*args)
            instance.tracker.finish = closed
            instance.setup_model = Mock(side_effect=RuntimeError("setup failed"))
            return instance
        with patch.object(self.factory, "create_pipeline", side_effect=pipeline):
            with self.assertRaisesRegex(RuntimeError, "setup failed"):
                run_training(self.config(), registry=self.factory)
        closed.assert_called_once()
        self.assertEqual(self.record()[0]["status"], "failed")

    def test_run_after_train_success_has_durable_predictions_and_one_run(self):
        self.authored["inference"].update(run_after_train=True)
        report = run_training(self.config(), registry=self.factory, control=ExecutionControl(lambda: None))
        self.assertNotIn("outcome", report["results"])
        record, directory = self.record()
        self.assertEqual(record["status"], "completed")
        self.assertEqual(json.loads((directory / "predictions" / "train" / "metrics.json").read_text())["samples"], 2)

    def test_inference_failure_keeps_run_failed_and_closes_tracker(self):
        self.authored["inference"].update(run_after_train=True)
        with patch("src.inference.predictor.Predictor.predict_tensor", side_effect=RuntimeError("prediction failed")):
            with self.assertRaisesRegex(RuntimeError, "prediction failed"):
                run_training(self.config(), registry=self.factory)
        self.assertEqual(self.record()[0]["status"], "failed")
        self.assertIsNone(self.pipelines[-1].tracker.run)

    def test_raw_config_is_rejected_before_any_directory_or_factory(self):
        with self.assertRaises(TypeError):
            run_training(self.authored, registry=self.factory)
        self.assertFalse((self.root / "runs").exists())


if __name__ == "__main__":
    unittest.main()
