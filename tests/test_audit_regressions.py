"""Small CPU regressions for the audit fixes; no external data or model downloads.

Run: python -m unittest discover -s tests -p test_audit_regressions.py
"""

import copy
import importlib.util
import logging
import random
import shutil
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, mock_open, patch

import numpy as np
import pandas as pd
import torch

from src.training.weight_loading import load_model_weights
from src.training.checkpoint_manager import CheckpointManager
from src.pipeline.base_pipeline import BasePipeline
from src.evaluation.instance_metrics import InstanceMetrics
from src.dataloader.base_data_manager import BaseDataManager
from src.dataloader.csv_dataset import CSVDataset, create_dataset, create_dataloader
from src.utils.transforms import build_pixel_degradation_batch_plan, random_pixel_degradation
from src.utils.net_utils import _forward
import train_models


class LossPipeline(BasePipeline):
    def prepare_data(self, batch):
        return {"input": batch["image"], "targets": batch["label"]}

    def compute_loss(self, predictions, targets):
        return torch.nn.functional.mse_loss(predictions, targets)

    def postprocess_predictions(self, predictions):
        return predictions

    def inference_dataset(self, dataset_name, data_loader, output_dir):
        return {}




class WrappedModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.net = torch.nn.Linear(2, 2)

    def forward(self, x):
        return self.net(x)


class AuditRegressions(unittest.TestCase):
    def pipeline(self, **overrides):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        config = {"device": "cpu", "seed": 123, "training": {}, "inference": {},
                  "experiment": {"output_dir": directory.name}}
        config.update(overrides)
        return LossPipeline(config)

    def test_weight_formats_and_wrapper_prefixes(self):
        source = WrappedModel()
        for checkpoint in (
            source.state_dict(), {"model_state_dict": source.state_dict(), "epoch": 3},
            {"state_dict": {"module._orig_mod." + k: v for k, v in source.state_dict().items()}},
            {"model": source.net.state_dict()},
        ):
            with self.subTest(keys=list(checkpoint)):
                target = WrappedModel()
                load_model_weights(target, checkpoint, strict=True)
                for a, b in zip(source.parameters(), target.parameters()):
                    torch.testing.assert_close(a, b)
                leaf = torch.nn.Linear(2, 2)
                load_model_weights(leaf, checkpoint, strict=True)
                torch.testing.assert_close(leaf.weight, source.net.weight)

    def test_incompatible_weights_fail_before_mutation(self):
        target = torch.nn.Linear(2, 2)
        before = copy.deepcopy(target.state_dict())
        for checkpoint in ({"unrelated": torch.ones(1)},
                           {"weight": torch.ones(3, 3), "bias": torch.ones(2)}):
            with self.assertRaises(RuntimeError):
                load_model_weights(target, checkpoint)
            torch.testing.assert_close(target.state_dict(), before)
        with self.assertRaises(RuntimeError):
            load_model_weights(target, {"weight": torch.ones(2, 2)}, strict=True)
        torch.testing.assert_close(target.state_dict(), before)

    def test_export_uses_extracted_complete_weights(self):
        path = Path(__file__).resolve().parents[1] / "export_onnx/transfer_to_onnx.py"
        spec = importlib.util.spec_from_file_location("audit_export", path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        source, target = WrappedModel(), WrappedModel()
        with tempfile.TemporaryDirectory() as directory:
            checkpoint = Path(directory) / "weights.pth"
            torch.save({"model_state_dict": source.state_dict()}, checkpoint)
            module.load_checkpoint_weights(target, str(checkpoint))
        torch.testing.assert_close(source(torch.ones(1, 2)), target(torch.ones(1, 2)))

    def test_missing_split_rejected_before_image_loading(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "data.csv"
            pd.DataFrame({"image_path": ["missing.tif"], "mask_path": ["missing_mask.tif"]}).to_csv(path, index=False)
            with self.assertRaisesRegex(ValueError, "split"):
                create_dataset(path)

    def test_explicit_nonpersistent_workers_respected(self):
        dataset = torch.utils.data.TensorDataset(torch.ones(2, 1))
        dataset._sample_weights = None
        with patch("src.dataloader.csv_dataset.create_dataset", return_value=dataset):
            loader = create_dataloader("unused.csv", num_workers=1, persistent_workers=False,
                                       is_training=True, shuffle=False)
        self.assertFalse(loader.persistent_workers)

    def test_merge_is_recursive_without_mutating_inputs(self):
        model = {"training": {"optimizer": {"lr": 0.1, "weight_decay": 0.01}}}
        override = {"training": {"optimizer": {"lr": 0.2}}}
        merged = train_models.merge_configs(override, model)
        self.assertEqual(merged["training"]["optimizer"], {"lr": 0.2, "weight_decay": 0.01})
        merged["training"]["optimizer"]["lr"] = 9
        self.assertEqual(model["training"]["optimizer"]["lr"], 0.1)
        self.assertEqual(override["training"]["optimizer"]["lr"], 0.2)

    def test_cli_configuration_is_final_before_construction(self):
        seen = {}
        class FakePipeline:
            def __init__(self, config):
                seen.update(copy.deepcopy(config))
            def setup_model(self, model):
                self.model_config = model
            def train(self, config):
                return {"ok": True}
        factory = SimpleNamespace(create_pipeline=lambda kind, config: FakePipeline(config),
                                  create_model=lambda name, config: config)
        config = {"model": {"device": "cuda"}, "csv": {"csv_path": "data/dataset.csv"},
                  "checkpoint": {"save_every_n_epochs": 100, "monitor_metric": "old"},
                  "early_stopping": {"enabled": True, "patience": 13, "min_delta": 0.2},
                  "inference": {"datasets": {"train": True}}}
        with tempfile.TemporaryDirectory() as directory, \
                patch.object(train_models, "setup_logging", return_value=logging.getLogger("test")), \
                patch.object(train_models, "ModelRegistry", factory):
            result = train_models.train_single_model(
                "unet", config, Path(directory), device="cpu", batch_size=4,
                inference_datasets=["test"], resume="resume.pth",
                save_frequency=7, checkpoint_monitor="loss", patience=3)
            self.assertNotIn("error", result)
            self.assertEqual(seen["inference"]["output_dir"], str(Path(result["run_dir"]) / "predictions"))
            self.assertTrue((Path(result["run_dir"])/"resolved_config.yaml").is_file())
        self.assertEqual(seen["inference"]["datasets"], {"train": False, "val": False, "test": True})
        self.assertEqual(seen["device"], "cpu")
        self.assertNotIn("device", seen["model"])
        self.assertNotIn("loader", seen)
        self.assertEqual(seen["training"]["batch_size"], 4)
        self.assertEqual(seen["checkpoint"]["save_frequency"], 7)
        self.assertEqual(seen["checkpoint"]["monitor"], "loss")
        self.assertEqual(seen["early_stopping"]["patience"], 3)
        self.assertEqual(seen["early_stopping"]["min_delta"], 0.2)
        self.assertTrue(seen["checkpoint"]["load_checkpoint"]["resume_epoch"])

    def test_inference_never_reloads_training_initializer(self):
        pipeline = self.pipeline()
        pipeline.config["checkpoint"] = {"load_checkpoint": {"enabled": True, "path": "old.pth"}}
        self.assertIsNone(pipeline._resolve_inference_checkpoint())
        self.assertEqual(pipeline._resolve_inference_checkpoint("explicit.pth"), "explicit.pth")
        pipeline.inference_config["weights"] = "best"
        with self.assertRaises(ValueError):
            pipeline._resolve_inference_checkpoint()
        with tempfile.TemporaryDirectory() as directory:
            best = Path(directory) / "this_run_best.pth"
            best.touch()
            pipeline._best_checkpoint_path = str(best)
            self.assertEqual(pipeline._resolve_inference_checkpoint(), str(best))

    def test_empty_validation_and_raw_logits_are_not_instance_labels(self):
        pipeline = LossPipeline({"device": "cpu"})
        pipeline.model = torch.nn.Identity()
        self.assertEqual(pipeline.validate_epoch([]), {})
        batch = {"image": torch.full((2, 3, 4, 4), 0.5), "label": torch.zeros(2, 3, 4, 4)}
        self.assertEqual(pipeline.validate_epoch([batch]), {"loss": 0.25})

    def test_metric_names_and_missing_confidence(self):
        pipeline = InstanceMetrics({"metrics": {"min_pixels": 1}})
        gt = np.array([[1, 1, 0, 2], [1, 1, 0, 2]], dtype=np.int32)
        pred = np.where(gt == 1, 1, 0).astype(np.int32)
        pipeline.update(pred, gt)
        self.assertNotIn("ap_50", pipeline.compute())
        self.assertAlmostEqual(pipeline.compute()["jaccard_50"], 0.5)
        pipeline.reset()
        pipeline.update(pred, gt, cellprob=np.ones_like(gt, dtype=np.float32))
        self.assertAlmostEqual(pipeline.compute()["ap_50"], 0.5)


    def test_data_manager_modes_keep_eval_splits_in_eval(self):
        class Dataset:
            def set_training_mode(self, enabled):
                self.training = enabled
        manager = SimpleNamespace(**{f"{split}_loader": SimpleNamespace(dataset=Dataset())
                                     for split in ("train", "val", "test")})
        BaseDataManager.set_training_mode(manager, True)
        self.assertTrue(manager.train_loader.dataset.training)
        self.assertFalse(manager.val_loader.dataset.training)
        self.assertFalse(manager.test_loader.dataset.training)
        BaseDataManager.set_training_mode(manager, False)
        self.assertFalse(manager.train_loader.dataset.training)


    def test_target_size_none_preserves_full_image_and_targets(self):
        image = np.arange(8 * 10 * 3).reshape(8, 10, 3)
        label = np.arange(3 * 8 * 10).reshape(3, 8, 10)
        for dataset_type in (CSVDataset,):
            for training in (False, True):
                for enabled in (False, True):
                    with self.subTest(dataset=dataset_type.__name__, training=training, enabled=enabled):
                        dataset = dataset_type.__new__(dataset_type)
                        dataset.is_training = training
                        dataset.transform_config = {"target_size": None, "enable_augmentation": enabled}
                        dataset._target_size = None
                        dataset._enable_augmentation = enabled
                        result = dataset._apply_transforms(image, label)
                        self.assertIs(result[0], image)
                        self.assertIs(result[1], label)

    def test_fixed_input_size_is_independent_of_random_augmentation(self):
        for dataset_type in (CSVDataset,):
            # Validation is deterministic for either flag; training without
            # augmentation still supplies the network's required input size.
            for training, enabled in ((False, False), (False, True), (True, False)):
                for height, width in ((300, 320), (200, 180)):
                    image = np.arange(height * width * 3).reshape(height, width, 3)
                    expected = np.zeros((256, 256, 3), dtype=image.dtype)
                    if height == 300:
                        expected[:] = image[22:278, 32:288]
                    else:
                        expected[28:228, 38:218] = image
                    for flow in (False, True):
                        with self.subTest(dataset=dataset_type.__name__, training=training,
                                          enabled=enabled, shape=image.shape, flow=flow):
                            dataset = dataset_type.__new__(dataset_type)
                            dataset.is_training = training
                            dataset.transform_config = {"target_size": (256, 256), "enable_augmentation": enabled}
                            dataset._target_size = (256, 256)
                            dataset._enable_augmentation = enabled
                            label = image.transpose(2, 0, 1) if flow else image[..., 0]
                            expected_label = expected.transpose(2, 0, 1) if flow else expected[..., 0]
                            with patch("src.dataloader.csv_dataset.random_rotate_and_resize") as csv_aug:
                                if dataset_type is CSVDataset:
                                    result = dataset._apply_transforms(image, label, semantic_mask=image[..., 0])
                                    np.testing.assert_array_equal(result[2], expected[..., 0])
                                else:
                                    result = dataset._apply_transforms(image, label)
                                csv_aug.assert_not_called()
                            np.testing.assert_array_equal(result[0], expected)
                            np.testing.assert_array_equal(result[1], expected_label)

    def test_augmentation_follows_seed_and_preserves_explicit_rng(self):
        image = np.linspace(0, 1, 16 * 16 * 3).reshape(16, 16, 3).astype(np.float32)
        def sample():
            plan = build_pixel_degradation_batch_plan(12, 0.75)
            output = random_pixel_degradation(image, batch_plan=0)
            return plan, output
        np.random.seed(19)
        a = sample()
        np.random.seed(19)
        b = sample()
        np.testing.assert_array_equal(a[0], b[0])
        np.testing.assert_array_equal(a[1], b[1])
        np.testing.assert_array_equal(
            build_pixel_degradation_batch_plan(20, 0.5, rng=np.random.RandomState(9)),
            build_pixel_degradation_batch_plan(20, 0.5, rng=np.random.RandomState(9)))

    def test_tiler_forward_uses_actual_parameter_device(self):
        class Model(torch.nn.Conv2d):
            device = torch.device("cuda")  # stale user metadata must not move inputs
        model = Model(1, 1, 1).cpu()
        output = _forward(model, np.ones((1, 1, 3, 3), dtype=np.float32))
        self.assertEqual(output.shape, (1, 1, 3, 3))

    def test_checkpoint_roundtrip_and_rng_state(self):
        pipeline = self.pipeline()
        pipeline.model = WrappedModel()
        pipeline.optimizer = torch.optim.Adam(pipeline.model.parameters(), lr=0.01)
        pipeline.lr_scheduler = torch.optim.lr_scheduler.StepLR(pipeline.optimizer, 2)
        pipeline.grad_scaler = torch.amp.GradScaler("cpu", init_scale=128.0)
        pipeline.global_step = 17
        pipeline.data_manager = SimpleNamespace(generator=torch.Generator().manual_seed(5))
        with tempfile.TemporaryDirectory() as directory:
            pipeline.checkpoint_manager = CheckpointManager({"save_dir": directory, "monitor": "val_loss"})
            pipeline.checkpoint_manager.best_metric = 0.25
            state = pipeline._capture_training_state(0.25, 2, [0.5], [0.25])
            expected = (random.random(), np.random.rand(), torch.rand(2),
                        torch.rand(2, generator=pipeline.data_manager.generator))
            path = pipeline.checkpoint_manager.save_checkpoint(
                pipeline.model, pipeline.optimizer, pipeline.lr_scheduler, 4, {"loss": 0.25},
                additional_info={"training_state": state})
            # Exercise PyTorch's default safe loader, not only the manager's
            # trusted legacy loader (weights_only=False).
            safe_loaded = torch.load(path, map_location="cpu")
            explicit_safe = torch.load(path, map_location="cpu", weights_only=True)
            self.assertEqual(safe_loaded["additional_info"]["training_state"]["numpy_rng"],
                             explicit_safe["additional_info"]["training_state"]["numpy_rng"])
            loaded = pipeline.load_checkpoint(path, load_optimizer=True, load_lr_scheduler=True)
            pipeline.grad_scaler = torch.amp.GradScaler("cpu", init_scale=1.0)
            pipeline._restore_training_state(safe_loaded["additional_info"]["training_state"])
            actual = (random.random(), np.random.rand(), torch.rand(2),
                      torch.rand(2, generator=pipeline.data_manager.generator))
        self.assertEqual(pipeline.global_step, 17)
        self.assertEqual(pipeline.grad_scaler.get_scale(), 128.0)
        self.assertEqual(actual[:2], expected[:2])
        torch.testing.assert_close(actual[2:], expected[2:])

    def test_numpy_rng_restores_cached_gaussian_and_legacy_tuple(self):
        pipeline = self.pipeline()
        np.random.seed(47)
        np.random.normal()  # Leaves a cached Gaussian in the MT19937 state.
        state = pipeline._capture_training_state(0.2, 0, [], [])
        legacy = {**state, "numpy_rng": np.random.get_state()}
        self.assertEqual(state["numpy_rng"]["has_gauss"], 1)
        expected = np.random.normal(size=5)
        for snapshot in (state, legacy):
            pipeline._restore_training_state(snapshot)
            np.testing.assert_array_equal(np.random.normal(size=5), expected)

    def test_resume_keeps_best_after_relocation_without_improvement(self):
        def control_pipeline(save_dir, epochs, loss):
            pipeline = self.pipeline(training={"epochs": epochs},
                                     checkpoint={"enabled": True, "save_dir": str(save_dir), "save_every_n_epochs": 1},
                                     inference={"weights": "best"})
            pipeline.model = WrappedModel()
            pipeline.optimizer = torch.optim.SGD(pipeline.model.parameters(), lr=0.01)
            pipeline.data_manager = SimpleNamespace(set_training_mode=Mock())
            loader = torch.utils.data.DataLoader(torch.ones(1, 1), batch_size=1)
            pipeline.get_data_loaders = lambda: (loader, loader, [])
            # No parameter is connected to this synthetic loss: only the real
            # save/resume/control flow is exercised, not model training.
            pipeline.train_step = lambda batch: {"loss_tensor": torch.tensor(1.0, requires_grad=True),
                                                 "predictions": torch.zeros(1)}
            pipeline.validate_epoch = Mock(return_value={"loss": loss})
            return pipeline

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            first = control_pipeline(root / "original", 1, 0.25)
            first.train(first.config)
            original = Path(first._resolve_inference_checkpoint())
            best_bytes = original.read_bytes()
            best_state = torch.load(original)["additional_info"]["training_state"]
            self.assertEqual(best_state["best_checkpoint_path"], "best_model.pth")
            moved = root / "moved"
            shutil.move(str(original.parent), str(moved))
            for filename in ("best_model.pth", "checkpoint_epoch_0000.pth"):
                with self.subTest(resume_from=filename):
                    output_dir = root / ("resumed_" + filename)
                    resumed = control_pipeline(output_dir, 2, 0.5)
                    resumed._pending_checkpoint_load = {
                        "path": str(moved / filename), "load_optimizer": True, "resume_epoch": True}
                    resumed._load_pending_checkpoint()
                    self.assertEqual(resumed.start_epoch, 1)
                    resumed.train(resumed.config)
                    best = Path(resumed._resolve_inference_checkpoint())
                    # P1-10 binds the selected immutable version, not the
                    # mutable root alias; relocation retains its exact bytes.
                    best.relative_to(moved / "checkpoint_versions")
                    self.assertEqual(best.read_bytes(), best_bytes)
                    self.assertEqual(resumed.checkpoint_manager.best_metric, 0.25)
                    self.assertFalse((output_dir / "best_model.pth").exists())
                    # The next regular checkpoint must retain the same reference
                    # even when continuation writes into another directory.
                    next_path = output_dir / "checkpoint_epoch_0001.pth"
                    next_checkpoint = resumed.checkpoint_manager.load_checkpoint(next_path, resumed.model, load_weight=False)
                    next_state = next_checkpoint["additional_info"]["training_state"]
                    next_best = Path(next_state["best_checkpoint_path"])
                    next_best.relative_to(output_dir / "checkpoint_versions")
                    self.assertEqual(next_best.read_bytes(), best_bytes)
                    self.assertEqual(next_state["global_step"], 2)

    def test_missing_or_legacy_best_reference_never_selects_arbitrary_weights(self):
        pipeline = self.pipeline(inference={"weights": "best"})
        state = pipeline._capture_training_state(0.25, 1, [], [])
        with tempfile.TemporaryDirectory() as directory:
            pipeline.checkpoint_manager = CheckpointManager({"save_dir": directory})
            (Path(directory) / "best_model.pth").touch()  # Unrelated file must not be guessed.
            legacy = {k: v for k, v in state.items() if k != "best_checkpoint_path"}
            pipeline._restore_training_state(legacy)
            with self.assertRaises(ValueError):
                pipeline._resolve_inference_checkpoint()
            pipeline._restore_training_state({**state, "best_checkpoint_path": "missing_best.pth"})
            with self.assertRaisesRegex(FileNotFoundError, "Best checkpoint is missing"):
                pipeline._resolve_inference_checkpoint()
            pipeline.inference_config["weights"] = "current"
            self.assertIsNone(pipeline._resolve_inference_checkpoint())



    def test_missing_requested_checkpoint_fails(self):
        with self.assertRaises(FileNotFoundError):
            self.pipeline(checkpoint={"load_checkpoint": {"enabled": True, "path": "nonexistent_audit.pth"}})

    def test_empty_validation_does_not_drive_scheduler_or_best(self):
        # Exercise control flow with a synthetic loss and a mocked optimizer;
        # no model parameters are trained and no data files are opened.
        pipeline = self.pipeline(training={"epochs": 1}, early_stopping={"enabled": True, "patience": 1})
        pipeline.model = torch.nn.Identity()
        pipeline.optimizer = Mock(param_groups=[])
        pipeline.lr_scheduler = Mock()
        pipeline.data_manager = SimpleNamespace(set_training_mode=Mock())
        loader = torch.utils.data.DataLoader(torch.ones(1, 1), batch_size=1)
        pipeline.get_data_loaders = lambda: (loader, [], [])
        pipeline.train_step = lambda batch: {"loss_tensor": torch.tensor(1.0, requires_grad=True),
                                             "predictions": torch.zeros(1)}
        result = pipeline.train(pipeline.config)
        self.assertEqual(result["val_metrics"], [])
        self.assertIsNone(result["final_metrics"]["best_val_loss"])
        self.assertFalse(result["early_stopping"]["triggered"])
        pipeline.lr_scheduler.step.assert_called_once_with(0, {})

    def test_explicit_resume_restores_epoch_and_training_state(self):
        pipeline = self.pipeline()
        pipeline.model = WrappedModel()
        pipeline.optimizer = torch.optim.Adam(pipeline.model.parameters())
        pipeline.lr_scheduler = torch.optim.lr_scheduler.StepLR(pipeline.optimizer, 2)
        state = pipeline._capture_training_state(0.3, 2, [0.4], [0.3])
        with tempfile.TemporaryDirectory() as directory:
            manager = CheckpointManager({"save_dir": directory})
            path = manager.save_checkpoint(pipeline.model, pipeline.optimizer, pipeline.lr_scheduler,
                                           7, {"loss": 0.3}, additional_info={"training_state": state})
            pipeline._pending_checkpoint_load = {"path": path, "load_optimizer": True,
                                                 "load_lr_scheduler": True, "resume_epoch": True}
            pipeline._load_pending_checkpoint()
        self.assertEqual(pipeline.start_epoch, 8)
        self.assertEqual(pipeline._resume_state["patience_counter"], 2)

    def test_no_ema_or_hpo_training_interfaces_remain(self):
        import inspect
        self.assertNotIn("use_ema", inspect.signature(BasePipeline.validate_epoch).parameters)
        self.assertNotIn("hpo_callback", inspect.signature(BasePipeline.train).parameters)
        self.assertFalse(hasattr(self.pipeline(), "ema"))

    def test_offline_flow_targets_and_wandb_validation(self):
        from src.pipeline.cellpose.cellpose_pipeline import CellposePipeline
        with patch.object(BasePipeline, "_init_data_manager") as initialize:
            pipeline = CellposePipeline({"device": "cpu", "wandb": {"enabled": False},
                                             "visualization": {"enabled": False}})
        initialize.assert_called_once()
        pipeline.model = torch.nn.Identity()
        labels = torch.zeros(1, 3, 8, 8)
        labels[:, 0, 1:4, 1:4] = 2
        batch = {"image": torch.zeros(1, 3, 8, 8), "label": labels,
                 "label_type": ["flow_labels"]}
        first = pipeline.validate_epoch([batch])
        labels[:, 0, 1:4, 1:4] = 9
        second = pipeline.validate_epoch([batch])
        self.assertAlmostEqual(first["loss"], second["loss"])
        self.assertGreater(first["loss"], 0)


if __name__ == "__main__":
    unittest.main()
