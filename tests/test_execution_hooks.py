"""P1-09 explicit, temporary CPU training tests. No Worker/GPU/download/server.

Run separately from tests/run_workbench_tests.py, whose no-training scope stays
unchanged. W&B is an in-memory stub even in the enabled cases.
"""
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch
from uuid import uuid4

import torch
from torch.utils.data import DataLoader

from src.pipeline.unet.unet_pipeline import UnetPipeline
from src.pipeline.cellpose.cellpose_pipeline import CellposePipeline
from src.training.execution_hooks import ExecutionObserver, ExecutionObservationError, batch_samples
from workbench.contracts import LaunchFile, ResourceRequest, TaskPhase
from pydantic import TypeAdapter
from workbench.db import Database
from workbench.events import EventImporter, MetricBatch
from workbench.metrics import MetricsService
from workbench.repository import Repository, TrainSubmission
from workbench.streams import EventReader, Subscription
from workbench.worker_io import AttemptFiles, EventWriter, config_digest, launch_digest, utc_now


class CountingModel(torch.nn.Conv2d):
    def __init__(self, channels):
        super().__init__(1, channels, 1)
        self.calls = 0
        with torch.no_grad():
            self.weight.fill_(0.2)
            self.bias.fill_(0.1)

    def forward(self, value):
        self.calls += 1
        return super().forward(value)


class MemoryRun:
    def __init__(self):
        self.logs = []
        self.finished = False

    def log(self, values, **kwargs):
        self.logs.append(({k: v for k, v in values.items() if not k.startswith("timing/")}, kwargs))

    def finish(self):
        self.finished = True


class TestScheduler:
    def __init__(self, optimizer):
        self.optimizer = optimizer

    def step(self, epoch, metrics):
        for group in self.optimizer.param_groups:
            group["lr"] *= .5

    def get_lr(self):
        return self.optimizer.param_groups[0]["lr"]


class SkippingScaler:
    """CPU substitute for GradScaler's overflow path, not a CUDA claim."""
    def __init__(self):
        self.calls = 0

    def scale(self, loss):
        return loss

    def step(self, optimizer):
        self.calls += 1
        if self.calls % 2:
            optimizer.step()

    def update(self):
        pass


class ExecutionHooksTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.threads = torch.get_num_threads()
        torch.set_num_threads(1)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.threads)

    def setUp(self):
        temporary = tempfile.TemporaryDirectory(prefix="ci p109 ")
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)

    def pipeline(self, kind="unet", *, wandb=False, empty_val=False, validate_train=False, epochs=4, step_frequency=1):
        cls = UnetPipeline if kind == "unet" else CellposePipeline
        pipeline = cls({"model": {"name": kind}, "device": "cpu", "seed": 17,
            "experiment": {"output_dir": str(self.root / "runs")},
            "training": {"epochs": epochs, "batch_size": 2, "num_workers": 0,
                         "accumulation_steps": 2, "max_grad_norm": None, "use_amp": False,
                         "use_bfloat16": False, "use_compile": False},
            "validation": {"frequency": 2, "validate_train": validate_train},
            "logging": {"step_frequency": step_frequency, "epoch_frequency": 3},
            "checkpoint": {"enabled": False}, "wandb": {"enabled": wandb},
            "visualization": {"enabled": False}, "inference": {"run_after_train": False}})
        model = CountingModel(1 if kind == "unet" else 3)
        pipeline.model = model
        pipeline.optimizer = torch.optim.SGD([
            {"params": [model.weight], "lr": .01}, {"params": [model.bias], "lr": .02}])
        pipeline.lr_scheduler = TestScheduler(pipeline.optimizer)
        rows = [{"image": torch.arange(16, dtype=torch.float32).reshape(1, 4, 4) / 16 + i * .01,
                 "label": (torch.arange(16).reshape(1, 4, 4) > 7).float(),
                 "flow": torch.full((2, 4, 4), .05)} for i in range(5)]
        train = DataLoader(rows, batch_size=2, shuffle=False, num_workers=0)
        val = DataLoader([] if empty_val else rows[:3], batch_size=2, num_workers=0)
        modes = []
        pipeline.data_manager = SimpleNamespace(create_train_loader=lambda: train,
            create_val_loader=lambda: val, create_test_loader=lambda: None,
            set_training_mode=modes.append, set_epoch=lambda epoch: None)
        pipeline.test_modes = modes
        pipeline.test_trace = []
        for name in ("on_training_start", "on_epoch_start", "on_step_callback", "on_epoch_callback", "on_training_completion"):
            original = getattr(pipeline, name)
            def spy(*args, _name=name, _original=original, **kwargs):
                pipeline.test_trace.append((_name, args[0] if _name in {"on_epoch_start", "on_step_callback", "on_epoch_callback"} else None))
                return _original(*args, **kwargs)
            setattr(pipeline, name, spy)
        return pipeline

    def execute(self, pipeline, sink=None):
        events = []
        if sink is True:
            sink = lambda kind, payload: events.append((kind, payload))
        pipeline.set_execution_sink(sink)
        memory = MemoryRun()
        with patch.dict(sys.modules, {"wandb": SimpleNamespace(init=lambda **kwargs: memory)}):
            result = pipeline.train()
        for kind, payload in events:
            json.dumps(payload, allow_nan=False)
            if kind == "metric.batch":
                MetricBatch.model_validate(payload)
            elif kind == "task.progress":
                TypeAdapter(TaskPhase).validate_python(payload["phase"])
        self.assertIsNone(pipeline._execution_observer)
        self.assertEqual(len(pipeline.optimizer._optimizer_step_post_hooks), 0)
        return result, events, memory

    @staticmethod
    def points(events, series):
        return [point for kind, payload in events if kind == "metric.batch"
                for point in payload["metrics"] if point["series_key"] == series]

    def test_observation_preserves_both_pipelines_weights_callbacks_and_wandb(self):
        for kind in ("unet", "cellpose"):
            for wandb in (False, True):
                with self.subTest(kind=kind, wandb=wandb):
                    disabled = self.pipeline(kind, wandb=wandb, validate_train=True)
                    expected, _, old_logs = self.execute(disabled)
                    enabled = self.pipeline(kind, wandb=wandb, validate_train=True)
                    actual, events, new_logs = self.execute(enabled, True)
                    self.assertEqual(actual, expected)
                    self.assertEqual(disabled.test_trace, enabled.test_trace)
                    self.assertEqual(old_logs.logs, new_logs.logs)
                    self.assertEqual(new_logs.finished, wandb)
                    self.assertEqual(enabled.global_step, 8)
                    self.assertEqual(enabled.model.calls, 22)  # 12 train + 6 train-eval + 4 val
                    self.assertEqual(disabled.model.calls, enabled.model.calls)
                    for name, value in disabled.model.state_dict().items():
                        self.assertTrue(torch.equal(value, enabled.model.state_dict()[name]), name)
                    train = self.points(events, "train/loss/epoch/batch_mean")
                    val = self.points(events, "val_eval/loss/epoch/validation_result")
                    self.assertEqual([point["axis_value"] for point in train], [0, 1, 2, 3])
                    self.assertEqual([point["axis_value"] for point in val], [1, 3])
                    self.assertEqual([point["value"] for point in val], actual["val_metrics"])
                    self.assertEqual(len(self.points(events, "train_eval/loss/epoch/validation_result")), 2)
                    self.assertEqual([p["value"] for p in self.points(events, "train/samples/epoch/actual")], [5.] * 4)
                    self.assertEqual([p["value"] for p in self.points(events, "val_eval/samples/epoch/actual")], [3., 3.])
                    self.assertEqual(self.points(events, "train/batches/summary/actual")[0]["value"], 12.)
                    self.assertEqual(self.points(events, "train/samples/summary/actual")[0]["value"], 20.)
                    self.assertEqual(enabled.test_modes, [True, False])

    def test_wandb_initialization_failure_keeps_training_and_local_metrics(self):
        pipeline = self.pipeline('cellpose', wandb=True, epochs=2)
        events = []
        pipeline.set_execution_sink(lambda kind, payload: events.append((kind, payload)))
        def unavailable(**kwargs):
            raise RuntimeError('Injected tracking initialization failure; no network access')
        with patch.dict(sys.modules, {'wandb': SimpleNamespace(init=unavailable)}), \
                self.assertLogs('src.training.experiment_logger', level='ERROR'):
            result = pipeline.train()
        self.assertEqual(result['epochs_trained'], 2)
        self.assertFalse(pipeline.tracker.enabled)
        self.assertEqual(len(self.points(events, 'train/loss/epoch/batch_mean')), 2)
        self.assertEqual(len(pipeline.optimizer._optimizer_step_post_hooks), 0)

    def test_accumulation_partial_window_sampling_and_all_lr_groups(self):
        pipeline = self.pipeline(step_frequency=2)
        losses = []
        train_step = pipeline.train_step
        def record(batch):
            output = train_step(batch)
            losses.append(output["loss_tensor"].item())
            return output
        pipeline.train_step = record
        _, events, _ = self.execute(pipeline, True)
        points = self.points(events, "train/loss/optimizer_step/microbatch_mean")
        self.assertEqual([p["axis_value"] for p in points], [2, 4, 6, 8])
        self.assertEqual([p["value"] for p in points], losses[2::3])
        for group, initial in ((0, .01), (1, .02)):
            applied = self.points(events, f"optimizer/lr/group_{group}/optimizer_step/applied")
            after = self.points(events, f"optimizer/lr/group_{group}/epoch/next_epoch")
            self.assertEqual([p["value"] for p in applied], [initial * .5 ** epoch for epoch in range(4)])
            self.assertEqual([p["value"] for p in after], [initial * .5 ** (epoch + 1) for epoch in range(4)])
        epoch_loss = self.points(events, "train/loss/epoch/batch_mean")
        self.assertEqual([p["value"] for p in epoch_loss], [sum(losses[i:i+3]) / 3 for i in range(0, 12, 3)])

    def test_amp_skip_counts_actual_optimizer_calls_without_changing_legacy_axis(self):
        pipeline = self.pipeline()
        pipeline.grad_scaler = SkippingScaler()
        _, events, _ = self.execute(pipeline, True)
        boundaries = [p for kind, p in events if kind == "task.progress" and p.get("stage") == "optimizer_boundary"]
        self.assertEqual(pipeline.global_step, 8)
        self.assertEqual([p["optimizer_updated"] for p in boundaries], [True, False] * 4)
        self.assertEqual([p["global_step"] for p in boundaries], [1, 1, 2, 2, 3, 3, 4, 4])
        self.assertEqual([p["axis_value"] for p in self.points(events, "train/loss/optimizer_step/microbatch_mean")], [1, 2, 3, 4])

    def test_empty_validation_produces_no_fake_validation_curve(self):
        pipeline = self.pipeline(empty_val=True)
        result, events, _ = self.execute(pipeline, True)
        self.assertEqual(result["val_metrics"], [])
        self.assertFalse(any(p.get("phase") == "validating" for kind, p in events))
        self.assertEqual(self.points(events, "val_eval/loss/epoch/validation_result"), [])
        self.assertEqual(len(self.points(events, "train/loss/epoch/batch_mean")), 4)

    def test_resumed_run_has_own_actual_axis_and_explicit_pipeline_offset(self):
        pipeline = self.pipeline(epochs=2)
        pipeline._resume_state = pipeline._capture_training_state(1., 0, [], [])
        pipeline._resume_state["global_step"] = 11
        pipeline.start_epoch = 1
        _, events, _ = self.execute(pipeline, True)
        start = next(p for kind, p in events if kind == "task.progress" and p.get("stage") == "start" and p["phase"] == "training")
        self.assertEqual((start["global_step"], start["pipeline_global_step"], start["global_step_scope"]), (0, 11, "run_invocation"))
        self.assertEqual(pipeline.global_step, 13)
        self.assertEqual([p["axis_value"] for p in self.points(events, "train/loss/optimizer_step/microbatch_mean")], [1, 2])

    def test_disk_failure_is_explicit_records_failed_and_removes_hook(self):
        pipeline = self.pipeline()
        events = []
        def failed(kind, payload):
            if kind == "metric.batch":
                raise OSError("simulated disk full")
            events.append((kind, payload))
        with self.assertRaises(ExecutionObservationError) as failure:
            self.execute(pipeline, failed)
        self.assertIsInstance(failure.exception.__cause__, OSError)
        record = json.loads((pipeline.run_dir / "run.json").read_text(encoding="utf-8"))
        self.assertEqual(record["status"], "failed")
        self.assertEqual(len(pipeline.optimizer._optimizer_step_post_hooks), 0)
        self.assertIsNone(pipeline._execution_observer)
        self.assertFalse(any(p.get("stage") == "loop_finished" for _, p in events))

    def test_checkpoint_events_follow_complete_versions_and_save_failure_emits_none(self):
        from src.training.checkpoint_bundle import verify_bundle
        from src.training.checkpoint_manager import CheckpointManager
        from workbench.events import ArtifactCommit
        pipeline = self.pipeline(epochs=2)
        pipeline.lr_scheduler = None
        pipeline.checkpoint_manager = CheckpointManager({"save_dir": str(self.root / "checkpoints"), "save_frequency": 1})
        _, events, _ = self.execute(pipeline, True)
        commits = [payload for kind, payload in events if kind == "artifact.committed"]
        self.assertEqual(len(commits), 3)  # two periodic + first actual validation best
        for payload in commits:
            ArtifactCommit.model_validate(payload)
            manifest = verify_bundle(payload["path"], expected_sha256=payload["sha256"])
            self.assertEqual(manifest["version"], payload["version"])
        failing = self.pipeline(epochs=1)
        failing.checkpoint_manager = pipeline.checkpoint_manager
        failed_events = []
        with patch.object(failing.checkpoint_manager, "save_checkpoint", side_effect=OSError("save failed")):
            with self.assertRaises(OSError):
                self.execute(failing, lambda kind, payload: failed_events.append((kind, payload)))
        self.assertFalse(any(kind == "artifact.committed" for kind, _ in failed_events))

    def test_disabled_path_does_not_attach_observer(self):
        pipeline = self.pipeline(epochs=1)
        with patch.object(ExecutionObserver, "attach", side_effect=AssertionError("must stay disabled")):
            self.execute(pipeline)

    def test_training_error_removes_hook_and_does_not_publish_completion(self):
        pipeline = self.pipeline()
        events = []
        with patch.object(pipeline, "compute_loss", side_effect=ValueError("synthetic loss failure")):
            with self.assertRaisesRegex(ValueError, "synthetic loss failure"):
                self.execute(pipeline, lambda kind, payload: events.append((kind, payload)))
        self.assertEqual(len(pipeline.optimizer._optimizer_step_post_hooks), 0)
        self.assertFalse(any(p.get("stage") == "loop_finished" for _, p in events))
        self.assertEqual(json.loads((pipeline.run_dir / "run.json").read_text(encoding="utf-8"))["status"], "failed")

    def test_early_stop_summary_counts_completed_work_only(self):
        pipeline = self.pipeline(epochs=8)
        pipeline.config["early_stopping"].update(enabled=True, patience=1, min_delta=1000.)
        result, events, _ = self.execute(pipeline, True)
        self.assertTrue(result["early_stopping"]["triggered"])
        self.assertEqual(result["epochs_trained"], 4)
        self.assertEqual(self.points(events, "train/epochs/summary/actual")[0]["value"], 4.)
        self.assertEqual(self.points(events, "train/optimizer_steps/summary/actual")[0]["value"], 8.)

    def test_full_accumulation_window_loss_is_mean_not_last_batch(self):
        pipeline = self.pipeline(epochs=1)
        losses = []
        train_step = pipeline.train_step
        def record(batch):
            output = train_step(batch)
            losses.append(output["loss_tensor"].item())
            return output
        pipeline.train_step = record
        _, events, _ = self.execute(pipeline, True)
        points = self.points(events, "train/loss/optimizer_step/microbatch_mean")
        self.assertEqual([p["value"] for p in points], [(losses[0] + losses[1]) / 2, losses[2]])

    def test_fused_counting_is_rejected_before_training_and_sink_cannot_change_midrun(self):
        pipeline = self.pipeline()
        pipeline.optimizer.param_groups[0]["fused"] = True
        with self.assertRaisesRegex(ExecutionObservationError, "Fused"):
            self.execute(pipeline, True)
        self.assertEqual(pipeline.model.calls, 0)
        self.assertEqual(len(pipeline.optimizer._optimizer_step_post_hooks), 0)
        pipeline.optimizer.param_groups[0].pop("fused")
        with self.assertRaises(TypeError):
            pipeline.set_execution_sink(42)
        def reconfigure(kind, payload):
            pipeline.set_execution_sink(None)
        with self.assertRaises(ExecutionObservationError) as failure:
            self.execute(pipeline, reconfigure)
        self.assertIsInstance(failure.exception.__cause__, RuntimeError)

    def test_nonfinite_missing_and_tensor_values_have_honest_status(self):
        pipeline = self.pipeline()
        observer = ExecutionObserver(lambda *args: None, pipeline.optimizer, 1)
        for value, status in ((None, "UNAVAILABLE"), (float("nan"), "NONFINITE"), (float("inf"), "NONFINITE")):
            point = observer.point("loss", value, split="train", axis="summary", aggregation="actual")
            MetricBatch.model_validate({"metrics": [point]})
            self.assertEqual(point["value_status"], status)
            self.assertIsNone(point["value"])
        with self.assertRaises(TypeError):
            observer.point("loss", torch.tensor(1.), split="train", axis="summary", aggregation="actual")
        self.assertIsNone(batch_samples({"unknown": torch.zeros(2)}))

    def test_events_persist_import_query_and_replay_idempotently(self):
        database = Database(self.root / "workspace")
        database.initialize()
        repo = Repository(database)
        submission = {"resolved_config": {"fixture": True}}
        task = repo.create_train(TrainSubmission(model_name="fixture", pipeline_type="fixture",
            resolved_config=submission["resolved_config"], config_digest=config_digest(submission["resolved_config"])),
            idempotency_key=str(uuid4())).task
        for state in ("PREFLIGHT", "QUEUED"):
            task = repo.transition(task.id, expected_state=task.state, expected_version=task.version, target=state, reason="fixture")
        nonce = str(uuid4())
        files = AttemptFiles(database.workspace, task.id, nonce)
        values = dict(schema_version=1, task_id=task.id, run_id=task.run_id, attempt_nonce=nonce,
            kind="train", created_at=utc_now(), executable=str(Path(sys.executable).resolve()), cwd=str(Path.cwd()),
            task_dir=str(files.directory), submission_path=str(files.path("submission.json")),
            resource=ResourceRequest().model_dump(mode="json"), config_digest=config_digest(submission["resolved_config"]), launch_digest="0" * 64)
        values["launch_digest"] = launch_digest(values)
        launch = LaunchFile(**values)
        repo.reserve(task.id, expected_version=task.version, attempt_nonce=nonce, launch_digest=launch.launch_digest, launch=launch)
        files.prepare(launch, submission)
        with EventWriter(files, launch) as writer:
            self.execute(self.pipeline(), writer.append)
        importer = EventImporter(database)
        imported = importer.import_task(task.id, final=True)
        self.assertIsNone(imported.gap)
        self.assertGreater(len(imported.events), 20)
        self.assertEqual(importer.import_task(task.id, final=True).events, [])
        curve = MetricsService(database).query(task.run_id, series_key="val_eval/loss/epoch/validation_result")
        self.assertEqual([p["axis_value"] for p in curve["points"]], [1, 3])
        subscription = Subscription(task_ids=[task.id])
        page = EventReader(database).page(subscription, limit=500)
        observed = [p for p in page["items"] if p["type"] in {"task.progress", "metric.batch"}]
        self.assertEqual(len(observed), writer.last_source_seq)
        self.assertEqual(EventReader(database).page(subscription, after=page["next_after_event_id"])["items"], [])


if __name__ == "__main__":
    unittest.main()
