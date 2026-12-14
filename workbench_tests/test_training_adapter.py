"""P1-12: real hidden Windows CPU training Workers and failure evidence."""
from copy import deepcopy
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch
from uuid import uuid4

from fastapi.testclient import TestClient
from workbench.app import AppSettings, create_app
from workbench.contracts import TaskState, ResultFile, ControlAck
from workbench.preflight import PreflightService, BackgroundPreflight
from workbench.supervisor import Supervisor
from workbench.worker_io import AttemptFiles
from src.utils.local_paths import io_path
from workbench.repository import VersionConflict

ROOT = Path(__file__).resolve().parents[1]
HARNESS = ROOT / "workbench_tests/fixtures/training_worker.py"
TERMINAL = {"COMPLETED", "FAILED", "CANCELLED", "INTERRUPTED"}


@unittest.skipUnless(os.name == "nt", "Windows Worker/Job validation")
class TrainingAdapterTests(unittest.TestCase):
    def setUp(self):
        # Only test data generation imports scientific packages in this process.
        import numpy as np
        import pandas as pd
        import tifffile
        self.temporary = tempfile.TemporaryDirectory(prefix="ci training adapter ")
        self.root = Path(self.temporary.name).resolve()
        self.workspace = self.root / "工作区 with spaces"
        self.data = self.root / "原始数据"
        self.data.mkdir()
        rows = []
        for i, split in enumerate(("train", "train", "val")):
            tifffile.imwrite(self.data / f"image{i}.tif", np.arange(1024, dtype=np.uint16).reshape(32, 32))
            tifffile.imwrite(self.data / f"label{i}.tif", (np.indices((32, 32))[0] > 16).astype(np.uint8))
            rows.append({"image_path": f"image{i}.tif", "mask_path": f"label{i}.tif", "split": split})
        self.csv = self.data / "input.csv"
        pd.DataFrame(rows).to_csv(self.csv, index=False)
        self.authored = {"device": "cpu", "seed": 31, "experiment": {"output_dir": str(self.root / "external-runs")},
            "csv": {"csv_path": str(self.csv), "data_root": str(self.data)},
            "model": {"architecture": "unet", "pretrained_model": None},
            "training": {"epochs": 2, "batch_size": 2, "num_workers": 0},
            "logging": {"level": "WARNING", "step_frequency": 1, "epoch_frequency": 1},
            "checkpoint": {"enabled": True, "save_frequency": 99, "save_best": False},
            "transform": {"target_size": [32, 32], "enable_augmentation": False},
            "wandb": {"enabled": False}, "inference": {"context_pad": 0}}
        self.actors, self.children = [], []
        self.mode = "complete"
        self.preparation = PreflightService(self.workspace)

    def tearDown(self):
        from workbench.processes.identity import inspect, terminate_verified
        for actor in reversed(self.actors):
            actor.close()
        for process, identity, files in self.children:
            if inspect(identity).state == "matched":
                terminate_verified(identity, timeout=5)
            process.wait(timeout=10)
        # Only this test-owned resolved root; long descendants exceed MAX_PATH.
        import shutil
        self.assertEqual(self.root.parent, Path(tempfile.gettempdir()).resolve())
        self.assertTrue(self.root.name.startswith("ci training adapter "))
        shutil.rmtree("\\\\?\\" + str(self.root))
        self.temporary.cleanup()

    def launch(self, launch, workspace):
        from workbench.processes.windows import worker_creation_flags
        from workbench.processes.identity import observe_spawn
        files = AttemptFiles(workspace, launch.task_id, launch.attempt_nonce)
        with files.path("stdout.log").open("ab", buffering=0) as out, files.path("stderr.log").open("ab", buffering=0) as err:
            process = subprocess.Popen([sys.executable, "-B", "-u", str(HARNESS), str(workspace.root),
                launch.task_id, launch.attempt_nonce, self.mode], cwd=ROOT, stdin=subprocess.DEVNULL,
                stdout=out, stderr=err, shell=False, close_fds=True, creationflags=worker_creation_flags())
        self.children.append((process, observe_spawn(process, launch.executable), files))
        return process

    def start(self):
        actor = Supervisor(self.workspace, preflight=BackgroundPreflight(self.preparation), launcher=self.launch, poll_interval=.03)
        self.actors.append(actor)
        actor.start()
        return actor

    def submit(self, actor):
        schema = self.preparation.configuration.schema("unet", "train")
        request = {"model_name": "unet", "mode": "train", "schema_hash": schema["schema_hash"],
                   "authored": deepcopy(self.authored), "overrides": {"training.optimizer.lr": .003}}
        prepared = self.preparation.prepare(request, persist=True)
        self.assertTrue(prepared["report"]["passed"], prepared)
        submission = self.preparation.submission(prepared["preparation_id"])
        created = actor.call("create_train", submission=submission, idempotency_key=str(uuid4()))
        actor.call("submit", task_id=created.task.id, expected_version=created.task.version)
        return created.task.id, submission

    def wait(self, predicate, timeout=65):
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            value = predicate()
            if value:
                return value
            time.sleep(.04)
        messages = []
        for _, _, files in self.children:
            messages.append(files.path("stderr.log").read_text(encoding="utf-8", errors="replace")[-4500:])
        self.fail("Timed out waiting for CPU Worker: " + "\n".join(messages))

    def boundary_files(self, identifier):
        for _, _, files in self.children:
            if files.task_id == identifier and files.path("fixture.ready").exists():
                return files
        return None

    def diagnostics(self, actor, identifier):
        row = actor.repository.task_record(identifier)
        text = str(row["error_json"]) + "\n" + str(json.loads(row["payload_json"]).get("ingest_gap"))
        if row["attempt_nonce"]:
            files = AttemptFiles(self.workspace, identifier, row["attempt_nonce"])
            text += "\n" + files.path("stderr.log").read_text(encoding="utf-8", errors="replace")[-4000:]
        return text

    def terminal(self, actor, identifier):
        def ready():
            task = actor.call("get_task", task_id=identifier)
            # Independent read snapshots may observe the durable terminal
            # state before the following resource-release transaction commits.
            return task if task.state.value in TERMINAL and task.reserved_resource is None else None
        return self.wait(ready)

    def evidence(self, actor, task):
        files = AttemptFiles(self.workspace, task.id, task.attempt_nonce)
        result = files.read_model("result.json", ResultFile)
        run = actor.repository.get_run(task.run_id)
        self.assertEqual(result.pipeline_run_id, run.pipeline_run_id)
        self.assertEqual(result.run_dir, run.run_dir)
        self.assertTrue(result.cleanup_complete)
        self.assertIsNone(task.reserved_resource)
        row = actor.repository.task_record(task.id)
        evidence = json.loads(row["payload_json"])["finalizing_exit"]["evidence"]
        self.assertTrue(evidence["root_exited"] and evidence["children_exited"])
        self.assertEqual(len(list(files.path("pipeline_runs").iterdir())), 1)
        return files, result, io_path(run.run_dir)

    def stop(self, actor, identifier, save=True):
        request_id = str(uuid4())
        for _ in range(40):
            task = actor.call("get_task", task_id=identifier)
            try:
                requested = actor.call("stop", task_id=identifier, expected_version=task.version,
                                       request_id=request_id, mode="boundary", save_checkpoint=save)
                files = AttemptFiles(self.workspace, identifier, task.attempt_nonce)
                self.wait(lambda: any(item.request_id == request_id for item in files.read_controls()))
                return requested
            except VersionConflict:
                time.sleep(.01)  # A heartbeat may have advanced the CAS version.
        self.fail("Stop request remained version-conflicted")

    def test_complete_uses_frozen_csv_managed_paths_one_run_metrics_and_committed_artifacts(self):
        actor = self.start()
        identifier, submission = self.submit(actor)
        task = self.terminal(actor, identifier)
        self.assertEqual(task.state.value, "COMPLETED", self.diagnostics(actor, identifier))
        files, result, directory = self.evidence(actor, task)
        report = json.loads((directory / "training_results.json").read_text(encoding="utf-8"))
        metadata = json.loads((directory / "execution_input.json").read_text(encoding="utf-8"))
        self.assertEqual(report["results"]["epochs_trained"], 2)
        self.assertEqual(report["config"]["csv"]["data_root"], str(self.data))
        self.assertEqual(Path(report["config"]["csv"]["csv_path"]).read_bytes(), self.csv.read_bytes())
        self.assertNotEqual(report["config"]["csv"]["csv_path"], str(self.csv))
        self.assertFalse((self.root / "external-runs").exists())
        self.assertEqual(metadata["submitted_resolved_config"], submission.resolved_config)
        self.assertEqual(metadata["input_config"], submission.input_config)
        self.assertTrue(any(item["path"] == "checkpoint.save_dir" for item in metadata["managed_diff"]))
        self.assertEqual(report["config"]["training"]["optimizer"]["lr"], .003)
        with actor.database.read() as connection:
            self.assertGreater(connection.execute("SELECT count(*) FROM metrics WHERE run_id=?", (task.run_id,)).fetchone()[0], 0)
            self.assertGreater(connection.execute("SELECT count(*) FROM artifacts WHERE run_id=? AND status='COMMITTED'", (task.run_id,)).fetchone()[0], 0)

    def test_stop_after_api_restart_keeps_same_worker_binding_checkpoint_and_cleanup(self):
        self.mode = "stop"
        self.authored["training"]["num_workers"] = 1
        actor = self.start()
        identifier, _ = self.submit(actor)
        files = self.wait(lambda: self.boundary_files(identifier))
        original = actor.repository.task_record(identifier)
        actor.close()
        actor = self.start()
        current = self.wait(lambda: actor.call("get_task", task_id=identifier))
        self.assertEqual((actor.repository.task_record(identifier)["worker_pid"], current.attempt_nonce),
                         (original["worker_pid"], original["attempt_nonce"]))
        self.stop(actor, identifier)
        files.path("fixture.release").write_text("continue")
        task = self.terminal(actor, identifier)
        self.assertEqual(task.state.value, "CANCELLED", self.diagnostics(actor, identifier))
        self.assertEqual(len(self.children), 1)
        files, result, directory = self.evidence(actor, task)
        self.assertIsNotNone(result.stop_ack_at)
        report = json.loads((directory / "training_results.json").read_text(encoding="utf-8"))
        self.assertEqual(report["results"]["stop"]["checkpoint_status"], "saved")
        self.assertEqual(report["results"]["epochs_trained"], 1)
        ack = files.read_model(f"ack/{result.stop_request_id}.applied.json", ControlAck)
        with actor.database.read() as connection:
            self.assertEqual(connection.execute("SELECT status FROM artifacts WHERE id=?", (ack.checkpoint_artifact_id,)).fetchone()[0], "COMMITTED")

    def test_checkpoint_disabled_and_initialization_stops_have_explicit_no_checkpoint_ack(self):
        for mode, enabled, status in (("stop", False, "checkpoint_disabled"), ("model_stop", True, "not_started")):
            with self.subTest(mode=mode):
                self.mode = mode
                self.authored["checkpoint"]["enabled"] = enabled
                actor = self.start()
                identifier, _ = self.submit(actor)
                files = self.wait(lambda: self.boundary_files(identifier))
                self.stop(actor, identifier)
                files.path("fixture.release").write_text("continue")
                task = self.terminal(actor, identifier)
                self.assertEqual(task.state.value, "CANCELLED", self.diagnostics(actor, identifier))
                files, result, directory = self.evidence(actor, task)
                ack = files.read_model(f"ack/{result.stop_request_id}.applied.json", ControlAck)
                self.assertIsNone(ack.checkpoint_artifact_id)
                self.assertIn(status, ack.reason)
                self.assertEqual(json.loads((directory / "run.json").read_text(encoding="utf-8"))["status"], "cancelled")
                from workbench.reconcile import inspect_attempt
                receipt_path = directory / "stop_receipt.json"
                receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
                receipt["request_id"] = str(uuid4())
                receipt_path.write_text(json.dumps(receipt), encoding="utf-8")
                rejected = inspect_attempt(actor.repository.task_record(identifier), self.workspace)
                self.assertEqual(rejected.terminal_state.value, "FAILED")
                self.assertEqual(rejected.error.code, "INVALID_FINAL_EVIDENCE")
                actor.close()

    def test_late_stop_does_not_change_completed_result_or_create_applied_ack(self):
        self.mode = "late_stop"
        actor = self.start()
        identifier, _ = self.submit(actor)
        files = self.wait(lambda: self.boundary_files(identifier))
        self.stop(actor, identifier)
        files.path("fixture.release").write_text("continue")
        task = self.terminal(actor, identifier)
        self.assertEqual(task.state.value, "COMPLETED", self.diagnostics(actor, identifier))
        files, result, _ = self.evidence(actor, task)
        self.assertIsNone(result.stop_ack_at)
        self.assertTrue(files.path(f"ack/{result.stop_request_id}.too_late.json").exists())

    def test_failures_keep_binding_and_never_report_completed(self):
        for mode in ("model_fail", "training_fail", "inference_fail", "report_fail", "cleanup_fail"):
            with self.subTest(mode=mode):
                self.mode = mode
                self.authored["inference"]["run_after_train"] = mode == "inference_fail"
                actor = self.start()
                identifier, _ = self.submit(actor)
                task = self.terminal(actor, identifier)
                self.assertEqual(task.state.value, "FAILED", self.diagnostics(actor, identifier))
                files = AttemptFiles(self.workspace, task.id, task.attempt_nonce)
                result = files.read_model("result.json", ResultFile)
                self.assertIsNotNone(result.pipeline_run_id)
                self.assertEqual(result.outcome.value, "failed")
                self.assertEqual(json.loads(io_path(Path(result.run_dir) / "run.json").read_text(encoding="utf-8"))["status"], "failed")
                self.assertIsNone(task.reserved_resource)
                actor.close()

    def test_api_import_does_not_import_models_or_torch(self):
        process = subprocess.run([sys.executable, "-B", "-c",
            "import workbench.app,workbench.worker; import sys; assert 'torch' not in sys.modules; assert 'src.training.runner' not in sys.modules"],
            capture_output=True, text=True, timeout=20, creationflags=subprocess.CREATE_NO_WINDOW)
        self.assertEqual(process.returncode, 0, process.stderr)

    def test_result_publication_failure_cannot_leave_local_run_completed(self):
        self.mode = "result_fail"
        actor = self.start()
        identifier, _ = self.submit(actor)
        task = self.terminal(actor, identifier)
        self.assertIn(task.state.value, {"FAILED", "INTERRUPTED"})
        run = actor.repository.get_run(task.run_id)
        self.assertIsNotNone(run.run_dir)
        self.assertEqual(json.loads(io_path(Path(run.run_dir) / "run.json").read_text(encoding="utf-8"))["status"], "failed")
        self.assertIsNone(task.reserved_resource)

    def test_real_http_production_worker_unmodified_classic_unet_cpu(self):
        # Full production path, including the actual registry/model. Thread
        # limits only bound test runtime; no model or adapter monkey-patching.
        self.authored["training"].update(epochs=1, num_workers=1)
        self.authored["checkpoint"]["enabled"] = False
        token = "training_test_" + "a" * 40
        app = create_app(AppSettings(self.workspace, session_token=token, enable_task_management=True))
        self.actors.append(app.state.supervisor)
        with patch.dict(os.environ, {"OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"}), \
             TestClient(app, base_url="http://127.0.0.1:8765", client=("127.0.0.1", 51000)) as client:
            headers = {"X-Workbench-Session": token, "Idempotency-Key": "production-training"}
            self.assertTrue(client.get("/api/v1/health").json()["capabilities"]["training_execution"])
            schema = client.get("/api/v1/configurations/schema?model_name=unet&mode=train", headers=headers).json()
            response = client.post("/api/v1/training-inputs", headers=headers, json={"configuration": {
                "model_name": "unet", "mode": "train", "schema_hash": schema["schema_hash"], "authored": self.authored}})
            self.assertEqual(response.status_code, 200, response.text)
            self.assertTrue(response.json()["report"]["passed"], response.text)
            prepared = response.json()["preparation_id"]
            created = client.post(f"/api/v1/training-inputs/{prepared}/tasks", headers=headers, json={})
            self.assertEqual(created.status_code, 201, created.text)
            task = created.json()["task"]
            response = client.post(f"/api/v1/tasks/{task['id']}/submit", headers=headers, json={"expected_version": task["version"]})
            self.assertEqual(response.status_code, 202, response.text)
            final = self.terminal(app.state.supervisor, task["id"])
            self.assertEqual(final.state.value, "COMPLETED", self.diagnostics(app.state.supervisor, task["id"]))
            files, result, directory = self.evidence(app.state.supervisor, final)
            report = json.loads((directory / "training_results.json").read_text(encoding="utf-8"))
            self.assertEqual(report["results"]["epochs_trained"], 1)
            self.assertEqual(report["config"]["model"]["architecture"], "unet")
            self.assertEqual(report["config"]["device"], "cpu")

    def prepared_context(self, trusted=()):
        schema = self.preparation.configuration.schema("unet", "train")
        request = {"model_name": "unet", "mode": "train", "schema_hash": schema["schema_hash"], "authored": self.authored}
        result = self.preparation.prepare(request, persist=True, trusted_weight_paths=trusted)
        self.assertTrue(result["report"]["passed"], result)
        submission = self.preparation.submission(result["preparation_id"])
        files = AttemptFiles(self.workspace, str(uuid4()), str(uuid4()))
        files.directory.mkdir(parents=True)
        return SimpleNamespace(files=files, submission=submission.model_dump(mode="json"), poll_controls=lambda: None,
            launch=SimpleNamespace(config_digest=submission.config_digest, resource=submission.resource,
                task_id=files.task_id, attempt_nonce=files.attempt_nonce, run_id=str(uuid4())), bind_run=lambda directory: None)

    def test_adapter_rejects_forged_frozen_input_and_resource_before_model_construction(self):
        from workbench.adapters.training import prepare_config
        context = self.prepared_context()
        original = deepcopy(context.submission)
        context.submission["input_config"]["authored"]["training"]["epochs"] = 90
        with self.assertRaisesRegex(ValueError, "differs from its preparation"):
            prepare_config(context)
        context.submission = original
        from workbench.contracts import ResourceRequest
        context.launch.resource = ResourceRequest(requires_gpu=True, gpu_uuid=str(uuid4()))
        with self.assertRaisesRegex(ValueError, "resource differs"):
            prepare_config(context)

    def test_trusted_weight_is_copied_and_hash_mismatch_is_rejected_before_deserialization(self):
        from workbench.adapters.training import prepare_config
        weight = self.root / "trusted.pth"
        weight.write_bytes(b"not-deserialized-during-preparation")
        self.authored["model"]["pretrained_model"] = str(weight)
        context = self.prepared_context([str(weight)])
        config, metadata, bound = prepare_config(context)
        copied = Path(config["model"]["pretrained_model"])
        self.assertNotEqual(copied, weight)
        self.assertEqual(copied.read_bytes(), weight.read_bytes())
        weight.write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError, "changed since preflight"):
            prepare_config(context)
        self.assertEqual(copied.read_bytes(), b"not-deserialized-during-preparation")

    def test_inference_checkpoint_needs_explicit_trust_even_when_training_initializer_is_empty(self):
        weight = self.root / "prediction.pth"
        weight.write_bytes(b"trusted-file-check-only")
        self.authored["inference"].update(run_after_train=True, checkpoint_path=str(weight))
        schema = self.preparation.configuration.schema("unet", "train")
        result = self.preparation.prepare({"model_name": "unet", "schema_hash": schema["schema_hash"], "authored": self.authored})
        self.assertFalse(result["report"]["passed"])
        self.assertTrue(any(error.get("field") == "inference.checkpoint_path" and error["code"] == "WEIGHT_TRUST_REQUIRED"
                            for error in result["report"]["errors"]))

    def test_worker_stop_contract_rejects_fabricated_missing_checkpoint_exemptions(self):
        from unittest.mock import Mock
        from workbench.worker import WorkerContext, WorkerFailure
        from workbench.contracts import ControlFile
        from workbench.worker_io import utc_now
        request = ControlFile(schema_version=1, task_id=str(uuid4()), run_id=str(uuid4()), attempt_nonce=str(uuid4()),
            request_id=str(uuid4()), action="stop", requested_at=utc_now(), mode="boundary", save_checkpoint=True)
        context = SimpleNamespace(stop_request=request, _apply_stop=Mock())
        receipt = {"request_id": request.request_id, "requested_at": request.requested_at,
            "save_checkpoint": True, "checkpoint_artifact_id": None, "checkpoint_status": "checkpoint_disabled"}
        with self.assertRaises(WorkerFailure):
            WorkerContext.apply_pipeline_stop(context, receipt, checkpoint_enabled=True, epochs_trained=1)
        receipt["checkpoint_status"] = "not_started"
        with self.assertRaises(WorkerFailure):
            WorkerContext.apply_pipeline_stop(context, receipt, checkpoint_enabled=True, epochs_trained=1)
        receipt["request_id"] = str(uuid4())
        with self.assertRaises(WorkerFailure):
            WorkerContext.apply_pipeline_stop(context, receipt, checkpoint_enabled=True, epochs_trained=0)
        context._apply_stop.assert_not_called()


if __name__ == "__main__":
    unittest.main()
