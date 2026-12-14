"""P1-08 local fixtures, CPU probes and in-process HTTP; never training."""
import base64
from copy import deepcopy
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch
from uuid import uuid4

from fastapi.testclient import TestClient

from src.utils.config import resolve_config
from workbench.api.selections import router_factory
from workbench.app import AppSettings, create_app
from workbench.catalog import model_catalog
from workbench.configuration.service import ConfigurationService
from workbench.dataset_selection import inspect_datasets
from workbench.environment_probe import output_probe, probe_environment
from workbench.input_files import local_path
from workbench.preflight import BackgroundPreflight, PreflightPending, PreflightService
from workbench.preflight_helper import PreflightRunner, ProbeUnavailable, inspect_request, revision
from workbench.supervisor import Supervisor
from workbench.tasks import TaskService


def environment(config, workspace, trusted):
    return {"errors": [], "warnings": [], "unverified": [{"code": "MODEL_NOT_CONSTRUCTED"}], "wait_reasons": [],
        "python": {"executable": sys.executable, "version": "test"}, "packages": {},
        "device": {"requested": config["device"], "visible": True}, "resource": {"requires_gpu": False, "gpu_uuid": None},
        "ram_available_bytes": 1024, "outputs": [], "weights": []}


class DirectRunner:
    def __init__(self):
        self.loaded_revision = revision()
        self.environment = environment
        self.calls = 0

    def run(self, request):
        self.calls += 1
        with patch("workbench.environment_probe.probe_environment", side_effect=self.environment):
            return inspect_request(request)


class PreflightTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(prefix="cellinsight preflight ")
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name).resolve()
        self.data = self.root / "数据集 with spaces"
        self.data.mkdir()
        for directory in ("a", "b"):
            (self.data / directory).mkdir()
            for name in ("same.png", "mask.png", "flow.npy"):
                (self.data / directory / name).write_bytes(b"fixture-not-decoded")
        self.csv = self.data / "清单.csv"
        self.csv.write_text("image_path,mask_path,flow_path,split,cell_type,sample_weight\na/same.png,a/mask.png,a/flow.npy,train,A,1\na/same.png,a/mask.png,a/flow.npy,train,A,1\nb/same.png,b/mask.png,b/flow.npy,val,B,1\n", encoding="utf-8")
        self.workspace = self.root / "workspace"
        self.runner = DirectRunner()
        self.service = PreflightService(self.workspace, runner=self.runner)

    def request(self, *, model="unet", **overrides):
        schema = self.service.configuration.schema(model, "train")
        return {"model_name": model, "mode": "train", "schema_hash": schema["schema_hash"],
            "authored": {"device": "cpu", "csv": {"csv_path": str(self.csv), "data_root": str(self.data)},
                         "experiment": {"output_dir": str(self.root / "outputs")}}, "overrides": overrides}

    def config(self, **overrides):
        request = self.request(**overrides)
        return dict(resolve_config("unet", request["authored"], overrides=overrides, mode="train"))

    def prepare(self, **overrides):
        result = self.service.prepare(self.request(**overrides), persist=True)
        self.assertTrue(result["report"]["passed"], result)
        return result

    def test_catalog_is_lazy_and_matches_registry_without_runtime_claims(self):
        result = model_catalog()
        self.assertEqual([v["name"] for v in result["items"]], ["cellpose", "unet"])
        self.assertTrue(all(v["pipeline_type"] == v["name"] and not v["runtime_verified"] for v in result["items"]))
        code = "from workbench.catalog import model_catalog; model_catalog(); import sys; assert 'torch' not in sys.modules; assert 'src.models.unet.model' not in sys.modules; assert 'src.pipeline.base_pipeline' not in sys.modules"
        child = subprocess.run([sys.executable, "-B", "-c", code], capture_output=True, timeout=10,
                               creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0)
        self.assertEqual(child.returncode, 0, child.stderr)

    def test_unique_images_row_identity_and_sampling_counts_are_distinct(self):
        result = inspect_datasets(self.config(**{"csv.repeat": 3, "training.epoch_samples": 5}))
        manifest = result["manifests"][0]
        self.assertEqual(manifest["csv_rows"], 3)
        self.assertEqual(result["unique_images"], 2)
        self.assertEqual(result["unique_train_images"], 1)
        self.assertEqual(result["estimated_samples_per_epoch"], 15)
        self.assertIsNone(result["actual_samples_observed"])
        ids = [v["sample_id"] for v in manifest["sample_preview"]]
        self.assertEqual(len(set(ids)), 3)

    def test_dataset_wrapper_matches_existing_loader_filtered_count_without_iteration(self):
        from src.dataloader.csv_dataset import create_dataset
        config = self.config(**{"csv.filter_config": {"cell_type": ["A"]}, "csv.repeat": 4})
        dataset = create_dataset(self.csv, split="train", data_root=self.data,
            filter_config=config["csv"]["filter_config"], repeat=4, transform_config={}, enable_cache=False)
        report = inspect_datasets(config)
        self.assertEqual(report["manifests"][0]["split_rows"]["train"] * 4, len(dataset))
        self.assertTrue(any(v["code"] == "EMPTY_VAL" for v in report["warnings"]))

    def test_empty_filtered_train_is_error_and_unknown_filter_is_not_silently_ignored(self):
        for filters, code in (({"cell_type": "absent"}, "EMPTY_TRAIN"), ({"missing": 1}, "CSV_COLUMNS_INVALID")):
            report = inspect_datasets(self.config(**{"csv.filter_config": filters}))
            self.assertTrue(any(v["code"] == code for v in report["errors"]))

    def test_empty_train_missing_target_duplicate_header_and_null_path_fail(self):
        for text in ("image_path,mask_path,split\na/same.png,a/mask.png,val\n",
                     "image_path,split\na/same.png,train\n",
                     "image_path,image_path,mask_path,split\na/same.png,b/same.png,a/mask.png,train\n",
                     "image_path,mask_path,split\n,a/mask.png,train\n"):
            self.csv.write_text(text, encoding="utf-8")
            result = self.service.prepare(self.request())
            self.assertFalse(result["report"]["passed"])

    def test_custom_mapping_and_flow_declaration_check_the_selected_target(self):
        self.csv.write_text("image,target,split\na/same.png,a/flow.npy,train\n", encoding="utf-8")
        request = self.request(model="cellpose", **{"csv.image_key": "image", "csv.target_key": "target"})
        result = self.service.prepare(request)
        self.assertTrue(result["report"]["passed"], result)
        self.assertEqual(result["datasets"]["context"]["label_type"], "flow_labels")
        (self.data / "a/flow.npy").unlink()
        self.assertFalse(self.service.prepare(request)["report"]["passed"])

    def test_cellpose_mask_only_declaration_is_rejected_without_running_loss(self):
        result = self.service.prepare(self.request(model="cellpose", **{"csv.label_type": "mask", "csv.target_key": "mask_path"}))
        self.assertFalse(result["report"]["passed"])
        self.assertTrue(any(v["code"] == "CELLPOSE_FLOW_REQUIRED" for v in result["report"]["errors"]))

    def test_unused_mask_metadata_does_not_change_training_path_requirements(self):
        self.csv.write_text("image_path,mask_path,flow_path,split\na/same.png,not-present.png,a/flow.npy,train\n", encoding="utf-8")
        result = self.service.prepare(self.request(model="cellpose"))
        self.assertTrue(result["report"]["passed"], result)

    def test_secondary_manifest_mixed_sampling_and_primary_only_validation(self):
        second = self.data / "辅.csv"
        second.write_text("image_path,mask_path,split\nb/same.png,b/mask.png,train\n", encoding="utf-8")
        result = inspect_datasets(self.config(**{"csv.secondary_csv": str(second), "csv.repeat": 2, "csv.mix_ratio": .5}))
        self.assertFalse(result["errors"])
        self.assertEqual(result["estimated_samples_per_epoch"], 6)
        self.assertEqual(result["unique_train_images"], 2)
        self.assertEqual(len(result["manifests"]), 2)
        second.write_text("image_path,mask_path,split\nb/same.png,b/mask.png,val\n", encoding="utf-8")
        self.assertTrue(inspect_datasets(self.config(**{"csv.secondary_csv": str(second)}))["errors"])

    def test_absolute_paths_ignore_root_and_relative_paths_use_data_root_not_csv_directory(self):
        absolute = str(self.data / "a/same.png")
        self.csv.write_text(f'image_path,mask_path,split\n{absolute},a/mask.png,train\n', encoding="utf-8")
        result = inspect_datasets(self.config())
        self.assertEqual(result["unique_images"], 1)
        self.assertFalse(result["errors"])
        elsewhere = self.root / "elsewhere"
        elsewhere.mkdir()
        self.assertTrue(inspect_datasets(self.config(**{"csv.data_root": str(elsewhere)}))["errors"])

    def test_manifest_version_changes_with_context_even_for_same_bytes(self):
        first = inspect_datasets(self.config())["manifests"][0]
        second = inspect_datasets(self.config(**{"csv.repeat": 2}))["manifests"][0]
        self.assertEqual(first["sha256"], second["sha256"])
        self.assertNotEqual(first["version_fingerprint"], second["version_fingerprint"])

    def test_snapshot_copies_exact_bytes_and_preserves_original_resolution_context(self):
        result = self.prepare()
        manifest = result["datasets"]["manifests"][0]
        snapshot = self.workspace / manifest["snapshot_path"]
        self.assertEqual(snapshot.read_bytes(), self.csv.read_bytes())
        self.assertEqual(manifest["path"], str(self.csv))
        self.assertEqual(manifest["context"]["data_root"], str(self.data))
        self.assertNotIn("bytes_base64", manifest)
        submission = self.service.submission(result["preparation_id"])
        self.assertEqual(submission.resolved_config["csv"]["csv_path"], str(self.csv))
        self.assertTrue(self.service.check_submission(submission.model_dump(mode="json"))["passed"])

    def test_source_manifest_or_sample_change_invalidates_frozen_task(self):
        prepared = self.prepare()
        payload = self.service.submission(prepared["preparation_id"]).model_dump(mode="json")
        (self.data / "a/same.png").write_bytes(b"changed content and size")
        report = self.service.check_submission(payload)
        self.assertFalse(report["passed"])
        self.assertEqual(report["errors"][-1]["code"], "FROZEN_INPUTS_CHANGED")
        self.csv.write_text(self.csv.read_text(encoding="utf-8") + "b/same.png,b/mask.png,b/flow.npy,train,B,1\n", encoding="utf-8")
        self.assertFalse(self.service.check_submission(payload)["passed"])

    def test_client_cannot_forge_frozen_config_resource_or_preflight_pass(self):
        prepared = self.prepare()
        payload = self.service.submission(prepared["preparation_id"]).model_dump(mode="json")
        for field, value in (("resolved_config", {}), ("config_digest", "0" * 64), ("resource", {"requires_gpu": True, "gpu_uuid": str(uuid4())})):
            changed = {**payload, field: value}
            self.assertEqual(self.service.check_submission(changed)["errors"][0]["code"], "FROZEN_SUBMISSION_MISMATCH")
        self.assertFalse(self.service.check_submission({"passed": True})["passed"])

    def test_corrupt_snapshot_and_unknown_preparation_cannot_submit(self):
        prepared = self.prepare()
        payload = self.service.submission(prepared["preparation_id"]).model_dump(mode="json")
        manifest = prepared["datasets"]["manifests"][0]
        (self.workspace / manifest["snapshot_path"]).write_bytes(b"bad")
        self.assertFalse(self.service.check_submission(payload)["passed"])
        with self.assertRaises(FileNotFoundError):
            self.service.get(str(uuid4()))

    def test_failed_snapshot_publish_preserves_existing_bundle(self):
        first = self.prepare()
        path = self.workspace / first["datasets"]["manifests"][0]["snapshot_path"]
        before = path.read_bytes()
        with patch("workbench.input_snapshots.os.rename", side_effect=OSError("publish failed")):
            with self.assertRaises(OSError):
                self.service.prepare(self.request(), persist=True)
        self.assertEqual(path.read_bytes(), before)
        self.assertEqual(self.service.get(first["preparation_id"])["preparation_id"], first["preparation_id"])

    def test_failed_inspection_writes_no_snapshot_and_does_not_call_pipeline(self):
        with patch("src.models.registry.ModelRegistry.create_model", side_effect=AssertionError("model")), patch("src.models.registry.ModelRegistry.create_pipeline", side_effect=AssertionError("pipeline")):
            result = self.service.prepare(self.request(**{"training.batch_size": 0}), persist=True)
        self.assertFalse(result["report"]["passed"])
        self.assertFalse(self.workspace.exists())

    def test_stale_schema_and_wrong_mode_are_rejected_before_inspection(self):
        request = self.request()
        request["schema_hash"] = "0" * 64
        with self.assertRaises(ValueError):
            self.service.prepare(request)
        with self.assertRaises(ValueError):
            self.service.prepare({**self.request(), "mode": "predict"})
        self.assertEqual(self.runner.calls, 0)

    def test_probe_timeout_is_incomplete_not_passed_or_persisted(self):
        with patch.object(self.runner, "run", side_effect=ProbeUnavailable("PREFLIGHT_TIMEOUT")):
            result = self.service.prepare(self.request(), persist=True)
        self.assertFalse(result["report"]["passed"])
        self.assertTrue(result["report"]["unverified"])
        self.assertFalse(self.workspace.exists())

    def test_fixed_helper_deadline_revision_and_capacity(self):
        runner = PreflightRunner()
        with patch("workbench.preflight_helper.subprocess.run", side_effect=subprocess.TimeoutExpired("fixed", 20)) as launch:
            with self.assertRaises(ProbeUnavailable) as caught:
                runner.run({})
            self.assertEqual(caught.exception.code, "PREFLIGHT_TIMEOUT")
            self.assertEqual(launch.call_args.args[0], [sys.executable, "-B", "-m", "workbench.preflight_helper"])
            self.assertFalse(launch.call_args.kwargs["shell"])
            if os.name == "nt":
                self.assertEqual(launch.call_args.kwargs["creationflags"], subprocess.CREATE_NO_WINDOW)
        with patch("workbench.preflight_helper.revision", return_value="changed"):
            with self.assertRaises(ProbeUnavailable) as caught:
                runner.run({})
            self.assertEqual(caught.exception.code, "PREFLIGHT_CODE_CHANGED")
        runner.slots.acquire()
        runner.slots.acquire()
        with self.assertRaises(ProbeUnavailable) as caught:
            runner.run({})
        self.assertEqual(caught.exception.code, "PREFLIGHT_BUSY")
        runner.slots.release()
        runner.slots.release()

    def test_real_hidden_cpu_helper_checks_environment_without_training(self):
        service = PreflightService(self.workspace)
        result = service.prepare(self.request())
        self.assertTrue(result["report"]["passed"], result)
        self.assertTrue(result["environment"]["device"]["visible"])
        self.assertFalse(result["environment"]["resource"]["requires_gpu"])
        self.assertTrue(result["report"]["unverified"])
        self.assertEqual(result["report"]["scope"], "static_and_environment_no_model_execution")
        self.assertFalse(self.workspace.exists())

    def test_outputs_reject_conflict_permission_and_disk_shortage(self):
        existing = self.root / "output"
        existing.mkdir()
        (existing / "old.txt").write_text("keep")
        with self.assertRaises(ValueError):
            output_probe(existing, exclusive=True)
        with patch("workbench.environment_probe.shutil.disk_usage", return_value=SimpleNamespace(free=0)):
            with self.assertRaises(ValueError):
                output_probe(self.root / "new")
        with patch("workbench.environment_probe.tempfile.TemporaryFile", side_effect=PermissionError()):
            with self.assertRaises(PermissionError):
                output_probe(self.root / "new")
        self.assertEqual((existing / "old.txt").read_text(), "keep")

    def test_local_path_rejects_network_device_and_drive_relative(self):
        for value in (r"\\server\share\input.csv", r"\\?\C:\input.csv", "C:input.csv", "NUL"):
            with self.subTest(value=value), self.assertRaises(ValueError):
                local_path(value, self.data)

    def test_local_weight_requires_explicit_trust_and_is_hashed_not_deserialized(self):
        weight = self.root / "trusted.pth"
        weight.write_bytes(b"not-a-pickle-never-loaded")
        config = self.config(**{"model.pretrained_model": str(weight)})
        with patch("torch.load", side_effect=AssertionError("No weight loading")):
            untrusted = probe_environment(config, self.workspace)
            trusted = probe_environment(config, self.workspace, [str(weight)])
        self.assertTrue(any(v["code"] == "WEIGHT_TRUST_REQUIRED" for v in untrusted["errors"]))
        self.assertFalse(trusted["errors"])
        self.assertFalse(trusted["weights"][0]["deserialized"])
        config["model"]["pretrained_model"] = "cpsam"
        self.assertTrue(any(v["code"] == "LOCAL_WEIGHT_PATH_REQUIRED" for v in probe_environment(config, self.workspace)["errors"]))

    def test_missing_dependency_and_device_query_failure_are_errors(self):
        config = self.config()
        with patch("workbench.environment_probe.importlib.util.find_spec", side_effect=ImportError()):
            report = probe_environment(config, self.workspace)
        self.assertTrue(any(v["code"] == "DEPENDENCY_QUERY_FAILED" for v in report["errors"]))
        config["device"] = "cuda:0"
        with patch("torch.cuda.is_available", side_effect=RuntimeError()):
            report = probe_environment(config, self.workspace)
        self.assertTrue(any(v["code"] == "DEVICE_QUERY_FAILED" for v in report["errors"]))
        with patch("torch.cuda.is_available", return_value=False):
            report = probe_environment(config, self.workspace)
        self.assertTrue(any(v["code"] == "DEVICE_UNAVAILABLE" for v in report["errors"]))

    @unittest.skipUnless(os.name == "nt", "Native resource lock requires Windows")
    def test_busy_gpu_is_wait_reason_not_invalid_device(self):
        from workbench.processes.locks import ResourceLock
        gpu = str(uuid4())
        lock = ResourceLock("gpu:" + gpu)
        self.assertTrue(lock.acquire())
        try:
            config = self.config()
            config["device"] = "cuda:0"
            with patch("torch.cuda.is_available", return_value=True), patch("torch.cuda.device_count", return_value=1), patch("torch.cuda.get_device_properties", return_value=SimpleNamespace(uuid="GPU-" + gpu, name="fixture GPU")), patch("torch.cuda.mem_get_info", return_value=(100, 200)):
                report = probe_environment(config, self.workspace)
            self.assertFalse(report["errors"], report)
            self.assertIn("GPU_BUSY", report["wait_reasons"])
            self.assertEqual(report["resource"]["gpu_uuid"], gpu)
        finally:
            lock.release()

    def test_background_probe_does_not_block_and_drops_finished_cancelled_jobs(self):
        release = threading.Event()
        def blocked(payload):
            release.wait(3)
            return {"passed": True, "fingerprint": "a" * 64}
        adapter = BackgroundPreflight(SimpleNamespace(check_submission=blocked))
        try:
            started = time.monotonic()
            for key in ("cancelled-a", "cancelled-b", "later"):
                with self.assertRaises(PreflightPending):
                    adapter.poll(key, {})
            self.assertLess(time.monotonic() - started, .5)
            self.assertEqual(len(adapter.pending), 2)
            release.set()
            for future in list(adapter.pending.values()):
                future.result(timeout=3)
            with self.assertRaises(PreflightPending):
                adapter.poll("later", {})
            self.assertIn("later", adapter.pending)
        finally:
            release.set()
            adapter.close()

    def test_background_helper_busy_remains_pending_and_retries(self):
        busy = {"passed": False, "errors": [{"code": "PREFLIGHT_BUSY"}]}
        valid = {"passed": True, "fingerprint": "a" * 64}
        calls = []
        def check(payload):
            calls.append(payload)
            return busy if len(calls) == 1 else valid
        adapter = BackgroundPreflight(SimpleNamespace(check_submission=check))
        try:
            with self.assertRaises(PreflightPending):
                adapter.poll("submit", {})
            adapter.pending["submit"].result(timeout=3)
            with self.assertRaises(PreflightPending):
                adapter.poll("submit", {})
            adapter.pending["submit"].result(timeout=3)
            self.assertTrue(adapter.poll("submit", {})["passed"])
        finally:
            adapter.close()

    @unittest.skipUnless(os.name == "nt", "Supervisor mutex requires Windows")
    @patch.object(BackgroundPreflight, "execution_enabled", False)
    def test_prepared_task_rechecks_queues_holds_executor_and_cancels_without_process(self):
        prepared = self.prepare()
        adapter = BackgroundPreflight(self.service)
        actor = Supervisor(self.workspace, preflight=adapter, poll_interval=.02,
                           launcher=lambda *args: self.fail("P1-08 must not spawn"))
        actor.start()
        try:
            submission = self.service.submission(prepared["preparation_id"])
            created = actor.call("create_train", submission=submission, idempotency_key="prepared")
            pending = actor.call("submit", task_id=created.task.id, expected_version=created.task.version)
            self.assertEqual(pending.state.value, "PREFLIGHT")
            task = self.wait_task(actor, created.task.id, "QUEUED")
            deadline = time.monotonic() + 5
            while time.monotonic() < deadline:
                report = actor.call("preflight_report", task_id=task.id)
                if report["wait_reason"] == "TRAINING_EXECUTOR_UNAVAILABLE":
                    break
                time.sleep(.02)
            self.assertEqual(report["wait_reason"], "TRAINING_EXECUTOR_UNAVAILABLE")
            self.assertGreaterEqual(self.runner.calls, 3)  # form, submit, dispatch
            task = actor.call("get_task", task_id=task.id)
            self.assertIsNone(task.attempt_nonce)
            cancelled = actor.call("cancel", task_id=task.id, expected_version=task.version, request_id=str(uuid4()))
            self.assertEqual(cancelled.state.value, "CANCELLED")
        finally:
            actor.close()

    @staticmethod
    def wait_task(actor, identifier, state):
        deadline = time.monotonic() + 6
        while time.monotonic() < deadline:
            task = actor.call("get_task", task_id=identifier)
            if task.state.value == state:
                return task
            time.sleep(.02)
        raise AssertionError(f"Task did not reach {state}; last={task}")

    @unittest.skipUnless(os.name == "nt", "Supervisor mutex requires Windows")
    def test_mutation_before_submit_fails_with_durable_report(self):
        prepared = self.prepare()
        actor = Supervisor(self.workspace, preflight=BackgroundPreflight(self.service), poll_interval=.02)
        actor.start()
        try:
            created = actor.call("create_train", submission=self.service.submission(prepared["preparation_id"]), idempotency_key="changed")
            self.csv.write_text(self.csv.read_text(encoding="utf-8") + "\n", encoding="utf-8")
            actor.call("submit", task_id=created.task.id, expected_version=created.task.version)
            failed = self.wait_task(actor, created.task.id, "FAILED")
            report = actor.call("preflight_report", task_id=failed.id)["report"]
            self.assertFalse(report["passed"])
            self.assertEqual(report["errors"][-1]["code"], "FROZEN_INPUTS_CHANGED")
            self.assertIsNone(failed.attempt_nonce)
        finally:
            actor.close()

    @unittest.skipUnless(os.name == "nt", "Supervisor mutex requires Windows")
    def test_restart_rechecks_queued_input_and_detects_change_before_any_spawn(self):
        prepared = self.prepare()
        first = Supervisor(self.workspace, preflight=BackgroundPreflight(self.service), poll_interval=.02)
        first.start()
        try:
            created = first.call("create_train", submission=self.service.submission(prepared["preparation_id"]), idempotency_key="restart")
            first.call("submit", task_id=created.task.id, expected_version=created.task.version)
            self.wait_task(first, created.task.id, "QUEUED")
        finally:
            first.close()
        self.csv.write_text(self.csv.read_text(encoding="utf-8") + "\n", encoding="utf-8")
        second = Supervisor(self.workspace, preflight=BackgroundPreflight(self.service), poll_interval=.02,
                            launcher=lambda *args: self.fail("Restart must not spawn stale input"))
        second.start()
        try:
            failed = self.wait_task(second, created.task.id, "FAILED")
            self.assertIsNone(failed.attempt_nonce)
            self.assertEqual(second.call("preflight_report", task_id=failed.id)["report"]["errors"][-1]["code"], "FROZEN_INPUTS_CHANGED")
        finally:
            second.close()

    @unittest.skipUnless(os.name == "nt", "Supervisor mutex requires Windows")
    def test_http_prepared_task_creation_is_idempotent_and_cannot_override_execution_input(self):
        prepared = self.prepare()
        actor = Supervisor(self.workspace, preflight=BackgroundPreflight(self.service), poll_interval=.02)
        actor.start()
        token = "preflight_session_" + "a" * 40
        app = create_app(AppSettings(self.workspace, session_token=token))
        app.include_router(router_factory(self.service, TaskService(actor)))
        try:
            with TestClient(app, base_url="http://127.0.0.1:8765", client=("127.0.0.1", 51000)) as client:
                path = "/api/v1/training-inputs/" + prepared["preparation_id"] + "/tasks"
                headers = {"X-Workbench-Session": token, "Idempotency-Key": "same-request"}
                first = client.post(path, headers=headers, json={})
                self.assertEqual(first.status_code, 201, first.text)
                second = client.post(path, headers=headers, json={})
                self.assertEqual(second.status_code, 200, second.text)
                self.assertTrue(second.json()["replayed"])
                self.assertEqual(first.json()["task"]["id"], second.json()["task"]["id"])
                self.assertEqual(client.post(path, headers=headers, json={"priority": 3}).status_code, 409)
                self.assertEqual(client.post(path, headers=headers, json={"resolved_config": {}}).status_code, 422)
        finally:
            actor.close()

    @unittest.skipUnless(os.name == "nt", "Supervisor mutex requires Windows")
    def test_pending_preflight_can_be_cancelled_without_waiting_for_probe(self):
        prepared = self.prepare()
        release = threading.Event()
        original = self.service.check_submission
        def blocked(payload):
            release.wait(3)
            return original(payload)
        self.service.check_submission = blocked
        adapter = BackgroundPreflight(self.service)
        actor = Supervisor(self.workspace, preflight=adapter, poll_interval=.02)
        actor.start()
        try:
            created = actor.call("create_train", submission=self.service.submission(prepared["preparation_id"]), idempotency_key="slow-probe")
            task = actor.call("submit", task_id=created.task.id, expected_version=created.task.version)
            start = time.monotonic()
            cancelled = actor.call("cancel", task_id=task.id, expected_version=task.version, request_id=str(uuid4()))
            self.assertLess(time.monotonic() - start, .5)
            release.set()
            for future in list(adapter.pending.values()):
                future.result(timeout=4)
            self.assertEqual(actor.call("get_task", task_id=task.id).state.value, "CANCELLED")
            self.assertIsNone(cancelled.attempt_nonce)
        finally:
            release.set()
            actor.close()

    def test_http_preflight_snapshot_routes_enforce_session_and_request_boundary(self):
        token = "preflight_session_" + "a" * 40
        app = create_app(AppSettings(self.workspace, session_token=token))
        app.include_router(router_factory(self.service, SimpleNamespace()))
        with TestClient(app, base_url="http://127.0.0.1:8765", client=("127.0.0.1", 51000)) as client:
            headers = {"X-Workbench-Session": token}
            self.assertEqual(client.get("/api/v1/catalog/models").status_code, 401)
            self.assertEqual(client.get("/api/v1/catalog/models", headers=headers).status_code, 200)
            body = {"configuration": self.request()}
            response = client.post("/api/v1/training-inputs", headers=headers, json=body)
            self.assertEqual(response.status_code, 200, response.text)
            self.assertTrue(response.json()["report"]["passed"])
            identifier = response.json()["preparation_id"]
            self.assertEqual(client.get("/api/v1/training-inputs/" + identifier, headers=headers).status_code, 200)
            bad = client.post("/api/v1/configurations/preflight", headers=headers, json={**body, "passed": True})
            self.assertEqual(bad.status_code, 422)
            bad = client.post("/api/v1/configurations/preflight", headers={**headers, "Origin": "https://outside.example"}, json=body)
            self.assertEqual(bad.status_code, 403)

    @unittest.skipUnless(os.name == "nt", "Real application actor requires Windows")
    @patch.object(BackgroundPreflight, "execution_enabled", False)
    def test_real_app_cpu_g2_prepare_create_submit_queue_without_executor(self):
        token = "real_preflight_session_" + "a" * 40
        app = create_app(AppSettings(self.workspace, session_token=token, enable_task_management=True))
        self.assertFalse(self.workspace.exists())
        with TestClient(app, base_url="http://127.0.0.1:8765", client=("127.0.0.1", 51000)) as client:
            headers = {"X-Workbench-Session": token, "Idempotency-Key": "real-g2"}
            health = client.get("/api/v1/health").json()
            self.assertTrue(health["capabilities"]["training_preflight"])
            self.assertFalse(health["capabilities"]["training_execution"])
            schema = client.get("/api/v1/configurations/schema?model_name=unet&mode=train", headers=headers).json()
            configuration = {**self.request(), "schema_hash": schema["schema_hash"]}
            response = client.post("/api/v1/training-inputs", headers=headers, json={"configuration": configuration})
            self.assertEqual(response.status_code, 200, response.text)
            self.assertTrue(response.json()["report"]["passed"], response.text)
            identifier = response.json()["preparation_id"]
            response = client.post("/api/v1/training-inputs/" + identifier + "/tasks", headers=headers, json={})
            self.assertEqual(response.status_code, 201, response.text)
            created = response.json()["task"]
            response = client.post("/api/v1/tasks/" + created["id"] + "/submit", headers=headers,
                                   json={"expected_version": created["version"]})
            self.assertEqual(response.status_code, 202, response.text)
            self.assertEqual(response.json()["state"], "PREFLIGHT")
            deadline = time.monotonic() + 25
            while time.monotonic() < deadline:
                report = client.get("/api/v1/tasks/" + created["id"] + "/preflight", headers=headers).json()
                if report["wait_reason"] == "TRAINING_EXECUTOR_UNAVAILABLE":
                    break
                time.sleep(.1)
            self.assertEqual(report["state"], "QUEUED", report)
            self.assertTrue(report["report"]["passed"])
            self.assertEqual(report["wait_reason"], "TRAINING_EXECUTOR_UNAVAILABLE", report)
            task = client.get("/api/v1/tasks/" + created["id"], headers=headers).json()
            self.assertIsNone(task["attempt_nonce"])
            response = client.post("/api/v1/tasks/" + created["id"] + "/cancel", headers=headers,
                json={"expected_version": task["version"], "request_id": str(uuid4())})
            self.assertEqual(response.status_code, 202, response.text)
            self.assertEqual(response.json()["state"], "CANCELLED")
        self.assertFalse(app.state.supervisor.running)


if __name__ == "__main__":
    unittest.main()
