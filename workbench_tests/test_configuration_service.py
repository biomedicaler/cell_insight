"""P1-07 orchestration/API contracts with one real bounded CPU resolver helper.

All HTTP calls use in-process ASGI. No Pipeline, training or listening server is
started. Most cases inject the same resolution function with a CPU-only stub
for automatic device selection; the real helper case explicitly selects CPU.
"""
from __future__ import annotations

import copy
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile
import types
import unittest
from unittest.mock import patch
from uuid import uuid4

from fastapi.testclient import TestClient
import yaml

from src.utils.config import resolve_config
from workbench.api.configurations import router_factory
from workbench.app import AppSettings, create_app
from workbench.configuration.helper import HelperUnavailable
from workbench.configuration.resolution import resolve_document
from workbench.configuration.revision import RevisionChanged
from workbench.configuration.service import ConfigurationError, ConfigurationService
from workbench.tasks import SupervisorUnavailable


ORIGIN = "http://127.0.0.1:8765"
TOKEN = "configuration_session_" + "a" * 40
HEADERS = {"X-Workbench-Session": TOKEN}


class FixedRevision:
    def __init__(self):
        self.value, self.failure, self.calls = "a" * 64, None, 0

    def check(self):
        self.calls += 1
        if self.failure:
            raise self.failure
        return self.value


class DirectRunner:
    def __init__(self):
        self.calls, self.failure, self.transform = [], None, None

    def resolve(self, payload, *, expected_revision):
        self.calls.append((copy.deepcopy(payload), expected_revision))
        if self.failure:
            raise self.failure
        cpu = types.SimpleNamespace(cuda=types.SimpleNamespace(is_available=lambda: False))
        with patch.dict(sys.modules, {"torch": cpu}):
            result = resolve_document(payload)
        return self.transform(result) if self.transform else result


class InertActor:
    def __init__(self, workspace):
        self.workspace, self.running, self.readiness = workspace, False, "initializing"

    def start(self):
        self.running, self.readiness = True, "ready"

    def close(self):
        self.running, self.readiness = False, "initializing"

    def call(self, action, **kwargs):
        raise AssertionError("Configuration routes must not enter the Task actor")


class ConfigurationServiceTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(prefix="cellinsight configuration ")
        self.addCleanup(self.temporary.cleanup)
        self.workspace = Path(self.temporary.name).resolve() / "工作区 with spaces"
        self.runner, self.revision = DirectRunner(), FixedRevision()
        self.ready = True
        self.service = ConfigurationService(self.workspace, runner=self.runner,
            revision_guard=self.revision, gate=self.gate)

    def gate(self):
        if not self.ready:
            raise SupervisorUnavailable()

    def request(self, *, model="unet", mode="api", authored=None, **changes):
        request = {"model_name": model, "mode": mode, "schema_hash": self.service.schema(model, mode)["schema_hash"],
                   "authored": {"device": "cpu"} if authored is None else authored, "overrides": {}}
        request.update(changes)
        return request

    def client(self, service=None):
        # Reuse the production boundary and safe validation/error handlers,
        # while injecting just the configuration router into a read-only app.
        app = create_app(AppSettings(self.workspace, session_token=TOKEN))
        app.include_router(router_factory(service or self.service))
        return TestClient(app, base_url=ORIGIN, client=("127.0.0.1", 52301), raise_server_exceptions=False)

    def test_constructor_schema_and_empty_preset_reads_are_read_only(self):
        self.assertFalse(self.workspace.exists())
        schema = self.service.schema("cellpose", "train")
        self.assertEqual(schema["pipeline_revision"], self.revision.value)
        self.assertEqual(schema["schema_scope"], "canonical_authored")
        self.assertEqual(self.service.list_presets()["items"], [])
        self.assertEqual(self.runner.calls, [])
        self.assertFalse(self.workspace.exists())

    def test_real_hidden_helper_resolves_explicit_cpu_exactly_like_cli(self):
        service = ConfigurationService(self.workspace)
        authored = {"device": "cpu", "csv": {"csv_path": "data/未扫描.csv"},
                    "training": {"epochs": 7, "num_workers": 0}}
        overrides = {"training.optimizer.lr": .002, "training.batch_size": 3}
        schema = service.schema("unet", "train")
        result = service.resolve({"model_name": "unet", "mode": "train", "schema_hash": schema["schema_hash"],
                                  "authored": authored, "overrides": overrides})
        self.assertTrue(result["valid"], result)
        self.assertEqual(result["resolved_config"], dict(resolve_config("unet", authored, overrides=overrides, mode="train")))
        serialized = json.dumps(result["resolved_config"], sort_keys=True, ensure_ascii=False,
                                separators=(",", ":"), allow_nan=False).encode("utf-8")
        self.assertEqual(result["config_digest"], hashlib.sha256(serialized).hexdigest())
        self.assertEqual(result["validation_scope"], "configuration_only")
        self.assertFalse(self.workspace.exists())

    def test_yaml_alias_scientific_overrides_and_provenance_keep_three_layers(self):
        text = "device: cpu\ntraining:\n  learning_rate: 1e-4\n  epochs: 12\nwandb:\n  tags: []\n"
        request = self.request(authored={}, yaml_text=text, overrides={"training.batch_size": 3})
        request.pop("authored")
        result = self.service.resolve(request)
        self.assertTrue(result["valid"], result)
        self.assertEqual(result["canonical_authored"]["training"]["optimizer"]["lr"], .0001)
        self.assertEqual(result["resolved_config"]["training"]["batch_size"], 3)
        self.assertEqual(result["resolved_config"]["checkpoint"]["save_frequency"], 10)
        self.assertEqual(result["provenance"]["/training/optimizer/lr"]["source"], "authored")
        self.assertEqual(result["provenance"]["/training/batch_size"]["source"], "override")
        self.assertEqual(result["provenance"]["/checkpoint/save_frequency"]["source"], "defaults")
        self.assertTrue(result["provenance"]["/lr_scheduler/config/max_epochs"]["derived"])
        self.assertTrue(result["warnings"])
        self.assertEqual(result["source"]["kind"], "yaml")
        self.assertEqual(result["input_provenance"]["input_sha256"], hashlib.sha256(text.encode()).hexdigest())

    def test_duplicate_yaml_field_errors_and_form_errors_remain_distinct(self):
        request = self.request()
        request.pop("authored")
        request["yaml_text"] = "device: cpu\nseed: 1\nseed: 2\n"
        bad_yaml = self.service.resolve(request)
        self.assertFalse(bad_yaml["valid"])
        self.assertEqual(bad_yaml["errors"][0]["code"], "YAML_INVALID")
        field = self.service.resolve(self.request(overrides={"training.batch_size": 0}))
        self.assertFalse(field["valid"])
        self.assertEqual(field["errors"][0]["path"], "/training/batch_size")
        form = self.service.resolve(self.request(overrides={"training.use_amp": True, "training.use_bfloat16": True}))
        self.assertFalse(form["valid"])
        self.assertEqual(form["errors"][0]["path"], "")
        self.assertFalse(form["diagnostics_complete"])

    def test_validate_is_a_small_explicit_parse_response(self):
        result = self.service.validate(self.request(overrides={"training.batch_size": 0}))
        self.assertFalse(result["valid"])
        self.assertIn("errors", result)
        self.assertNotIn("resolved_config", result)
        self.assertNotIn("canonical_authored", result)
        self.assertEqual(len(self.runner.calls), 1)

    def test_template_does_not_pin_automatic_derived_or_old_resume_values(self):
        request = self.request(authored={"device": None, "seed": None, "training": {
            "num_workers": 0, "use_amp": False, "lora": {"target_modules": None}}, "wandb": {"tags": []},
            "checkpoint": {"load_checkpoint": {"enabled": True, "path": "runs/old/last.pth"}}},
            overrides={"training.optimizer.lr": .02})
        exported = self.service.export(request)
        template = yaml.safe_load(exported["yaml_text"])
        self.assertIsNone(template["device"])
        self.assertIsNone(template["seed"])
        self.assertFalse(template["training"]["use_amp"])
        self.assertEqual(template["wandb"]["tags"], [])
        self.assertIsNone(template["training"]["lora"]["target_modules"])
        self.assertNotIn("experiment", template)
        self.assertNotIn("lr_scheduler", template)
        self.assertNotIn("checkpoint", template)
        self.assertNotIn("differential_lr", template["training"]["optimizer"])
        self.assertIn("/checkpoint/load_checkpoint", exported["omitted_paths"])
        snapshot = self.service.export(request, kind="snapshot")
        self.assertEqual(snapshot["configuration"]["device"], "cpu")
        self.assertIn("differential_lr", snapshot["configuration"]["training"]["optimizer"])
        self.assertTrue(snapshot["configuration"]["checkpoint"]["load_checkpoint"]["enabled"])
        included = self.service.export(request, include_resume=True)
        self.assertEqual(included["configuration"]["checkpoint"]["load_checkpoint"]["path"], "runs/old/last.pth")

    def test_variables_survive_template_and_preset_round_trip_without_metadata_pollution(self):
        request = self.request(authored={"device": "${P107_TEST_DEVICE}", "training": {"batch_size": 2},
                                        "wandb": {"tags": []}}, overrides={"training.num_workers": 0})
        with patch.dict(os.environ, {"P107_TEST_DEVICE": "cpu"}):
            first = self.service.save_preset(request, name="模板一")
            saved = self.service.get_preset(first["metadata"]["id"])
            self.assertEqual(saved["authored"]["device"], "${P107_TEST_DEVICE}")
            self.assertEqual(saved["authored"]["wandb"]["tags"], [])
            self.assertNotIn("schema_hash", saved["authored"])
            self.assertNotIn("name", saved["authored"])
            from_preset = self.request(authored={}, preset_id=first["metadata"]["id"], overrides={"training.batch_size": 5})
            from_preset.pop("authored")
            resolved = self.service.resolve(from_preset)
            second = self.service.save_preset(from_preset, name="模板二")
            round_trip = self.service.get_preset(second["metadata"]["id"])
            self.assertEqual(round_trip["authored"]["training"]["batch_size"], 5)
            self.assertEqual(round_trip["authored"]["training"]["num_workers"], 0)
            self.assertEqual(resolved["resolved_config"]["training"]["batch_size"], 5)
            self.assertEqual(second["metadata"]["source_preset_id"], first["metadata"]["id"])
            self.assertNotEqual(first["metadata"]["id"], second["metadata"]["id"])
            self.assertEqual(self.service.get_preset(first["metadata"]["id"])["authored"]["training"]["batch_size"], 2)

    def test_managed_output_is_omitted_but_explicit_local_dataset_path_is_retained(self):
        def managed(result):
            result["canonical_authored"]["experiment"] = {"output_dir": "managed/run-1"}
            result["canonical_authored"]["extensions"] = {"key.with/slash~": "managed/value", "retained": 1}
            result["provenance"]["/experiment/output_dir"] = {"source": "workbench-managed"}
            result["provenance"]["/extensions/key.with~1slash~0"] = {"source": "workbench-managed"}
            return result
        self.runner.transform = managed
        absolute = str(self.workspace / "input.csv")
        exported = self.service.export(self.request(authored={"device": "cpu", "csv": {"csv_path": absolute}}))
        self.assertNotIn("experiment", exported["configuration"])
        self.assertEqual(exported["configuration"]["extensions"], {"retained": 1})
        self.assertEqual(exported["configuration"]["csv"]["csv_path"], absolute)
        self.assertIn("/experiment/output_dir", exported["omitted_paths"])
        self.assertTrue(any(item["code"] == "LOCAL_PATH_REQUIRES_PREFLIGHT" for item in exported["warnings"]))

    def test_resume_override_conflict_is_not_lost_by_premerging_authored_input(self):
        request = self.request(authored={"device": "cpu", "checkpoint": {"load_checkpoint": {
            "enabled": True, "path": "old/checkpoint.pth", "load_optimizer": True}}},
            overrides={"training.optimizer.lr": .02})
        result = self.service.resolve(request)
        self.assertFalse(result["valid"])
        with self.assertRaises(ConfigurationError) as invalid:
            self.service.save_preset(request, name="invalid resume")
        self.assertEqual(invalid.exception.status, 422)
        self.assertFalse(self.workspace.exists())

    def test_schema_change_rejects_before_helper_and_old_preset_is_revalidated(self):
        request = self.request()
        saved = self.service.save_preset(request, name="old schema")
        calls = len(self.runner.calls)
        self.revision.value = "b" * 64
        with self.assertRaises(ConfigurationError) as stale:
            self.service.resolve(request)
        self.assertEqual(stale.exception.code, "SCHEMA_CHANGED")
        self.assertEqual(len(self.runner.calls), calls)
        current = self.request(authored={}, preset_id=saved["metadata"]["id"])
        current.pop("authored")
        result = self.service.resolve(current)
        self.assertTrue(result["valid"])
        self.assertEqual(result["source"]["kind"], "preset")
        self.assertTrue(any(item["code"] == "PRESET_SCHEMA_CHANGED" for item in result["warnings"]))

    def test_model_change_reports_old_fields_and_never_prunes_them(self):
        authored = {"device": "cpu", "model": {"depths": [16, 32]}}
        before = self.request(authored=authored)
        after = self.request(model="cellpose", authored=authored)
        result = self.service.resolve(after)
        self.assertFalse(result["valid"])
        self.assertEqual(result["canonical_authored"]["model"]["depths"], [16, 32])
        self.assertTrue(any(item["path"] == "/model/depths" for item in result["errors"]))
        changed = self.service.diff(before, after)
        self.assertFalse(changed["valid"])
        self.assertTrue(changed["diff_available"])
        self.assertTrue(any(item["path"] == "/model_name" for item in changed["context_changes"]))

    def test_current_diff_separates_effective_derived_values_and_source_changes(self):
        before = self.request(authored={"device": "cpu", "training": {"epochs": 10, "batch_size": 4}})
        after = self.request(authored={"device": "cpu", "training": {"epochs": 20}})
        authored = self.service.diff(before, after, kind="authored")
        effective = self.service.diff(before, after, kind="resolved")
        self.assertTrue(any(item["path"] == "/training/batch_size" and item["operation"] == "removed" for item in authored["changes"]))
        fields = {item["path"]: item for item in effective["changes"]}
        self.assertEqual(fields["/training/batch_size"]["operation"], "source_changed")
        self.assertEqual(fields["/training/batch_size"]["after_provenance"]["source"], "defaults")
        self.assertEqual(fields["/lr_scheduler/config/max_epochs"]["after"], 20)
        self.assertTrue(fields["/lr_scheduler/config/max_epochs"]["after_provenance"]["derived"])

    def test_diff_context_includes_input_fingerprint_even_when_resolved_values_match(self):
        before = self.request()
        before.pop("authored")
        after = copy.deepcopy(before)
        before["yaml_text"] = "device: cpu\ntraining: {epochs: 12}\n"
        after["yaml_text"] = "# same effective values\ndevice: cpu\ntraining: {epochs: 12}\n"
        result = self.service.diff(before, after, kind="resolved")
        self.assertTrue(any("input" in item["path"] for item in result["context_changes"]), result)
        self.assertFalse(any(item["value_changed"] for item in result["changes"]))

    def test_saved_snapshots_ignore_current_schema_defaults_and_helper(self):
        self.runner.failure = AssertionError("Historical data must not be resolved")
        self.revision.failure = RevisionChanged("Current code need not reinterpret old data")
        before = {"configuration": {"retired_field": None}, "context": {"schema_hash": "historical-a", "model_name": "retired-model"}}
        after = {"configuration": {"retired_field": False}, "context": {"schema_hash": "historical-b", "model_name": "other-retired-model"}}
        result = self.service.diff_snapshots(before, after)
        self.assertEqual(result["source"], "supplied_snapshots")
        self.assertFalse(result["reinterpreted"])
        self.assertEqual(result["changes"][0]["path"], "/retired_field")
        self.assertEqual(self.runner.calls, [])

    def test_http_session_host_origin_and_stale_schema_are_enforced(self):
        request = self.request()
        with self.client() as client:
            path = "/api/v1/configurations/schema?model_name=unet&mode=api"
            self.assertEqual(client.get(path).status_code, 401)
            self.assertEqual(client.get(path, headers={**HEADERS, "Host": "outside.example"}).status_code, 400)
            self.assertEqual(client.get(path, headers={**HEADERS, "Origin": "https://outside.example"}).status_code, 403)
            good = client.get(path, headers=HEADERS)
            self.assertEqual(good.status_code, 200)
            self.assertEqual(good.headers["cache-control"], "no-store")
            request["schema_hash"] = "0" * 64
            response = client.post("/api/v1/configurations/resolve", headers=HEADERS, json=request)
            self.assertEqual(response.status_code, 409, response.text)
            self.assertEqual(response.json()["code"], "SCHEMA_CHANGED")
        self.assertEqual(self.runner.calls, [])

    def test_http_validation_save_get_and_diff_round_trip(self):
        request = self.request(authored={"device": "cpu", "seed": None, "wandb": {"tags": []}}, overrides={"training.num_workers": 0})
        with self.client() as client:
            response = client.post("/api/v1/configurations/validate", headers=HEADERS, json=request)
            self.assertEqual(response.status_code, 200, response.text)
            self.assertTrue(response.json()["valid"])
            saved = client.post("/api/v1/configuration-presets", headers=HEADERS,
                                json={"configuration": request, "name": "HTTP 模板"})
            self.assertEqual(saved.status_code, 201, saved.text)
            preset_id = saved.json()["metadata"]["id"]
            loaded = client.get("/api/v1/configuration-presets/" + preset_id, headers=HEADERS)
            self.assertEqual(loaded.status_code, 200, loaded.text)
            self.assertEqual(loaded.json()["authored"]["wandb"]["tags"], [])
            self.assertIn("seed", loaded.json()["authored"])
            self.assertIsNone(loaded.json()["authored"]["seed"])
            listing = client.get("/api/v1/configuration-presets", headers=HEADERS)
            self.assertEqual(len(listing.json()["items"]), 1)
            changed = copy.deepcopy(request)
            changed["overrides"]["training.batch_size"] = 7
            diff = client.post("/api/v1/configurations/diff", headers=HEADERS,
                               json={"before": request, "after": changed, "kind": "resolved"})
            self.assertEqual(diff.status_code, 200, diff.text)
            self.assertTrue(diff.json()["has_changes"])

    def test_http_invalid_envelopes_and_invalid_configuration_never_write_presets(self):
        request = self.request()
        with self.client() as client:
            for addition in ({"yaml_text": "device: cpu"}, {"preset_id": str(uuid4())}, {"config_path": "arbitrary.yaml"},
                             {"resolved_config": {}}, {"schema_hash": None}):
                with self.subTest(addition=addition):
                    response = client.post("/api/v1/configurations/resolve", headers=HEADERS, json={**request, **addition})
                    self.assertEqual(response.status_code, 422, response.text)
            invalid = {**request, "overrides": {"training.batch_size": 0}}
            response = client.post("/api/v1/configuration-presets", headers=HEADERS,
                                   json={"configuration": invalid, "name": "invalid"})
            self.assertEqual(response.status_code, 422, response.text)
            self.assertEqual(response.json()["code"], "CONFIGURATION_INVALID")
            missing = client.get("/api/v1/configuration-presets/" + str(uuid4()), headers=HEADERS)
            self.assertEqual(missing.status_code, 404)
            self.assertEqual(client.get("/api/v1/configurations/schema?model_name=missing", headers=HEADERS).status_code, 422)
        self.assertFalse(self.workspace.exists())

    def test_http_gate_revision_failure_helper_deadline_and_capacity_are_safe(self):
        request = self.request()
        with self.client() as client:
            self.ready = False
            unavailable = client.post("/api/v1/configurations/resolve", headers=HEADERS, json=request)
            self.assertEqual(unavailable.status_code, 503)
            self.ready = True
            self.revision.failure = RevisionChanged("sensitive source path")
            changed = client.post("/api/v1/configurations/resolve", headers=HEADERS, json=request)
            self.assertEqual(changed.status_code, 409)
            self.assertNotIn("sensitive", changed.text)
            self.revision.failure = None
            for code, status in (("CONFIGURATION_HELPER_TIMEOUT", 504), ("CONFIGURATION_HELPER_BUSY", 503),
                                 ("CONFIGURATION_REQUEST_TOO_LARGE", 413), ("CONFIGURATION_RESPONSE_TOO_LARGE", 413)):
                with self.subTest(code=code):
                    self.runner.failure = HelperUnavailable(code)
                    response = client.post("/api/v1/configurations/resolve", headers=HEADERS, json=request)
                    self.assertEqual(response.status_code, status, response.text)
                    self.assertEqual(response.json()["code"], code)
            self.runner.failure = None
            self.service._slots.acquire()
            self.service._slots.acquire()
            try:
                response = client.post("/api/v1/configurations/resolve", headers=HEADERS, json=request)
                self.assertEqual(response.status_code, 503, response.text)
                self.assertEqual(response.json()["code"], "CONFIGURATION_BUSY")
            finally:
                self.service._slots.release()
                self.service._slots.release()
        self.assertFalse(self.workspace.exists())

    def test_http_historical_snapshot_diff_never_resolves_current_code(self):
        self.runner.failure = AssertionError("Unexpected helper call")
        self.revision.failure = RevisionChanged("Old source unavailable")
        with self.client() as client:
            response = client.post("/api/v1/configurations/diff/snapshots", headers=HEADERS, json={
                "before": {"configuration": {"obsolete": None}, "context": {"schema_hash": "old"}},
                "after": {"configuration": {"obsolete": False}, "context": {"schema_hash": "different"}}})
            self.assertEqual(response.status_code, 200, response.text)
            self.assertFalse(response.json()["reinterpreted"])
            self.assertEqual(response.json()["changes"][0]["path"], "/obsolete")
        self.assertEqual(self.runner.calls, [])

    def test_enabled_app_mounts_configuration_routes_without_training_or_workspace_writes(self):
        foundation = create_app(AppSettings(self.workspace, session_token=TOKEN))
        with TestClient(foundation, base_url=ORIGIN, client=("127.0.0.1", 52301)) as client:
            response = client.get("/api/v1/configurations/schema?model_name=unet", headers=HEADERS)
            self.assertEqual(response.status_code, 404)
            self.assertFalse(client.get("/api/v1/health").json()["capabilities"]["training_configuration"])
        app = create_app(AppSettings(self.workspace, session_token=TOKEN, enable_task_management=True),
                         supervisor_factory=InertActor)
        self.assertFalse(self.workspace.exists())
        with TestClient(app, base_url=ORIGIN, client=("127.0.0.1", 52301)) as client:
            health = client.get("/api/v1/health").json()
            self.assertEqual(health["stage"], "P1-13")
            self.assertTrue(health["capabilities"]["training_configuration"])
            self.assertFalse(health["capabilities"]["training_execution"])
            self.assertFalse(health["capabilities"]["training_preflight"])
            response = client.get("/api/v1/configurations/schema?model_name=unet", headers=HEADERS)
            self.assertEqual(response.status_code, 200, response.text)
            self.assertFalse(self.workspace.exists())


if __name__ == "__main__":
    unittest.main()
