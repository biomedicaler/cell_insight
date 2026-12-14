"""P1-06 authored Schema contracts; no model construction or training."""
from __future__ import annotations

import copy
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import unittest
from unittest.mock import patch

from jsonschema import Draft202012Validator

from src.utils.config import code_defaults, resolve_config, set_path
from workbench.configuration.schema import export_schema


ROOT = Path(__file__).resolve().parents[1]
REVISION = "fixture-pipeline-revision-1"
MODELS = ("unet", "cellpose")
MODES = ("api", "train", "predict", "evaluate", "export")


def field(document, path):
    node = document["json_schema"]
    for part in path.split("."):
        node = node["properties"][part]
    return node


def authored(path, value):
    result = {}
    set_path(result, path, value)
    return result


def paths(tree, parent=""):
    result = set()
    for key, value in tree.items():
        path = parent + "." + key if parent else key
        result.add(path)
        if isinstance(value, dict):
            result.update(paths(value, path))
    return result


class SchemaContractTests(unittest.TestCase):
    def schema(self, model="unet", mode="api", revision=REVISION):
        return export_schema(model, mode, pipeline_revision=revision)

    def test_draft_schema_and_raw_defaults_for_every_builtin_model_and_mode(self):
        for model in MODELS:
            for mode in MODES:
                with self.subTest(model=model, mode=mode):
                    result = self.schema(model, mode)
                    self.assertEqual(result["schema_version"], 1)
                    self.assertEqual(result["model_name"], model)
                    self.assertEqual(result["mode"], mode)
                    self.assertEqual(result["pipeline_revision"], REVISION)
                    self.assertEqual(result["schema_scope"], "canonical_authored")
                    self.assertEqual(result["json_schema"]["$schema"], "https://json-schema.org/draft/2020-12/schema")
                    Draft202012Validator.check_schema(result["json_schema"])
                    Draft202012Validator(result["json_schema"]).validate(result["defaults"])
                    self.assertEqual(result["defaults"], code_defaults(model))

    def test_every_declared_default_path_has_schema_and_display_metadata(self):
        for model in MODELS:
            with self.subTest(model=model):
                result = self.schema(model)
                expected = paths(code_defaults(model))
                self.assertEqual(set(result["ui_schema"]["fields"]), expected)
                self.assertEqual(result["json_schema"]["x-field-path"], "")
                self.assertIn("dict", result["json_schema"]["x-python-types"])
                for path in expected:
                    node = field(result, path)
                    self.assertEqual(node["x-field-path"], path)
                    self.assertIsInstance(node["x-python-types"], list)
                    self.assertTrue(node["x-python-types"])

    def test_schema_is_optional_authored_patch_not_a_resolved_required_tree(self):
        for model in MODELS:
            result = self.schema(model, "train")
            validator = Draft202012Validator(result["json_schema"])
            for value in ({}, {"training": {}}, {"training": {"optimizer": {"lr": 0.02}}}):
                with self.subTest(model=model, value=value):
                    validator.validate(value)
            self.assertNotIn("required", result["json_schema"])
            self.assertTrue(result["server_validation"]["required"])

    def test_scalar_type_nullable_and_boolean_exclusions_match_authority(self):
        validator = Draft202012Validator(self.schema()["json_schema"])
        invalid = {"training.batch_size": [False, None, "4", []],
                   "training.optimizer.lr": [False, "0.2", {}],
                   "training.use_amp": [0, "false", None],
                   "checkpoint.load_checkpoint.resume_epoch": [0, "false"],
                   "wandb.tags": ["single-tag"], "device": [False, 0]}
        for path, values in invalid.items():
            for value in values:
                with self.subTest(path=path, value=value):
                    self.assertFalse(validator.is_valid(authored(path, value)))
                    with self.assertRaises(ValueError):
                        resolve_config("unet", {"device": "cpu"}, overrides={path: value})
        for path in ("device", "seed", "transform.target_size", "transform.scale_range",
                     "training.lora.target_modules", "training.lora.modules_to_save",
                     "checkpoint.load_checkpoint.resume_epoch", "training.max_grad_norm",
                     "lr_scheduler.config.max_epochs", "training.optimizer.differential_lr.encoder"):
            with self.subTest(nullable=path):
                validator.validate(authored(path, None))

    def test_existing_scalar_ranges_and_enumerations_are_exported(self):
        validator = Draft202012Validator(self.schema()["json_schema"])
        invalid = [("training.epochs", 0), ("training.optimizer.lr", 0),
                   ("training.num_workers", -1), ("training.optimizer.weight_decay", -1),
                   ("seed", -1), ("seed", 2**32), ("device", "gpu"),
                   ("logging.level", "TRACE"), ("training.optimizer.type", "new_optimizer"),
                   ("lr_scheduler.type", "unknown"), ("inference.tile_overlap", 1.001),
                   ("evaluation.threshold", -.01), ("early_stopping.mode", "mean")]
        for path, value in invalid:
            with self.subTest(path=path, value=value):
                self.assertFalse(validator.is_valid(authored(path, value)))
        valid = [("training.epochs", 1), ("training.num_workers", 0),
                 ("seed", 2**32 - 1), ("device", "cuda:12"),
                 ("logging.level", "DEBUG"), ("training.optimizer.type", "sgd"),
                 ("evaluation.threshold", 0), ("evaluation.threshold", 1)]
        for path, value in valid:
            with self.subTest(path=path, value=value):
                validator.validate(authored(path, value))

    def test_model_specific_defaults_and_field_sets_remain_distinct(self):
        unet, cellpose = self.schema("unet"), self.schema("cellpose")
        self.assertEqual(unet["defaults"]["pipeline"]["type"], "unet")
        self.assertEqual(cellpose["defaults"]["pipeline"]["type"], "cellpose")
        self.assertEqual(cellpose["defaults"]["csv"]["label_type"], "flow_labels")
        self.assertEqual(cellpose["defaults"]["csv"]["target_key"], "flow_path")
        self.assertIn("bsize", cellpose["json_schema"]["properties"]["model"]["properties"])
        self.assertNotIn("bsize", unet["json_schema"]["properties"]["model"]["properties"])
        self.assertFalse(Draft202012Validator(cellpose["json_schema"]).is_valid({"model": {"bsize": 0}}))

    def test_unknown_canonical_keys_and_other_model_fields_are_rejected(self):
        validator = Draft202012Validator(self.schema()["json_schema"])
        for value in ({"typo": 1}, {"training": {"batch_szie": 4}}, {"model": {"bsize": 256}},
                      {"training": {"learning_rate": .001}}, {"loader": {"batch_size": 4}}):
            with self.subTest(value=value):
                self.assertFalse(validator.is_valid(value))
        # Alias canonicalization belongs to the authoritative resolver. This
        # Schema explicitly describes canonical fields, not raw legacy YAML.
        with self.assertWarns(FutureWarning):
            actual = resolve_config("unet", {"device": "cpu", "training": {"learning_rate": .02}})
        self.assertEqual(actual["training"]["optimizer"]["lr"], .02)

    def test_open_mappings_keep_dynamic_keys_and_auxiliary_semantics_server_owned(self):
        validator = Draft202012Validator(self.schema()["json_schema"])
        for path in ("csv.filter_config", "evaluation.prediction_dirs", "inference.ensemble.model1_config"):
            with self.subTest(path=path):
                validator.validate(authored(path, {"dynamic column / key": {"values": [False, None, "value"]}}))
                self.assertFalse(validator.is_valid(authored(path, None)))
                self.assertFalse(validator.is_valid(authored(path, [])))
        example = {"device": "cpu", "inference": {"ensemble": {
            "model1_type": "cellpose", "model1_config": {"bsize": -1}}}}
        validator.validate(example)
        resolve_config("unet", example)

    def test_previously_unconstrained_lists_and_numbers_are_not_tightened(self):
        validator = Draft202012Validator(self.schema()["json_schema"])
        examples = [("model.depths", [None, False, {"arbitrary": "value"}, ["nested"]]),
                    ("lr_scheduler.config.milestones", ["a", False, None]),
                    ("transform.rescale", [None, "free"]),
                    ("transform.degradation.poisson_lam_range", ["untyped", None]),
                    ("training.lora.lora_dropout", 5.0),
                    ("training.optimizer.momentum", -3.0),
                    ("lr_scheduler.config.gamma", -2.0),
                    ("lr_scheduler.config.target_lr", -1.0),
                    ("model.architecture", "future-architecture"),
                    ("csv.label_type", "future-label"),
                    ("training.lora.bias", "future-bias"),
                    ("lr_scheduler.config.mode", "future-mode")]
        for path, value in examples:
            with self.subTest(path=path, value=value):
                validator.validate(authored(path, value))
                resolve_config("unet", {"device": "cpu"}, overrides={path: value})

    def test_existing_string_item_rules_are_exported_but_complex_shapes_stay_server_owned(self):
        validator = Draft202012Validator(self.schema()["json_schema"])
        for path in ("wandb.tags", "inference.images", "training.lora.target_modules", "training.lora.modules_to_save"):
            with self.subTest(path=path):
                validator.validate(authored(path, ["a", "b"]))
                self.assertFalse(validator.is_valid(authored(path, ["a", 3])))
                with self.assertRaises(ValueError):
                    resolve_config("unet", {"device": "cpu"}, overrides={path: ["a", 3]})
        for value in ({"transform": {"target_size": [32]}},
                      {"training": {"optimizer": {"betas": [0.9, 2.0]}}},
                      {"inference": {"output_quantiles": [.9, .1]}},
                      {"training": {"use_amp": True, "use_bfloat16": True}}):
            with self.subTest(server_semantics=value):
                validator.validate(value)
                with self.assertRaises(ValueError):
                    resolve_config("unet", {"device": "cpu", **value})

    def test_schema_does_not_resolve_devices_paths_or_derived_settings(self):
        result = self.schema("cellpose", "export")
        defaults = result["defaults"]
        self.assertIsNone(defaults["device"])
        self.assertEqual(defaults["experiment"]["output_dir"], "outputs/runs")
        self.assertIsNone(defaults["pipeline"]["config"]["tile_bsize"])
        self.assertIsNone(defaults["training"]["optimizer"]["differential_lr"]["encoder"])
        self.assertIsNone(defaults["lr_scheduler"]["config"]["max_epochs"])
        self.assertIsNone(defaults["csv"]["data_root"])

    def test_ui_metadata_is_display_only_with_no_business_constraints(self):
        for model in MODELS:
            ui = self.schema(model)["ui_schema"]
            self.assertEqual(set(ui), {"groups", "fields"})
            groups = set()
            for group in ui["groups"]:
                self.assertLessEqual(set(group), {"id", "label", "order"})
                groups.add(group["id"])
            for path, metadata in ui["fields"].items():
                with self.subTest(model=model, path=path):
                    self.assertLessEqual(set(metadata), {"label", "description", "group", "order", "widget", "advanced"})
                    self.assertIn(metadata["group"], groups)
                    self.assertIsInstance(metadata["label"], str)

    def test_server_rules_expose_limitations_and_do_not_claim_full_validation(self):
        result = self.schema("cellpose", "train")
        validation = result["server_validation"]
        self.assertTrue(validation["required"])
        rules = validation["rules"]
        self.assertTrue(rules)
        self.assertEqual(len({rule["id"] for rule in rules}), len(rules))
        for rule in rules:
            self.assertIsInstance(rule["description"], str)
            self.assertTrue(rule["description"])
            self.assertIsInstance(rule["paths"], list)
        mentioned = {path for rule in rules for path in rule["paths"]}
        for path in ("csv.csv_path", "transform.target_size", "checkpoint.load_checkpoint",
                     "training.optimizer", "inference.ensemble.model1_config"):
            self.assertTrue(any(value == path or value.startswith(path + ".") or path.startswith(value + ".")
                                for value in mentioned), path)

    def test_python_integer_representation_is_explicit_and_python_still_decides(self):
        result = self.schema()
        self.assertIn("int", field(result, "training.batch_size")["x-python-types"])
        # JSON Schema defines 1.0 as an integer, Python's existing config type
        # check does not. Schema acceptance is never permission to start a task.
        Draft202012Validator(result["json_schema"]).validate({"training": {"batch_size": 1.0}})
        with self.assertRaises(ValueError):
            resolve_config("unet", {"device": "cpu", "training": {"batch_size": 1.0}})
        self.assertIn("tuple", field(result, "transform.target_size")["x-python-types"])
        resolve_config("unet", {"device": "cpu", "transform": {"target_size": (32, 64)}})

    def test_document_hash_is_deterministic_and_covers_returned_contract(self):
        result = self.schema()
        content = {key: value for key, value in result.items() if key != "schema_hash"}
        expected = hashlib.sha256(json.dumps(content, sort_keys=True, ensure_ascii=False,
                                             separators=(",", ":"), allow_nan=False).encode("utf-8")).hexdigest()
        self.assertEqual(result["schema_hash"], expected)
        self.assertEqual(result, self.schema())
        self.assertNotEqual(result["schema_hash"], self.schema("cellpose")["schema_hash"])
        self.assertNotEqual(result["schema_hash"], self.schema(mode="train")["schema_hash"])
        self.assertNotEqual(result["schema_hash"], self.schema(revision="fixture-pipeline-revision-2")["schema_hash"])

    def test_returned_defaults_schema_and_ui_can_be_mutated_without_shared_state(self):
        first = self.schema()
        expected = copy.deepcopy(first)
        first["defaults"]["training"]["batch_size"] = -99
        first["json_schema"]["properties"]["training"]["properties"].clear()
        first["ui_schema"]["fields"]["training.batch_size"]["label"] = "changed"
        first["server_validation"]["rules"].clear()
        self.assertEqual(self.schema(), expected)
        self.assertEqual(code_defaults("unet")["training"]["batch_size"], 4)

    def test_export_has_no_source_file_environment_or_runtime_device_dependency(self):
        baseline = self.schema()
        with patch.object(Path, "read_text", side_effect=AssertionError("Unexpected source/YAML read")), \
                patch.object(Path, "read_bytes", side_effect=AssertionError("Unexpected source/YAML read")), \
                patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": "", "model_name": "untrusted_environment_name"}):
            self.assertEqual(self.schema(), baseline)

    def test_import_and_export_do_not_load_ml_pipeline_or_touch_runtime_surfaces(self):
        program = r'''
import builtins, json, pathlib, subprocess, socket, sys
original_import = builtins.__import__
def guarded(name, *args, **kwargs):
    if name == "torch" or name.startswith("torch.") or name == "wandb" or name.startswith("wandb.") or name.startswith(("src.models", "src.pipeline")):
        raise AssertionError("Forbidden runtime import: " + name)
    return original_import(name, *args, **kwargs)
def forbidden(*args, **kwargs):
    raise AssertionError("Schema export touched a runtime surface")
builtins.__import__ = guarded
pathlib.Path.read_text = pathlib.Path.read_bytes = forbidden
subprocess.Popen = socket.socket = forbidden
from workbench.configuration.schema import export_schema
for model in ("unet", "cellpose"):
    result = export_schema(model, "train", pipeline_revision="pure-contract-check")
    json.dumps(result, allow_nan=False)
bad = [name for name in sys.modules if name == "torch" or name.startswith("torch.") or name == "wandb" or name.startswith("wandb.") or name.startswith(("src.models", "src.pipeline"))]
assert not bad, bad
print("SCHEMA_PURE_OK")
'''
        result = subprocess.run([sys.executable, "-B", "-c", program], cwd=ROOT,
                                env=dict(os.environ, PYTHONDONTWRITEBYTECODE="1"),
                                capture_output=True, text=True, timeout=15)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stdout.strip(), "SCHEMA_PURE_OK")

    def test_unknown_export_model_mode_and_missing_revision_are_rejected(self):
        with self.assertRaises(ValueError):
            self.schema("unknown-model")
        with self.assertRaises(ValueError):
            self.schema(mode="unknown-mode")
        with self.assertRaises(TypeError):
            export_schema("unet")

    def test_raw_variables_need_python_preprocessing_before_literal_schema_checks(self):
        document = self.schema()
        raw = {"device": "${P106_DEVICE}", "logging": {"level": "${P106_LOG_LEVEL}"}}
        validator = Draft202012Validator(document["json_schema"])
        self.assertFalse(validator.is_valid(raw))
        self.assertFalse(document["input_contract"]["accepts_raw_yaml_templates"])
        self.assertEqual(document["input_contract"]["phase"], "after_variable_expansion_and_alias_canonicalization")
        with patch.dict(os.environ, {"P106_DEVICE": "cpu", "P106_LOG_LEVEL": "WARNING"}):
            resolved = resolve_config("unet", raw)
        self.assertEqual(resolved["device"], "cpu")
        self.assertEqual(resolved["logging"]["level"], "WARNING")
        self.assertTrue(validator.is_valid(resolved.supplied))
        self.assertEqual(raw["device"], "${P106_DEVICE}")


if __name__ == "__main__":
    unittest.main()
