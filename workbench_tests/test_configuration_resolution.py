"""P1-07 resolver/helper contracts, with no model creation or training."""
from __future__ import annotations

import copy
import hashlib
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import types
import unittest
from unittest.mock import patch

from src.utils.config import resolve_config
from workbench.configuration.helper import ConfigurationResolver, HelperUnavailable
from workbench.configuration.resolution import resolve_document
from workbench.configuration.revision import RevisionChanged, RevisionGuard, source_revision
from workbench.worker_io import config_digest


class ConfigurationResolutionTests(unittest.TestCase):
    def request(self, **changes):
        request = {"model_name": "unet", "mode": "api", "authored": {"device": "cpu"}}
        request.update(changes)
        return request

    def test_resolved_values_and_digest_match_the_existing_resolver(self):
        for model in ("unet", "cellpose"):
            for mode in ("api", "train", "predict", "evaluate", "export"):
                with self.subTest(model=model, mode=mode):
                    raw = {"device": "cpu", "csv": {"csv_path": "data/中文 inputs.csv"},
                           "training": {"optimizer": {"lr": .02}}}
                    overrides = {"training.batch_size": 3, "training.num_workers": 0}
                    result = resolve_document(self.request(model_name=model, mode=mode, authored=raw, overrides=overrides))
                    self.assertTrue(result["valid"], result)
                    expected = resolve_config(model, raw, mode=mode, overrides=overrides)
                    self.assertEqual(result["resolved_config"], dict(expected))
                    self.assertEqual(result["config_digest"], config_digest(dict(expected)))
                    self.assertEqual(raw["training"]["optimizer"]["lr"], .02)

    def test_yaml_scientific_notation_and_original_input_hash(self):
        text = "device: cpu\ntraining:\n  optimizer:\n    lr: 1e-4\nwandb:\n  tags: []\n"
        result = resolve_document(self.request(authored=None, yaml_text=text))
        self.assertTrue(result["valid"])
        self.assertEqual(result["resolved_config"]["training"]["optimizer"]["lr"], .0001)
        self.assertEqual(result["input_provenance"]["input_sha256"], hashlib.sha256(text.encode()).hexdigest())
        self.assertEqual(result["input_provenance"]["kind"], "yaml")

    def test_duplicate_yaml_invalid_mapping_and_recursive_values_fail_safely(self):
        for text in ("seed: 1\nseed: 2", "[1,2]", "csv: &a {x: *a}", "csv: {filter_config: {day: 2026-12-11}}"):
            with self.subTest(text=text):
                result = resolve_document(self.request(authored=None, yaml_text=text))
                self.assertFalse(result["valid"])
                self.assertTrue(result["errors"])
                json.dumps(result, allow_nan=False)

    def test_template_canonicalization_keeps_variables_null_false_empty_and_overrides(self):
        raw = {"model": {"device": "${P107_DEVICE}"}, "device": "cpu", "seed": None,
               "wandb": {"tags": []}, "training": {"use_amp": False, "optimizer": {"differential_lr": {"encoder": None}}}}
        with patch.dict(os.environ, {"P107_DEVICE": "cpu"}):
            result = resolve_document(self.request(authored=raw, overrides={"loader.num_workers": 0}))
        self.assertTrue(result["valid"], result)
        self.assertEqual(result["canonical_authored"]["device"], "${P107_DEVICE}")
        self.assertEqual(result["canonical_literal"]["device"], "cpu")
        self.assertEqual(result["canonical_authored"]["training"]["num_workers"], 0)
        self.assertIsNone(result["canonical_authored"]["training"]["optimizer"]["differential_lr"]["encoder"])
        self.assertFalse(result["canonical_authored"]["training"]["use_amp"])
        self.assertEqual(result["canonical_authored"]["wandb"]["tags"], [])
        self.assertNotIn("loader", result["canonical_authored"])
        self.assertNotIn("device", result["canonical_authored"]["model"])
        self.assertTrue(result["warnings"])

    def test_authored_template_does_not_freeze_derived_values_or_runtime_paths(self):
        result = resolve_document(self.request(authored={"device": "cpu", "training": {"num_workers": 0}}))
        self.assertTrue(result["valid"])
        self.assertNotIn("experiment", result["canonical_authored"])
        self.assertNotIn("checkpoint", result["canonical_authored"])
        self.assertNotIn("optimizer", result["canonical_authored"]["training"])
        self.assertIsNone(result["resolved_config"]["training"]["prefetch_factor"])
        self.assertTrue(result["provenance"]["/training/prefetch_factor"]["derived"])
        self.assertEqual(result["provenance"]["/training/num_workers"]["source"], "authored")

    def test_override_provenance_and_paths_use_json_pointer(self):
        result = resolve_document(self.request(authored={"device": "cpu", "csv": {"filter_config": {"a/b~c": 0}}},
                                               overrides={"training.optimizer.lr": .2}))
        self.assertTrue(result["valid"])
        self.assertEqual(result["provenance"]["/training/optimizer/lr"]["source"], "override")
        self.assertEqual(result["provenance"]["/csv/filter_config/a~1b~0c"]["source"], "authored")
        self.assertTrue(result["provenance"]["/training/optimizer/differential_lr/encoder"]["derived"])
        self.assertEqual(result["provenance"]["/training/epochs"]["source"], "defaults")
        self.assertTrue(all(not source["managed"] for source in result["provenance"].values()))

    def test_field_errors_are_located_from_shared_specs_and_unknown_fields_are_retained(self):
        raw = {"device": "cpu", "training": {"batch_size": False, "unknown_setting": 8}}
        result = resolve_document(self.request(authored=raw))
        self.assertFalse(result["valid"])
        self.assertEqual({error["path"] for error in result["errors"]}, {"/training/batch_size", "/training/unknown_setting"})
        self.assertEqual(result["authored"], raw)
        self.assertEqual(result["canonical_authored"]["training"]["unknown_setting"], 8)
        self.assertFalse(result["diagnostics_complete"])
        aliased = resolve_document(self.request(overrides={"loader.batch_size": False}))
        self.assertFalse(aliased["valid"])
        self.assertEqual(aliased["overrides"], {"loader.batch_size": False})
        self.assertEqual(aliased["canonical_overrides"], {"training.batch_size": False})

    def test_complex_invalidity_is_form_level_with_candidates_not_guessed_rule(self):
        result = resolve_document(self.request(authored={"device": "cpu", "training": {"use_amp": True, "use_bfloat16": True}}))
        self.assertFalse(result["valid"])
        self.assertEqual(result["errors"][0]["path"], "")
        self.assertIn("candidate_related_rules", result)
        self.assertNotIn("rule_id", result["errors"][0])
        self.assertTrue(any(rule["id"] == "precision_modes" for rule in result["candidate_related_rules"]))

    def test_full_resume_and_fixed_group_overrides_keep_cli_conflict_semantics(self):
        configurations = [
            {"device": "cpu", "checkpoint": {"load_checkpoint": {"enabled": True, "path": "resume.pth", "load_optimizer": True}}},
            {"device": "cpu", "training": {"optimizer": {"differential_lr": {"enabled": True, "encoder": .01}}}},
        ]
        for raw in configurations:
            result = resolve_document(self.request(authored=raw, overrides={"training.optimizer.lr": .2}))
            self.assertFalse(result["valid"])
            self.assertEqual(result["errors"][0]["path"], "")

    def test_parent_child_overrides_and_alias_conflicts_are_not_silently_merged(self):
        for overrides in ({"training": {"batch_size": 3}, "training.batch_size": 4},
                          {"training.learning_rate": .1, "training.optimizer.lr": .2}):
            result = resolve_document(self.request(overrides=overrides))
            self.assertFalse(result["valid"])
            self.assertEqual(result["errors"][0]["path"], "")
            self.assertEqual(result["errors"][0]["code"], "INVALID_OVERRIDES")
            self.assertEqual(result["overrides"], overrides)
            self.assertNotIn("canonical_authored", result)

    def test_contradictory_authored_aliases_do_not_create_a_misleading_diff_document(self):
        raw = {"device": "cpu", "model": {"device": "cuda"}}
        result = resolve_document(self.request(authored=raw))
        self.assertFalse(result["valid"])
        self.assertEqual(result["authored"], raw)
        self.assertNotIn("canonical_authored", result)

    def test_literal_dotted_keys_do_not_impersonate_a_nested_declared_field(self):
        for raw in ({"device": "cpu", "training.batch_size": 2},
                    {"device": "cpu", "training": {"optimizer.lr": .2}}):
            result = resolve_document(self.request(authored=raw))
            self.assertFalse(result["valid"])
            self.assertEqual(result["errors"][0]["code"], "UNKNOWN_FIELD")
            self.assertIn(".", result["errors"][0]["path"])

    def test_model_switch_keeps_foreign_fields_in_invalid_authored_document(self):
        raw = {"device": "cpu", "model": {"name": "unet", "depths": [8, 16], "architecture": "unet"}}
        result = resolve_document(self.request(model_name="cellpose", authored=raw))
        self.assertFalse(result["valid"])
        self.assertIn("/model/depths", {error["path"] for error in result["errors"]})
        self.assertEqual(result["canonical_authored"]["model"]["depths"], [8, 16])

    def test_automatic_device_preserves_resolver_semantics_with_probe_stub(self):
        for available in (False, True):
            calls = []
            fake = types.SimpleNamespace(cuda=types.SimpleNamespace(is_available=lambda: calls.append(True) or available))
            with patch.dict(sys.modules, {"torch": fake}):
                result = resolve_document(self.request(authored={"device": None}))
            self.assertTrue(result["valid"])
            self.assertEqual(result["resolved_config"]["device"], "cuda" if available else "cpu")
            self.assertEqual(calls, [True])
            self.assertIsNone(result["canonical_authored"]["device"])

    def test_helper_runs_fixed_hidden_process_and_matches_direct_resolution(self):
        request = self.request()
        guard = RevisionGuard()
        run = subprocess.run
        with patch("workbench.configuration.helper.subprocess.run", wraps=run) as launched:
            actual = ConfigurationResolver().resolve(request, expected_revision=guard.check())
        self.assertEqual(launched.call_args.args[0], [sys.executable, "-B", "-m", "workbench.configuration.helper"])
        self.assertFalse(launched.call_args.kwargs["shell"])
        self.assertTrue(launched.call_args.kwargs["close_fds"])
        self.assertEqual(launched.call_args.kwargs["creationflags"], subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0)
        expected = resolve_document(request)
        self.assertEqual(actual, expected)
        self.assertTrue(actual["valid"])

    def test_helper_has_independent_hard_deadline_and_cancels_it_on_exit(self):
        from workbench.configuration import helper
        envelope = {"protocol_version": 1, "source_revision": RevisionGuard().check(), "request": self.request()}
        incoming = types.SimpleNamespace(buffer=io.BytesIO(json.dumps(envelope).encode("utf-8")))
        outgoing = types.SimpleNamespace(buffer=io.BytesIO())
        with patch.object(helper.sys, "stdin", incoming), patch.object(helper.sys, "stdout", outgoing), \
                patch.object(helper.threading, "Timer") as timer, patch.object(helper.os, "_exit") as exit_process:
            self.assertEqual(helper.main(), 0)
            timer.assert_called_once()
            self.assertEqual(timer.call_args.args[0], 60.0)
            self.assertTrue(timer.return_value.daemon)
            timer.return_value.start.assert_called_once_with()
            timer.return_value.cancel.assert_called_once_with()
            timer.call_args.args[1]()
            exit_process.assert_called_once_with(124)
        self.assertTrue(json.loads(outgoing.buffer.getvalue())["result"]["valid"])

    def test_helper_import_does_not_import_torch_or_models_in_parent(self):
        program = "from workbench.configuration.helper import ConfigurationResolver; import sys; assert not any(n=='torch' or n.startswith(('torch.','src.models','src.pipeline')) for n in sys.modules); print('PURE_HELPER_PARENT')"
        completed = subprocess.run([sys.executable, "-B", "-c", program], capture_output=True, text=True, timeout=10)
        self.assertEqual(completed.returncode, 0, completed.stderr)
        self.assertEqual(completed.stdout.strip(), "PURE_HELPER_PARENT")

    def test_helper_timeout_busy_failure_and_bad_protocol_are_bounded_errors(self):
        runner = ConfigurationResolver()
        revision = RevisionGuard().check()
        with patch("workbench.configuration.helper.subprocess.run", side_effect=subprocess.TimeoutExpired("fixed helper", 20)):
            with self.assertRaises(HelperUnavailable) as error:
                runner.resolve(self.request(), expected_revision=revision)
            self.assertEqual(error.exception.code, "CONFIGURATION_HELPER_TIMEOUT")
        # A timeout released the concurrency slot; exactly its configured two
        # slots can be taken, and a third request fails without launching.
        self.assertTrue(runner._slots.acquire(blocking=False))
        self.assertTrue(runner._slots.acquire(blocking=False))
        with patch("workbench.configuration.helper.subprocess.run", side_effect=AssertionError("Must not launch")):
            with self.assertRaises(HelperUnavailable) as error:
                runner.resolve(self.request(), expected_revision=revision)
            self.assertEqual(error.exception.code, "CONFIGURATION_HELPER_BUSY")
        runner._slots.release()
        runner._slots.release()
        for body in (b"[]", b"not JSON", b'{"protocol_version":true,"result":{}}', b'{"value":NaN}'):
            with patch("workbench.configuration.helper.subprocess.run", return_value=subprocess.CompletedProcess([], 0, body, b"secret stderr")):
                with self.assertRaises(HelperUnavailable):
                    runner.resolve(self.request(), expected_revision=revision)

    def test_helper_nonzero_error_envelope_preserves_only_known_error_codes(self):
        runner = ConfigurationResolver()
        revision = RevisionGuard().check()
        for code, expected in (
            ("CONFIGURATION_RESPONSE_TOO_LARGE", "CONFIGURATION_RESPONSE_TOO_LARGE"),
            ("CONFIGURATION_HELPER_FAILED", "CONFIGURATION_HELPER_UNAVAILABLE"),
            ("unexpected sensitive detail", "CONFIGURATION_HELPER_UNAVAILABLE"),
        ):
            with self.subTest(code=code):
                body = json.dumps({"error": code}).encode("utf-8")
                completed = subprocess.CompletedProcess([], 3, body, b"secret stderr")
                with patch("workbench.configuration.helper.subprocess.run", return_value=completed):
                    with self.assertRaises(HelperUnavailable) as error:
                        runner.resolve(self.request(), expected_revision=revision)
                self.assertEqual(error.exception.code, expected)
                self.assertEqual(str(error.exception), expected)

    def test_changed_source_cannot_silently_relabel_loaded_code(self):
        guard = RevisionGuard()
        self.assertEqual(guard.check(), source_revision())
        with patch("workbench.configuration.revision.source_revision", return_value="0" * 64):
            with self.assertRaises(RevisionChanged):
                guard.check()
            self.assertNotEqual(guard.revision, "0" * 64)
        with self.assertRaises(RevisionChanged):
            ConfigurationResolver().resolve(self.request(), expected_revision="0" * 64)

    def test_unknown_request_fields_and_nonfinite_transport_are_rejected(self):
        for change in ({"argv": ["bad"]}, {"environment": {"BAD": "1"}}, {"overrides": []},
                       {"mode": "unknown"}, {"model_name": "unknown"},
                       {"authored": {"device": "cpu", "csv": {"filter_config": {"x": float("nan")}}}}):
            with self.subTest(change=change):
                result = resolve_document(self.request(**change))
                self.assertFalse(result["valid"])


if __name__ == "__main__":
    unittest.main()
