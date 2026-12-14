"""Pure snapshot differences; no configuration resolver or execution required."""
from __future__ import annotations

import copy
import json
from pathlib import Path
import subprocess
import sys
import unittest
from unittest.mock import patch

from workbench.configuration.diff import diff_configurations


class ConfigurationDiffTests(unittest.TestCase):
    def test_missing_null_false_zero_and_number_representations_are_distinct(self):
        result = diff_configurations({"removed": None, "flag": False, "number": 1},
                                     {"added": None, "flag": 0, "number": 1.0})
        changes = {item["path"]: item for item in result["changes"]}
        self.assertEqual(changes["/removed"]["operation"], "removed")
        self.assertTrue(changes["/removed"]["before_present"])
        self.assertFalse(changes["/removed"]["after_present"])
        self.assertNotIn("after", changes["/removed"])
        self.assertEqual(changes["/added"]["operation"], "added")
        self.assertIsNone(changes["/added"]["after"])
        self.assertEqual(changes["/flag"]["operation"], "changed")
        self.assertIs(changes["/flag"]["before"], False)
        self.assertIs(type(changes["/flag"]["after"]), int)
        self.assertIs(type(changes["/number"]["before"]), int)
        self.assertIs(type(changes["/number"]["after"]), float)

    def test_array_values_are_atomic_and_element_types_are_preserved(self):
        result = diff_configurations({"list": [{"x": 1}, False]}, {"list": [{"x": 1}, 0]})
        self.assertEqual(len(result["changes"]), 1)
        self.assertEqual(result["changes"][0]["path"], "/list")
        self.assertEqual(result["changes"][0]["before"], [{"x": 1}, False])
        self.assertEqual(diff_configurations({"x": []}, {"x": []})["changes"], [])

    def test_existing_maps_recurse_but_added_removed_subtrees_are_atomic(self):
        result = diff_configurations({"training": {"batch_size": 4}, "old": {"x": 1}},
                                     {"training": {"batch_size": 8}, "new": {"x": 2}})
        self.assertEqual([item["path"] for item in result["changes"]], ["/new", "/old", "/training/batch_size"])
        self.assertEqual(result["changes"][0]["after"], {"x": 2})

    def test_empty_map_differs_from_absent_and_container_type_changes(self):
        added = diff_configurations({}, {"filter": {}})["changes"][0]
        self.assertEqual(added["operation"], "added")
        self.assertEqual(added["after"], {})
        changed = diff_configurations({"filter": {}}, {"filter": []})["changes"][0]
        self.assertEqual(changed["operation"], "changed")
        self.assertEqual(changed["path"], "/filter")

    def test_dynamic_keys_use_reversible_json_pointer_escaping(self):
        result = diff_configurations({"map": {"a/b": 1, "x~y": 2, "dot.key": 3, "": 4}},
                                     {"map": {"a/b": 2, "x~y": 3, "dot.key": 4, "": 5}})
        self.assertEqual([item["path"] for item in result["changes"]],
                         ["/map/", "/map/a~1b", "/map/dot.key", "/map/x~0y"])

    def test_equal_effective_value_with_changed_source_is_visible(self):
        values = {"training": {"batch_size": 4}}
        result = diff_configurations(values, values, kind="resolved",
            before_provenance={"/training/batch_size": {"source": "authored", "derived": False}},
            after_provenance={"/training/batch_size": {"source": "default", "derived": False}})
        change = result["changes"][0]
        self.assertEqual(change["operation"], "source_changed")
        self.assertFalse(change["value_changed"])
        self.assertTrue(change["source_changed"])
        self.assertEqual(change["before"], change["after"])
        self.assertEqual(change["after_provenance"]["source"], "default")

    def test_value_and_source_change_share_one_leaf_record(self):
        result = diff_configurations({"lr": .1}, {"lr": .2},
            before_provenance={"/lr": {"source": "authored"}},
            after_provenance={"/lr": {"source": "override", "derived": True}})
        self.assertEqual(len(result["changes"]), 1)
        change = result["changes"][0]
        self.assertEqual(change["operation"], "changed")
        self.assertTrue(change["source_changed"])
        self.assertTrue(change["value_changed"])

    def test_provenance_absence_differs_from_explicit_null(self):
        result = diff_configurations({"x": 0}, {"x": 0}, after_provenance={"/x": None})
        change = result["changes"][0]
        self.assertFalse(change["before_provenance_present"])
        self.assertTrue(change["after_provenance_present"])
        self.assertIsNone(change["after_provenance"])
        self.assertNotIn("before_provenance", change)

    def test_atomic_subtrees_keep_descendant_provenance_without_splitting_arrays(self):
        source = {"/training/batch_size": {"source": "authored"}}
        added = diff_configurations({}, {"training": {"batch_size": 4}}, after_provenance=source)["changes"][0]
        self.assertEqual(added["path"], "/training")
        self.assertEqual(added["after_provenance_descendants"], source)
        self.assertTrue(added["source_changed"])
        changed = diff_configurations({"x": [1]}, {"x": [1]},
            before_provenance={"/x/0": "default"}, after_provenance={"/x/0": "authored"})["changes"]
        self.assertEqual(len(changed), 1)
        self.assertEqual(changed[0]["path"], "/x")
        self.assertEqual(changed[0]["operation"], "source_changed")

    def test_finite_number_values_are_not_rounded_and_zero_sign_is_preserved(self):
        result = diff_configurations({"a": 0.0, "b": 0.12345678901234566},
                                     {"a": -0.0, "b": 0.12345678901234568})
        self.assertEqual([item["path"] for item in result["changes"]], ["/a", "/b"])
        self.assertEqual(json.dumps(result["changes"][0]["after"]), "-0.0")
        self.assertEqual(result["changes"][1]["after"], 0.12345678901234568)

    def test_context_changes_explain_different_model_schema_revision_and_inputs(self):
        result = diff_configurations({"x": 1}, {"x": 1}, kind="resolved",
            before_context={"model_name": "unet", "schema_hash": "old", "pipeline_revision": "r1", "device": "cpu"},
            after_context={"model_name": "cellpose", "schema_hash": "new", "pipeline_revision": "r2", "device": "cuda"})
        self.assertEqual(result["changes"], [])
        self.assertEqual([item["path"] for item in result["context_changes"]],
                         ["/device", "/model_name", "/pipeline_revision", "/schema_hash"])
        self.assertTrue(result["has_changes"])
        self.assertEqual(result["counts"]["context"], 4)

    def test_aliases_and_old_snapshots_are_not_reinterpreted(self):
        result = diff_configurations({"training": {"learning_rate": .1}, "legacy_field": None},
                                     {"training": {"optimizer": {"lr": .1}}}, kind="resolved")
        self.assertEqual([item["path"] for item in result["changes"]],
                         ["/legacy_field", "/training/learning_rate", "/training/optimizer"])
        self.assertEqual(result["kind"], "resolved")

    def test_input_and_result_objects_do_not_share_mutable_state(self):
        before, after = {"x": [1]}, {"x": [2]}
        sources = {"/x": {"source": "authored", "details": []}}
        original = copy.deepcopy((before, after, sources))
        result = diff_configurations(before, after, after_provenance=sources)
        self.assertEqual((before, after, sources), original)
        result["changes"][0]["after"].append(3)
        result["changes"][0]["after_provenance"]["details"].append("changed")
        self.assertEqual((before, after, sources), original)

    def test_json_type_depth_size_and_pointer_boundaries(self):
        for document in ([], {1: "not-string"}, {"x": float("nan")}, {"x": float("inf")}, {"x": (1, 2)}):
            with self.subTest(document=document), self.assertRaises(ValueError):
                diff_configurations(document, {})
        deep = {}
        for _ in range(34):
            deep = {"x": deep}
        with self.assertRaises(ValueError):
            diff_configurations(deep, {})
        with patch("workbench.configuration.diff.MAX_NODES", 4), self.assertRaises(ValueError):
            diff_configurations({"x": [1, 2, 3]}, {})
        with patch("workbench.configuration.diff.MAX_DOCUMENT_BYTES", 8), self.assertRaises(ValueError):
            diff_configurations({"x": "long data"}, {})
        for pointer in ("training.lr", "/bad~2key", "/bad~"):
            with self.subTest(pointer=pointer), self.assertRaises(ValueError):
                diff_configurations({}, {}, before_provenance={pointer: {}})

    def test_response_limit_rejects_whole_diff_instead_of_silently_truncating(self):
        with patch("workbench.configuration.diff.MAX_DIFF_BYTES", 50), self.assertRaises(ValueError):
            diff_configurations({"x": 1}, {"x": 2})

    def test_wide_provenance_is_indexed_and_does_not_cross_pointer_siblings(self):
        before = {"x" + str(index): index for index in range(1000)}
        sources = {"/" + key: {"source": "default"} for key in before}
        after_sources = {**sources, "/x1": {"source": "authored"}}
        result = diff_configurations(before, before, before_provenance=sources, after_provenance=after_sources)
        self.assertEqual([item["path"] for item in result["changes"]], ["/x1"])
        self.assertEqual(result["counts"]["source_changed"], 1)

    def test_identical_maps_ignore_insertion_order_but_not_values(self):
        result = diff_configurations({"b": [1, 2], "a": False}, {"a": False, "b": [1, 2]})
        self.assertFalse(result["has_changes"])
        self.assertEqual(result["counts"]["total"], 0)
        for kind in ("experiment_comparison", None, [], False):
            with self.subTest(kind=kind), self.assertRaises(ValueError):
                diff_configurations({}, {}, kind=kind)

    def test_import_and_comparison_never_import_resolver_or_read_environment(self):
        program = r'''
import builtins, pathlib, socket, subprocess
original = builtins.__import__
def guarded(name, *args, **kwargs):
    if name == 'src' or name.startswith('src.') or name == 'torch' or name.startswith('torch.'):
        raise AssertionError('Unexpected configuration/runtime import: ' + name)
    return original(name, *args, **kwargs)
def forbidden(*args, **kwargs):
    raise AssertionError('Unexpected runtime access')
builtins.__import__ = guarded
pathlib.Path.read_text = pathlib.Path.read_bytes = socket.socket = subprocess.Popen = forbidden
from workbench.configuration.diff import diff_configurations
result = diff_configurations({'old_unknown_setting': None}, {'old_unknown_setting': False}, kind='resolved')
assert result['changes'][0]['path'] == '/old_unknown_setting'
print('PURE_DIFF_OK')
'''
        result = subprocess.run([sys.executable, "-B", "-c", program], cwd=Path(__file__).resolve().parents[1],
                                capture_output=True, text=True, timeout=10)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stdout.strip(), "PURE_DIFF_OK")


if __name__ == "__main__":
    unittest.main()
