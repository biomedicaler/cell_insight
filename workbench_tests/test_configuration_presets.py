"""P1-07 immutable preset publication using temporary local files only."""
from __future__ import annotations

import copy
import hashlib
import json
import os
from pathlib import Path
import stat
import subprocess
import tempfile
import unittest
from unittest.mock import patch
from uuid import UUID, uuid4

import yaml

from src.utils.config import ConfigLoader, resolve_config
from workbench.configuration.presets import (MAX_YAML_BYTES, PresetConflict, PresetCorrupt,
    PresetNotFound, PresetStore, PresetValidationError)
from workbench.paths import PathPolicyError


class SimulatedCrash(BaseException):
    pass


class ConfigurationPresetTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(prefix="cellinsight presets ")
        self.base = Path(self.temporary.name).resolve()
        self.workspace = self.base / "工作区 with spaces"
        self.store = PresetStore(self.workspace)
        self.links = []

    def tearDown(self):
        for link in self.links:
            self.assertTrue(link.absolute().is_relative_to(self.base))
            if os.path.lexists(link):
                metadata = link.lstat()
                self.assertTrue(stat.S_ISLNK(metadata.st_mode) or getattr(metadata, "st_file_attributes", 0) & 0x400)
                if os.name == "nt" and not link.is_symlink():
                    os.rmdir(link)
                else:
                    link.unlink()
        self.assertEqual(self.base, Path(self.temporary.name).resolve())
        self.temporary.cleanup()

    def save(self, store=None, **changes):
        values = {"name": "训练模板 中文", "description": "说明\n第二行", "model_name": "unet", "mode": "train",
                  "authored": {"device": None, "csv": {"csv_path": "data/train.csv"},
                      "training": {"batch_size": 2, "use_amp": False, "num_workers": 0},
                      "wandb": {"tags": []}}, "schema_hash": "a" * 64, "pipeline_revision": "b" * 64}
        values.update(changes)
        return (store or self.store).save(**values)

    def directory(self, metadata):
        return self.workspace / "presets" / metadata["id"]

    def files(self, metadata):
        return {path.name: path.read_bytes() for path in self.directory(metadata).iterdir()}

    def rewrite_metadata(self, saved, **changes):
        path = self.directory(saved) / "metadata.json"
        data = json.loads(path.read_text(encoding="utf-8"))
        data.update(changes)
        path.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")

    def test_construct_and_reads_do_not_create_workspace(self):
        self.assertFalse(self.workspace.exists())
        self.assertEqual(self.store.list()["items"], [])
        with self.assertRaises(PresetNotFound):
            self.store.get(str(uuid4()))
        self.assertFalse(self.workspace.exists())

    def test_yaml_roundtrip_preserves_authored_values_and_metadata_is_separate(self):
        saved = self.save()
        loaded = self.store.get(saved["id"])
        self.assertEqual(loaded["metadata"], saved)
        content = yaml.load(loaded["yaml_text"], Loader=ConfigLoader)
        self.assertEqual(content, loaded["authored"])
        self.assertIsNone(content["device"])
        self.assertFalse(content["training"]["use_amp"])
        self.assertEqual(content["training"]["num_workers"], 0)
        self.assertEqual(content["wandb"]["tags"], [])
        self.assertNotIn("schema_hash", content)
        self.assertNotIn("preset_id", content)
        self.assertEqual(set(self.files(saved)), {"metadata.json", "v1.yaml"})
        self.assertEqual(saved["yaml_sha256"], hashlib.sha256(loaded["yaml_text"].encode("utf-8")).hexdigest())
        original = copy.deepcopy(content)
        # Explicit CPU confines this comparison to configuration resolution.
        actual = resolve_config("unet", content, overrides={"device": "cpu"}, mode="train")
        expected = resolve_config("unet", yaml.load(loaded["yaml_text"], Loader=ConfigLoader),
                                  overrides={"device": "cpu"}, mode="train")
        self.assertEqual(actual, expected)
        self.assertEqual(content, original)

    def test_save_copy_preserves_previous_bytes_and_records_source(self):
        first = self.save()
        original = self.files(first)
        authored = self.store.get(first["id"])["authored"]
        authored["training"]["batch_size"] = 9
        second = self.save(name="修改后的副本", authored=authored, source_preset_id=first["id"])
        self.assertNotEqual(first["id"], second["id"])
        self.assertEqual(second["source_preset_id"], first["id"])
        self.assertEqual(first["version"], 1)
        self.assertEqual(second["version"], 1)
        self.assertEqual(self.files(first), original)
        self.assertEqual(self.store.get(second["id"])["authored"]["training"]["batch_size"], 9)
        self.assertEqual(len(self.store.list()["items"]), 2)

    def test_preset_is_one_yaml_layer_and_does_not_persist_resolved_defaults(self):
        authored = {"device": None, "training": {"batch_size": 7}}
        saved = self.save(authored=authored, mode="api")
        loaded = self.store.get(saved["id"])["authored"]
        result = resolve_config("unet", loaded, overrides={"device": "cpu", "training.batch_size": 3})
        self.assertEqual(result["training"]["batch_size"], 3)
        self.assertEqual(result["training"]["epochs"], 100)
        self.assertEqual(loaded, authored)
        self.assertNotIn("experiment", loaded)
        self.assertIsNone(loaded["device"])

    def test_failure_before_publish_preserves_existing_copy_and_removes_own_stage(self):
        first = self.save()
        original = self.files(first)
        for stage in ("after_yaml", "after_metadata", "before_publish"):
            def fault(current, _):
                if current == stage:
                    raise OSError("intentional storage failure")
            with self.subTest(stage=stage), self.assertRaises(OSError):
                self.save(store=PresetStore(self.workspace, fault_hook=fault))
            self.assertEqual(self.files(first), original)
            self.assertEqual([entry["id"] for entry in self.store.list()["items"]], [first["id"]])
            self.assertEqual(len(list((self.workspace / "presets").iterdir())), 1)

    def test_process_crash_stage_is_invisible_and_prior_preset_remains_readable(self):
        first = self.save()
        def fault(stage, _):
            if stage == "after_yaml":
                raise SimulatedCrash()
        with self.assertRaises(SimulatedCrash):
            self.save(store=PresetStore(self.workspace, fault_hook=fault))
        self.assertEqual([entry["id"] for entry in self.store.list()["items"]], [first["id"]])
        pending = list((self.workspace / "presets").glob(".pending-*"))
        self.assertEqual(len(pending), 1)
        self.assertEqual(set(path.name for path in pending[0].iterdir()), {"v1.yaml"})
        with self.assertRaises(PresetValidationError):
            self.store.get(pending[0].name)

    def test_failure_after_publish_leaves_a_complete_new_copy(self):
        first = self.save()
        def fault(stage, _):
            if stage == "after_publish":
                raise OSError("response lost after publication")
        with self.assertRaises(OSError):
            self.save(store=PresetStore(self.workspace, fault_hook=fault), source_preset_id=first["id"])
        self.assertEqual(len(self.store.list()["items"]), 2)
        for item in self.store.list()["items"]:
            self.assertIn("training", self.store.get(item["id"])["authored"])

    def test_identity_collision_never_overwrites_existing_files(self):
        first = self.save()
        original = self.files(first)
        with patch("workbench.configuration.presets.uuid4", return_value=UUID(first["id"])), self.assertRaises(PresetConflict):
            self.save(name="cannot replace")
        self.assertEqual(self.files(first), original)
        self.assertEqual(len(self.store.list()["items"]), 1)

    def test_invalid_requests_and_missing_source_do_not_create_directories(self):
        for changes in ({"name": "  "}, {"name": "bad\nname"}, {"name": "x" * 129},
                        {"description": "x" * 2049}, {"model_name": "unknown"}, {"mode": "unknown"},
                        {"schema_hash": "bad"}, {"pipeline_revision": " "},
                        {"source_preset_id": "../external"}, {"authored": []},
                        {"authored": {"value": float("nan")}}, {"authored": {1: "key"}},
                        {"authored": {"text": "x" * MAX_YAML_BYTES}}):
            with self.subTest(changes=tuple(changes)), self.assertRaises(PresetValidationError):
                self.save(**changes)
            self.assertFalse(self.workspace.exists())
        with self.assertRaises(PresetNotFound):
            self.save(source_preset_id=str(uuid4()))
        self.assertFalse(self.workspace.exists())

    def test_noncanonical_ids_and_arbitrary_paths_are_rejected(self):
        for value in ("../outside", "C:\\outside", "bad", "", str(uuid4()).upper(), None):
            with self.subTest(value=value), self.assertRaises(PresetValidationError):
                self.store.get(value)
        self.assertFalse(self.workspace.exists())

    def test_list_is_bounded_stable_and_does_not_silently_omit_published_corruption(self):
        saved = [self.save() for _ in range(3)]
        ordered = sorted(item["id"] for item in saved)
        first = self.store.list(limit=2)
        second = self.store.list(limit=2, offset=2)
        self.assertEqual([item["id"] for item in first["items"] + second["items"]], ordered)
        self.assertTrue(first["has_more"])
        self.assertFalse(second["has_more"])
        for values in ({"limit": 0}, {"limit": 501}, {"limit": True}, {"offset": -1}):
            with self.assertRaises(PresetValidationError):
                self.store.list(**values)
        (self.directory(saved[0]) / "metadata.json").unlink()
        with self.assertRaises(PresetCorrupt):
            self.store.list()

    def test_checksum_and_identity_metadata_are_verified_on_read(self):
        saved = self.save()
        path = self.directory(saved) / "v1.yaml"
        original = path.read_bytes()
        path.write_bytes(original + b"# changed\n")
        with self.assertRaises(PresetCorrupt):
            self.store.get(saved["id"])
        path.write_bytes(original)
        for changes in ({"authored_digest": "0" * 64}, {"id": str(uuid4())},
                        {"schema_version": True}, {"schema_version": 9},
                        {"source_preset_id": saved["id"]}, {"version": 2}):
            metadata_path = self.directory(saved) / "metadata.json"
            metadata_path.write_text(json.dumps(saved), encoding="utf-8")
            self.rewrite_metadata(saved, **changes)
            with self.subTest(changes=changes), self.assertRaises(PresetCorrupt):
                self.store.get(saved["id"])

    def test_valid_hash_does_not_bypass_duplicate_yaml_or_metadata_keys(self):
        saved = self.save()
        malformed = b"seed: 1\nseed: 2\n"
        (self.directory(saved) / "v1.yaml").write_bytes(malformed)
        self.rewrite_metadata(saved, yaml_sha256=hashlib.sha256(malformed).hexdigest(), yaml_bytes=len(malformed))
        with self.assertRaises(PresetCorrupt):
            self.store.get(saved["id"])
        (self.directory(saved) / "metadata.json").write_text('{"schema_version":1,"schema_version":1}', encoding="utf-8")
        with self.assertRaises(PresetCorrupt):
            self.store.get(saved["id"])

    def test_missing_and_oversized_published_files_are_corruption(self):
        saved = self.save()
        path = self.directory(saved) / "v1.yaml"
        path.write_bytes(b"x" * (MAX_YAML_BYTES + 1))
        with self.assertRaises(PresetCorrupt):
            self.store.get(saved["id"])
        path.unlink()
        with self.assertRaises(PresetCorrupt):
            self.store.get(saved["id"])

    def test_recursive_or_expanding_alias_graph_is_bounded_before_json_projection(self):
        cyclic = {}
        cyclic["loop"] = cyclic
        with self.assertRaises(PresetValidationError):
            self.save(authored=cyclic)
        self.assertFalse(self.workspace.exists())
        saved = self.save()
        text = "a0: &a0 [0, 0]\n" + "".join(f"a{i}: &a{i} [*a{i-1}, *a{i-1}]\n" for i in range(1, 19))
        content = text.encode("utf-8")
        (self.directory(saved) / "v1.yaml").write_bytes(content)
        self.rewrite_metadata(saved, yaml_sha256=hashlib.sha256(content).hexdigest(), yaml_bytes=len(content))
        with self.assertRaises(PresetCorrupt):
            self.store.get(saved["id"])

    def test_junction_cannot_redirect_preset_reads_or_saves(self):
        self.workspace.mkdir()
        external = self.base / "external"
        external.mkdir()
        sentinel = external / "keep.txt"
        sentinel.write_text("external remains unchanged", encoding="utf-8")
        link = self.workspace / "presets"
        if os.name == "nt":
            result = subprocess.run([str(Path(os.environ["SystemRoot"]) / "System32/cmd.exe"),
                                    "/d", "/c", "mklink", "/J", str(link), str(external)],
                                    capture_output=True, check=False, creationflags=subprocess.CREATE_NO_WINDOW)
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        else:
            link.symlink_to(external, target_is_directory=True)
        self.links.append(link)
        for operation in (lambda: self.store.list(), lambda: self.store.get(str(uuid4())), self.save):
            with self.assertRaises(PathPolicyError):
                operation()
        self.assertEqual(sentinel.read_text(encoding="utf-8"), "external remains unchanged")
        self.assertEqual([item.name for item in external.iterdir()], ["keep.txt"])


if __name__ == "__main__":
    unittest.main()
