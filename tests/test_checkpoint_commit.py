"""P1-10 CPU serialization tests; no model training or network."""
import json
import os
from pathlib import Path
import shutil
import tempfile
import threading
import unittest
from unittest.mock import patch

import torch

from src.training.checkpoint_manager import CheckpointManager
from src.training.checkpoint_bundle import file_info, resolve_checkpoint, verify_bundle
from src.utils.run_record import write_record


class AdapterFixture(torch.nn.Linear):
    def __init__(self):
        super().__init__(2, 1)
        self.loaded = None

    def save_pretrained(self, directory):
        path = Path(directory)
        path.mkdir()
        (path / "adapter_config.json").write_text("{}", encoding="utf-8")
        (path / "adapter_model.bin").write_bytes(b"fixture adapter; not PEFT compatibility evidence")

    def load_adapter(self, path, adapter_name):
        self.loaded = Path(path)


class CheckpointCommitTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory(prefix="ci checkpoint ")
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.manager = CheckpointManager({"save_dir": str(self.root / "checkpoints"), "max_checkpoints": 1})
        self.model = torch.nn.Linear(2, 1)
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=.003)

    def save(self, epoch=0, best=False, extra=None):
        return Path(self.manager.save_checkpoint(self.model, self.optimizer, None, epoch, {"loss": 1.}, best, extra))

    def test_alias_version_and_relocation_load_without_original_path(self):
        alias = self.save(best=True, extra={"training_state": {"best_checkpoint_path": None}})
        data = torch.load(alias, weights_only=True)
        entry = resolve_checkpoint(alias, data)
        self.assertEqual(alias.name, "best_model.pth")
        self.assertNotEqual(entry, alias)
        target = self.root / "relocated"
        shutil.copytree(entry.parent, target)
        before = {key: value.clone() for key, value in self.model.state_dict().items()}
        with torch.no_grad():
            self.model.weight.add_(10)
        loaded = self.manager.load_checkpoint(target / alias.name, self.model, self.optimizer)
        for name, value in before.items():
            self.assertTrue(torch.equal(self.model.state_dict()[name], value))
        self.assertEqual(loaded["additional_info"]["training_state"]["best_checkpoint_path"], str(target / alias.name))

    def test_disk_full_preserves_prior_best_and_does_not_publish_new_commit(self):
        alias = self.save(best=True)
        before = alias.read_bytes(), self.manager.last_commit.copy()
        def fail(value, stream):
            stream.write(b"partial")
            raise OSError("disk full")
        with patch("src.training.checkpoint_manager.torch.save", side_effect=fail):
            with self.assertRaisesRegex(OSError, "disk full"):
                self.save(epoch=1, best=True)
        self.assertEqual(alias.read_bytes(), before[0])
        self.assertEqual(self.manager.last_commit, before[1])
        verify_bundle(before[1]["manifest_path"])

    def test_alias_replace_failure_does_not_claim_save_success(self):
        alias = self.save(best=True)
        original = alias.read_bytes()
        replace = os.replace
        def fail(source, target):
            if Path(target) == alias:
                raise PermissionError("reader sharing denial")
            return replace(source, target)
        with patch("src.utils.atomic_files.os.replace", side_effect=fail):
            with self.assertRaises(PermissionError):
                self.save(1, best=True)
        self.assertEqual(alias.read_bytes(), original)

    def test_reader_observes_old_then_new_complete_best(self):
        alias = self.save(best=True)
        old = alias.read_bytes()
        entered, proceed = threading.Event(), threading.Event()
        save = torch.save
        errors = []
        def delayed(value, stream):
            save(value, stream)
            entered.set()
            if not proceed.wait(5):
                raise TimeoutError()
        def run():
            try:
                self.save(1, best=True)
            except BaseException as error:
                errors.append(error)
        with patch("src.training.checkpoint_manager.torch.save", side_effect=delayed):
            thread = threading.Thread(target=run)
            thread.start()
            try:
                self.assertTrue(entered.wait(5))
                self.assertEqual(alias.read_bytes(), old)
                self.assertEqual(torch.load(alias, weights_only=True)["epoch"], 0)
            finally:
                proceed.set()
                thread.join(5)
        self.assertFalse(thread.is_alive())
        self.assertEqual(errors, [])
        self.assertEqual(torch.load(alias, weights_only=True)["epoch"], 1)

    def test_periodic_embeds_best_version_not_later_mutable_alias(self):
        best = self.save(best=True, extra={"training_state": {"best_checkpoint_path": None}})
        best_bytes = best.read_bytes()
        best_entry = resolve_checkpoint(best, torch.load(best, weights_only=True))
        (best_entry.parent / "unlisted.bin").write_bytes(b"must not be copied into a dependent checkpoint")
        periodic = self.save(1, extra={"training_state": {"best_checkpoint_path": str(best)}})
        data = torch.load(periodic, weights_only=True)
        entry = resolve_checkpoint(periodic, data)
        self.assertFalse((entry.parent / "best" / "unlisted.bin").exists())
        self.save(2, best=True, extra={"training_state": {"best_checkpoint_path": str(best)}})
        self.assertNotEqual(best.read_bytes(), best_bytes)
        self.assertEqual((entry.parent / "best" / "best_model.pth").read_bytes(), best_bytes)
        relocated = self.root / "pin"
        shutil.copytree(entry.parent, relocated)
        loaded = self.manager.load_checkpoint(relocated / periodic.name, self.model)
        self.assertEqual(Path(loaded["additional_info"]["training_state"]["best_checkpoint_path"]).read_bytes(), best_bytes)

    def test_periodic_alias_cleanup_preserves_versions_and_best_lookup(self):
        best = self.save(best=True)
        old = self.save(0)
        original_commit = self.manager.last_commit["manifest_path"]
        new = self.save(1)
        self.assertFalse(old.exists())
        self.assertEqual(self.manager.find_best_checkpoint(), str(best))
        self.assertEqual(self.manager.find_latest_checkpoint(), str(new))
        verify_bundle(original_commit)

    def test_corrupt_or_missing_manifest_member_refuses_loading(self):
        alias = self.save()
        entry = resolve_checkpoint(alias, torch.load(alias, weights_only=True))
        entry.write_bytes(b"corrupt")
        with self.assertRaises(ValueError):
            self.manager.load_checkpoint(alias, self.model)
        entry.unlink()
        with self.assertRaises(FileNotFoundError):
            self.manager.load_checkpoint(alias, self.model)

    def test_legacy_plain_checkpoint_still_loads(self):
        path = self.root / "legacy.pth"
        torch.save({"model_state_dict": self.model.state_dict(), "epoch": 3}, path)
        self.assertEqual(self.manager.load_checkpoint(path, self.model)["epoch"], 3)

    def test_lora_bundle_contains_base_and_adapter_and_is_unverified(self):
        self.model = AdapterFixture()
        self.optimizer = torch.optim.SGD(self.model.parameters(), lr=.01)
        with patch("src.training.checkpoint_manager.is_peft_model", return_value=True):
            alias = self.save(best=True)
            manifest = verify_bundle(self.manager.last_commit["manifest_path"])
            self.assertEqual(manifest["runtime_compatibility"], "UNVERIFIED")
            self.manager.load_checkpoint(alias, self.model)
            self.assertTrue(self.model.loaded.is_dir())
        Path(self.manager.last_commit["manifest_path"]).parent.joinpath("base_state.pth").unlink()
        with self.assertRaises(FileNotFoundError):
            self.manager.load_checkpoint(alias, self.model)

    def test_lora_save_failure_or_missing_adapter_never_falls_back(self):
        self.model = AdapterFixture()
        with patch("src.training.checkpoint_manager.is_peft_model", return_value=True):
            with patch.object(self.model, "save_pretrained", side_effect=OSError("adapter disk full")):
                with self.assertRaises(OSError):
                    self.save(best=True)
            with patch.object(self.model, "save_pretrained", return_value=None):
                with self.assertRaisesRegex(ValueError, "adapter or base"):
                    self.save(best=True)
        self.assertFalse((self.manager.save_dir / "best_model.pth").exists())
        self.assertFalse(hasattr(self.manager, "last_commit"))

    def test_atomic_run_record_preserves_old_json_on_replace_failure(self):
        write_record(self.root, "run.json", {"status": "created"})
        with patch("src.utils.atomic_files.os.replace", side_effect=OSError("disk error")):
            with self.assertRaises(OSError):
                write_record(self.root, "run.json", {"status": "completed"})
        self.assertEqual(json.loads((self.root / "run.json").read_text()), {"status": "created"})


if __name__ == "__main__":
    unittest.main()
