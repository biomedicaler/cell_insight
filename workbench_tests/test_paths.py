"""Workspace boundaries using temporary files and real Windows junctions."""
from __future__ import annotations

import os
from pathlib import Path
import stat
import subprocess
import tempfile
import unittest
from unittest.mock import patch

from workbench.paths import PathPolicyError, WorkspacePaths


class WorkspacePathsTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(prefix="cellinsight paths ")
        self.base = Path(self.temporary.name).resolve()
        self.workspace = self.base / "工作区 with spaces"
        self.workspace.mkdir()
        self.external = self.base / "external data"
        self.external.mkdir()
        self.sentinel = self.external / "keep.txt"
        self.sentinel.write_text("external data stays unchanged", encoding="utf-8")
        self.links = []
        self.paths = WorkspacePaths(self.workspace)

    def tearDown(self):
        # Remove only each link object before TemporaryDirectory recursively
        # cleans its own verified root; never recurse through a junction.
        for link in reversed(self.links):
            self.assertTrue(link.absolute().is_relative_to(self.base))
            if os.path.lexists(link):
                metadata = link.lstat()
                is_reparse = stat.S_ISLNK(metadata.st_mode) or bool(
                    getattr(metadata, "st_file_attributes", 0) & 0x400
                )
                self.assertTrue(is_reparse)
                if os.name == "nt" and not link.is_symlink():
                    os.rmdir(link)
                else:
                    link.unlink()
        self.assertEqual(self.sentinel.read_text(encoding="utf-8"), "external data stays unchanged")
        self.assertEqual(self.base, Path(self.temporary.name).resolve())
        self.temporary.cleanup()

    def make_directory_link(self, name, target):
        link = self.workspace / name
        if os.name == "nt":
            command = [str(Path(os.environ["SystemRoot"]) / "System32/cmd.exe"), "/d", "/c", "mklink", "/J", str(link), str(target)]
            result = subprocess.run(command, capture_output=True, check=False)
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        else:
            link.symlink_to(target, target_is_directory=True)
        self.links.append(link)
        return link

    def test_absolute_workspace_and_chinese_spaces_are_preserved(self):
        self.assertEqual(self.paths.root, self.workspace.resolve())
        expected = self.workspace / "tasks" / "训练 任务" / "result.json"
        self.assertEqual(self.paths.resolve("tasks/训练 任务/result.json", for_write=True), expected)
        self.assertFalse((self.workspace / "tasks").exists())

    @unittest.skipUnless(os.name == "nt", "Windows realpath spelling")
    def test_os_extended_local_drive_spelling_preserves_containment(self):
        sidecar = self.workspace / "workbench.sqlite3-wal"
        with patch("workbench.paths.Path.resolve", return_value=Path("\\\\?\\" + str(sidecar))):
            self.assertEqual(self.paths.resolve(sidecar.name), sidecar)
        with patch("workbench.paths.Path.resolve", return_value=Path("\\\\?\\UNC\\server\\share\\x")):
            with self.assertRaises(PathPolicyError):
                self.paths.resolve(sidecar.name)
        with self.assertRaises(PathPolicyError):
            WorkspacePaths("\\\\?\\" + str(self.workspace))

    def test_write_path_does_not_follow_replaced_leaf_to_deleted_name(self):
        # Reparse rejection still runs; only redundant final-handle resolution
        # is avoided for the verified local write target.
        with patch("workbench.paths.Path.resolve", side_effect=AssertionError("Do not resolve a transient write leaf")):
            self.assertEqual(self.paths.resolve("workbench.sqlite3-wal", for_write=True),
                             self.workspace / "workbench.sqlite3-wal")
            with self.assertRaises(PathPolicyError):
                self.paths.resolve("absent", for_write=True, must_exist=True)

    def test_root_validation_does_not_create_missing_directories(self):
        nonexistent = self.base / "new workspace" / "nested"
        configured = WorkspacePaths(nonexistent)
        self.assertEqual(configured.root, nonexistent)
        self.assertFalse(nonexistent.parent.exists())

    def test_root_rejects_relative_unc_and_file(self):
        for root in ("relative", "C:relative", "\\\\server\\share\\workspace", "\\\\?\\C:\\workspace", self.sentinel):
            with self.subTest(root=root), self.assertRaises(PathPolicyError):
                WorkspacePaths(root)

    def test_root_rejects_parent_traversal(self):
        with self.assertRaises(PathPolicyError):
            WorkspacePaths(str(self.workspace / ".." / "other"))

    def test_absolute_drive_unc_and_device_resource_injection(self):
        for resource in (str(self.sentinel), "/tmp/file", "\\rooted", "C:other", "C:\\other", "\\\\server\\share\\x", "\\\\?\\C:\\x", "\\\\.\\NUL"):
            with self.subTest(resource=resource), self.assertRaises(PathPolicyError):
                self.paths.resolve(resource)

    def test_parent_and_empty_component_traversal_rejected(self):
        for resource in ("../external data/keep.txt", "tasks/../../keep.txt", "tasks\\..\\keep.txt", "tasks/./file", "tasks//file", "", "."):
            with self.subTest(resource=resource), self.assertRaises(PathPolicyError):
                self.paths.resolve(resource)

    def test_windows_normalization_devices_and_ads_rejected(self):
        for resource in ("NUL", "con.txt", "tasks/COM1.json", "tasks/LPT¹.log", "file:stream", "tasks/name. ", "tasks/name.", "tasks/name ", "tasks/a?b", "tasks/a*b", "tasks/zero\x00byte", "tasks/new\nline"):
            with self.subTest(resource=resource), self.assertRaises(PathPolicyError):
                self.paths.resolve(resource)

    def test_existing_file_and_directory_requirements(self):
        folder = self.workspace / "schemas"
        folder.mkdir()
        file = folder / "protocol.json"
        file.write_text("{}", encoding="utf-8")
        self.assertEqual(self.paths.resolve("schemas\\protocol.json", must_exist=True), file)
        self.assertEqual(self.paths.require_directory("schemas"), folder)
        with self.assertRaises(PathPolicyError):
            self.paths.require_directory("schemas/protocol.json")
        with self.assertRaises(PathPolicyError):
            self.paths.resolve("schemas/missing.json", must_exist=True)

    def test_external_junction_read_and_write_are_rejected(self):
        self.make_directory_link("outside link", self.external)
        with self.assertRaises(PathPolicyError):
            self.paths.resolve("outside link/keep.txt", must_exist=True)
        with self.assertRaises(PathPolicyError):
            self.paths.resolve("outside link/new.txt", for_write=True)
        self.assertFalse((self.external / "new.txt").exists())

    def test_same_prefix_sibling_is_not_contained(self):
        sibling = self.base / (self.workspace.name + " sibling")
        sibling.mkdir()
        (sibling / "private.txt").write_text("outside", encoding="utf-8")
        self.make_directory_link("prefix link", sibling)
        with self.assertRaises(PathPolicyError):
            self.paths.resolve("prefix link/private.txt", must_exist=True)

    def test_internal_junction_read_allowed_but_output_rejected(self):
        target = self.workspace / "actual data"
        target.mkdir()
        (target / "item.txt").write_text("inside", encoding="utf-8")
        self.make_directory_link("inside link", target)
        self.assertEqual(self.paths.resolve("inside link/item.txt", must_exist=True), target / "item.txt")
        with self.assertRaises(PathPolicyError):
            self.paths.resolve("inside link/output.json", for_write=True)

    def test_root_may_not_be_a_junction(self):
        link = self.make_directory_link("root link", self.external)
        with self.assertRaises(PathPolicyError):
            WorkspacePaths(link)

    def test_later_link_creation_is_checked_on_every_resolution(self):
        self.assertEqual(self.paths.resolve("late link/output.json", for_write=True), self.workspace / "late link/output.json")
        self.make_directory_link("late link", self.external)
        with self.assertRaises(PathPolicyError):
            self.paths.resolve("late link/output.json", for_write=True)


if __name__ == "__main__":
    unittest.main()
