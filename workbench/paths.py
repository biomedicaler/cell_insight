"""Read-only path validation for the local Workbench workspace.

This module performs no I/O writes, creates no directories and imports no model
code. Paths are checked again on each resolution. The returned Path is not a
file handle: a hostile same-user process can still change the filesystem after
validation. Later file operations must recheck immediately before use; this is
not a sandbox against concurrent local filesystem tampering.
"""
from __future__ import annotations

import os
from pathlib import Path, PureWindowsPath
import re
import stat


class PathPolicyError(ValueError):
    """A supplied workspace/resource path is outside the supported contract."""


_DEVICE_NAME = re.compile(r"^(?:CON|PRN|AUX|NUL|CONIN\$|CONOUT\$|CLOCK\$|COM[0-9¹²³]+|LPT[0-9¹²³]+)(?:\.|$)", re.IGNORECASE)
_INVALID_CHARACTERS = set('<>:"|?*')


def _text_path(value: str | os.PathLike[str]) -> str:
    try:
        text = os.fspath(value)
    except TypeError as error:
        raise PathPolicyError("Path must be a string or a Path object") from error
    if not isinstance(text, str) or not text:
        raise PathPolicyError("Path must be a nonempty text value")
    return text


def _validate_component(component: str) -> None:
    if component in ("", ".", ".."):
        raise PathPolicyError("Empty and relative traversal components are forbidden")
    if component.endswith((".", " ")):
        raise PathPolicyError("Trailing dots or spaces are forbidden in path components")
    if any(character in _INVALID_CHARACTERS or ord(character) < 32 for character in component):
        raise PathPolicyError("Path contains a reserved character or alternate data stream")
    if _DEVICE_NAME.match(component):
        raise PathPolicyError("Windows device names are forbidden in workspace paths")


def _is_reparse(path: Path) -> bool:
    try:
        attributes = path.lstat()
    except FileNotFoundError:
        return False
    return stat.S_ISLNK(attributes.st_mode) or bool(
        getattr(attributes, "st_file_attributes", 0) & getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0x400)
    )


def _reject_reparse_ancestors(path: Path) -> None:
    # lstat checks the link itself, including dangling symlinks/junctions.
    for part in (*reversed(path.parents), path):
        if _is_reparse(part):
            raise PathPolicyError("Symlink or junction traversal is forbidden for this path")


def _canonical(path: Path, *, must_exist: bool = False) -> Path:
    try:
        resolved = path.resolve(strict=must_exist)
        # Windows realpath can return an extended local-drive spelling when a
        # concurrently created/deleted SQLite sidecar changes during resolution.
        # Normalize only the OS-generated local-drive result, after raw input
        # validation; never accept caller-supplied device paths or strip UNC.
        text = str(resolved)
        if os.name == "nt" and text.startswith("\\\\?\\") and re.match(r"^[A-Za-z]:\\", text[4:]):
            resolved = Path(text[4:])
        return resolved
    except (OSError, RuntimeError) as error:
        raise PathPolicyError("Path cannot be resolved under the workspace policy") from error


class WorkspacePaths:
    """An explicit local absolute workspace plus controlled relative resources.

    The root may not yet exist, but neither construction nor resolution creates
    it. Root symlinks/junctions and UNC/device roots are rejected. Reads may use
    links that resolve inside this fixed canonical root; writes reject all
    reparse traversal, even when the link currently resolves inside the root.
    """

    def __init__(self, root: str | os.PathLike[str]):
        text = _text_path(root)
        windows = PureWindowsPath(text)
        if text.startswith(("\\\\", "//")) or windows.drive.startswith("\\\\"):
            raise PathPolicyError("Workspace must be on a local filesystem, not a UNC/device path")
        candidate = Path(text)
        if not candidate.is_absolute():
            raise PathPolicyError("Workspace root must be an explicit absolute path")
        # Validate before resolve so '..' and Windows normalization aliases do
        # not silently become a different configured root.
        parts = candidate.parts[1:] if candidate.anchor else candidate.parts
        for component in parts:
            _validate_component(component)
        try:
            _reject_reparse_ancestors(candidate)
            canonical = _canonical(candidate)
            if canonical.exists() and not canonical.is_dir():
                raise PathPolicyError("Workspace root must be a directory")
        except OSError as error:
            raise PathPolicyError("Workspace root cannot be inspected") from error
        self._root = canonical

    @property
    def root(self) -> Path:
        return self._root

    def resolve(
        self,
        relative: str | os.PathLike[str],
        *,
        must_exist: bool = False,
        for_write: bool = False,
    ) -> Path:
        """Resolve a resource without allowing absolute or escaping paths.

        Both slash styles are separators, independent of the test platform.
        This is a server-side primitive, not an arbitrary path HTTP endpoint.
        """
        text = _text_path(relative)
        windows = PureWindowsPath(text)
        if text.startswith(("/", "\\")) or windows.drive or windows.root:
            raise PathPolicyError("Resource paths must be relative to the workspace")
        components = re.split(r"[\\/]", text)
        for component in components:
            _validate_component(component)
        candidate = self.root.joinpath(*components)
        try:
            if for_write:
                _reject_reparse_ancestors(candidate)
                # Every component is already relative/validated, the root is
                # canonical, and all ancestors/leaf reject reparse points. Use
                # this intended pathname, not a handle-derived spelling of a
                # leaf being replaced/deleted (e.g. SQLite WAL or heartbeat).
                # Windows may otherwise return C:\$Extend\$Deleted\... while
                # deletion races GetFinalPathNameByHandle. No link is followed.
                if must_exist and not candidate.exists():
                    raise PathPolicyError("Resource must exist")
                resolved = candidate
            else:
                resolved = _canonical(candidate, must_exist=must_exist)
            # Path.relative_to compares actual components; it is not a string
            # prefix test (workspace-sibling is not inside workspace).
            resolved.relative_to(self.root)
        except ValueError as error:
            if isinstance(error, PathPolicyError):
                raise
            raise PathPolicyError("Resource resolves outside the workspace") from error
        except OSError as error:
            raise PathPolicyError("Resource cannot be inspected") from error
        return resolved

    def require_directory(self, relative: str | os.PathLike[str]) -> Path:
        resolved = self.resolve(relative, must_exist=True)
        if not resolved.is_dir():
            raise PathPolicyError("Resource must be an existing directory")
        return resolved
