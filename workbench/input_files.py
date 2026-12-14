"""Bounded local input observations; no deserialization of weights or images."""
import hashlib
import json
import os
from pathlib import Path, PureWindowsPath
import stat

from .paths import WorkspacePaths


def digest(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True,
        separators=(",", ":"), allow_nan=False).encode("utf-8")).hexdigest()


def local_path(value, base=None):
    if not isinstance(value, (str, Path)) or not str(value):
        raise ValueError("A local path is required")
    text = str(value)
    win = PureWindowsPath(text)
    if text.startswith(("\\\\", "//")) or (win.drive and not win.root) or (win.root and not win.drive and os.name == "nt"):
        raise ValueError("UNC, device and drive-relative paths are unsupported")
    path = Path(text)
    if not path.is_absolute():
        if base is None:
            raise ValueError("An absolute path is required")
        path = Path(base) / path
    # Normalize ordinary '..' before checking every resulting ancestor. This
    # matches Pipeline relative-path meaning, but never follows junctions.
    path = Path(os.path.abspath(path))
    if path == Path(path.anchor):
        return WorkspacePaths(path).root
    return WorkspacePaths(path.parent).resolve(path.name, for_write=True)


def identity(st):
    return [st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns]


def read_file(value, *, limit, retain=False):
    path = local_path(value)
    before = path.stat()
    if not stat.S_ISREG(before.st_mode) or before.st_size > limit:
        raise ValueError("Input must be a bounded regular file")
    sha = hashlib.sha256()
    chunks = []
    total = 0
    with path.open("rb") as handle:
        if identity(os.fstat(handle.fileno())) != identity(before):
            raise ValueError("Input changed while opening")
        while block := handle.read(min(1024 * 1024, limit - total + 1)):
            total += len(block)
            if total > limit:
                raise ValueError("Input exceeded its byte budget")
            sha.update(block)
            if retain:
                chunks.append(block)
        if identity(os.fstat(handle.fileno())) != identity(before):
            raise ValueError("Input changed while reading")
    if identity(local_path(path).stat()) != identity(before):
        raise ValueError("Input changed after reading")
    return {"path": str(path), "size_bytes": total, "sha256": sha.hexdigest()}, b"".join(chunks)


def observe_sample(value, base):
    path = local_path(value, base)
    before = path.stat()
    if not stat.S_ISREG(before.st_mode):
        raise ValueError("Sample is not a regular file")
    with path.open("rb") as handle:
        handle.read(1)  # Check readability, not an image/flow decoder.
        if identity(os.fstat(handle.fileno())) != identity(before):
            raise ValueError("Sample changed while opening")
    return {"path": str(path), "identity": identity(before)}
