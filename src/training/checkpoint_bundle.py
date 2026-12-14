"""Immutable local bundle format shared with the CPU asset preparer.

No torch import. COMMITTED means every manifest member has verified bytes, not
that its architecture or training-state compatibility has been runtime tested.
"""
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import re
import stat

from ..utils.atomic_files import atomic_bytes
from ..utils.local_paths import io_path, plain_path

FORMAT = "cell-insight-bundle-v1"
MAX_BYTES = 32 * 1024**3
MAX_FILES = 256


def encoded(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False, separators=(",", ":")).encode("utf-8")


def safe_path(root, relative):
    if not isinstance(relative, str):
        raise ValueError("Invalid bundle member path")
    parts = PurePosixPath(relative).parts
    if (not isinstance(relative, str) or not parts or relative != "/".join(parts)
            or any(part in {".", ".."} or part.endswith((".", " ")) or re.search(r'[\\<>:"|?*\x00-\x1f]', part)
                   or re.match(r"^(CON|PRN|AUX|NUL|CONIN\$|CONOUT\$|COM[0-9¹²³]|LPT[0-9¹²³])(?:\.|$)", part, re.I)
                   for part in parts) or PurePosixPath(relative).is_absolute()):
        raise ValueError("Invalid bundle member path")
    root = plain_path(Path(root).absolute())
    target = root.joinpath(*parts)
    for path in (*reversed(target.parents), target):
        try:
            info = io_path(path).lstat()
        except FileNotFoundError:
            continue
        if stat.S_ISLNK(info.st_mode) or getattr(info, "st_file_attributes", 0) & 0x400:
            raise ValueError("Bundle links/junctions are unsupported")
    plain_path(target.resolve()).relative_to(plain_path(root.resolve()))
    return io_path(target)


def signature(info):
    return info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns


def file_info(path, *, copy_to=None, tick=None, limit=MAX_BYTES):
    path = Path(path)
    path = safe_path(path.parent, path.name)
    sha, total = hashlib.sha256(), 0
    with path.open("rb") as source:
        before = os.fstat(source.fileno())
        if not stat.S_ISREG(before.st_mode) or before.st_size > limit:
            raise ValueError("Invalid or oversized bundle member")
        while block := source.read(1024 * 1024):
            total += len(block)
            if total > limit:
                raise ValueError("Bundle member grew beyond limit")
            sha.update(block)
            if copy_to is not None:
                copy_to.write(block)
            if tick is not None:
                tick()
        if signature(before) != signature(os.fstat(source.fileno())):
            raise ValueError("Source changed while reading")
    if signature(before) != signature(path.stat()):
        raise ValueError("Source version changed")
    return {"size_bytes": total, "sha256": sha.hexdigest()}


def read_manifest(path):
    path = Path(path)
    path = safe_path(path.parent, path.name)
    with path.open("rb") as stream:
        raw = stream.read(1024 * 1024 + 1)
    if len(raw) > 1024 * 1024:
        raise ValueError("Manifest too large")
    def pairs(items):
        result = {}
        for key, value in items:
            if key in result:
                raise ValueError("Duplicate manifest key")
            result[key] = value
        return result
    def reject_constant(value):
        raise ValueError("Nonfinite manifest value")
    try:
        value = json.loads(raw, object_pairs_hook=pairs, parse_constant=reject_constant)
    except RecursionError as error:
        raise ValueError("Manifest nesting exceeds the supported shape") from error
    allowed = {"format", "complete", "version", "kind", "entrypoint", "use_lora", "files", "runtime_compatibility"}
    if not isinstance(value, dict) or set(value) != allowed:
        raise ValueError("Unsupported manifest fields")
    if value["runtime_compatibility"] not in ("UNVERIFIED", "NOT_CHECKED"):
        raise ValueError("Integrity cannot claim runtime compatibility")
    if value.get("format") != FORMAT or value.get("complete") is not True:
        raise ValueError("Incomplete/unsupported bundle")
    if value.get("kind") not in {"checkpoint", "weights"} or type(value.get("use_lora")) is not bool:
        raise ValueError("Invalid bundle kind")
    if not re.fullmatch(r"[0-9a-f]{32}", value.get("version", "")):
        raise ValueError("Invalid bundle version")
    files = value.get("files")
    if not isinstance(files, list) or not 1 <= len(files) <= MAX_FILES:
        raise ValueError("Invalid bundle members")
    names, total = set(), 0
    for item in files:
        if not isinstance(item, dict) or set(item) != {"path", "size_bytes", "sha256"}:
            raise ValueError("Invalid bundle member fields")
        member = safe_path(path.parent, item["path"])
        name = item["path"].casefold()
        if name in names or name == "manifest.json":
            raise ValueError("Duplicate/reserved bundle member")
        names.add(name)
        if type(item["size_bytes"]) is not int or not 0 <= item["size_bytes"] <= MAX_BYTES:
            raise ValueError("Invalid member size")
        if not re.fullmatch(r"[0-9a-f]{64}", item["sha256"]):
            raise ValueError("Invalid member digest")
        total += item["size_bytes"]
    if total > MAX_BYTES or value.get("entrypoint", "").casefold() not in names:
        raise ValueError("Invalid bundle entrypoint/size")
    if value.get("use_lora"):
        required = {"base_state.pth", "adapter/adapter_config.json"}
        if not required <= names or not ({"adapter/adapter_model.safetensors", "adapter/adapter_model.bin"} & names):
            raise ValueError("LoRA bundle lacks adapter or base state")
    return value, raw


def verify_bundle(path, *, expected_sha256=None, tick=None):
    manifest, raw = read_manifest(path)
    digest = hashlib.sha256(raw).hexdigest()
    if expected_sha256 is not None and digest != expected_sha256:
        raise ValueError("Manifest version changed")
    for item in manifest["files"]:
        current = file_info(safe_path(Path(path).parent, item["path"]), tick=tick)
        if current != {key: item[key] for key in ("size_bytes", "sha256")}:
            raise ValueError("Bundle member missing or corrupt")
    if read_manifest(path)[1] != raw:
        raise ValueError("Manifest changed during verification")
    return manifest


def commit_manifest(directory, *, version, entrypoint, kind="checkpoint", use_lora=False, **metadata):
    directory = io_path(directory)
    paths = sorted(path for path in directory.rglob("*") if path.is_file())
    if len(paths) > MAX_FILES:
        raise ValueError("Too many bundle members")
    files = [{"path": path.relative_to(directory).as_posix(), **file_info(path)} for path in paths]
    metadata.setdefault("runtime_compatibility", "UNVERIFIED")
    value = dict(format=FORMAT, complete=True, version=version, kind=kind, entrypoint=entrypoint,
                 use_lora=use_lora, files=files, **metadata)
    atomic_bytes(directory / "manifest.json", encoded(value))
    read_manifest(directory / "manifest.json")
    return value


def resolve_checkpoint(path, checkpoint):
    """Stable CLI aliases and relocated bundle entrypoints share one payload."""
    path = io_path(Path(path).resolve())
    version = checkpoint.get("commit_version")
    if version is None:
        return path  # Legacy trusted CLI checkpoint; no commitment claim.
    if not re.fullmatch(r"[0-9a-f]{32}", version):
        raise ValueError("Invalid checkpoint version")
    direct = path.parent / "manifest.json"
    root = path.parent if direct.is_file() else path.parent / "checkpoint_versions" / version
    manifest = verify_bundle(root / "manifest.json")
    if manifest["version"] != version or manifest["entrypoint"] != path.name:
        raise ValueError("Checkpoint/manifest version mismatch")
    entry = safe_path(root, manifest["entrypoint"])
    if file_info(path) != file_info(entry):
        raise ValueError("Checkpoint alias does not match committed version")
    return entry
