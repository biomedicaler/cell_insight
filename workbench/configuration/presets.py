"""Immutable, atomically published YAML preset copies in the local workspace.

The service supplies authored configuration, never a resolved snapshot. Storage
validates only bounded transport/file contracts; Python configuration validation
belongs to the service/resolver. Each save has a new UUID and version 1, with an
optional link to the source copy. No fourth configuration layer or preset table.
"""
from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
import os
import stat
from typing import Annotated, Literal
from uuid import UUID, uuid4

from pydantic import Field, StrictStr, TypeAdapter, ValidationError
import yaml

from src.utils.config import ConfigLoader
from src.utils.defaults import MODEL_DEFAULTS

from ..contracts import Contract, JSONObject, SHA256, UTCTimestamp, UUIDString
from ..paths import WorkspacePaths
from .schema import SUPPORTED_MODES


MAX_YAML_BYTES = 256 * 1024
MAX_METADATA_BYTES = 16 * 1024
MAX_LIST_ENTRIES = 10000
MAX_TREE_NODES = 65536


class PresetValidationError(ValueError):
    """Invalid bounded preset request, before any file mutation."""


class PresetNotFound(FileNotFoundError):
    """The requested published preset does not exist."""


class PresetCorrupt(ValueError):
    """A published preset is incomplete, changed, malformed or unsupported."""


class PresetConflict(ValueError):
    """An immutable preset identity already exists."""


class PresetMetadata(Contract):
    schema_version: Literal[1] = 1
    id: UUIDString
    version: Literal[1] = 1
    name: Annotated[StrictStr, Field(min_length=1, max_length=128)]
    description: Annotated[StrictStr, Field(max_length=2048)] = ""
    model_name: StrictStr
    mode: StrictStr
    schema_hash: SHA256
    pipeline_revision: Annotated[StrictStr, Field(min_length=1, max_length=512)]
    source_preset_id: UUIDString | None = None
    created_at: UTCTimestamp
    yaml_sha256: SHA256
    authored_digest: SHA256
    yaml_bytes: Annotated[int, Field(strict=True, ge=1, le=MAX_YAML_BYTES)]


def _canonical(value):
    # SafeLoader retains alias references. Bound expanded visits before JSON /
    # Pydantic traversal so a locally corrupted alias graph cannot explode.
    count = 0
    def bounded(node, depth=0):
        nonlocal count
        count += 1
        if count > MAX_TREE_NODES or depth > 32:
            raise PresetValidationError("Preset JSON tree exceeds its transport limits")
        if isinstance(node, dict):
            for child in node.values():
                bounded(child, depth + 1)
        elif isinstance(node, list):
            for child in node:
                bounded(child, depth + 1)
    bounded(value)
    valid = TypeAdapter(JSONObject).validate_python(value)
    return json.dumps(valid, ensure_ascii=False, allow_nan=False, sort_keys=True,
                      separators=(",", ":")).encode("utf-8")


def _validate_text(name, description, model_name, mode, revision):
    if not name.strip() or any(ord(char) < 32 for char in name):
        raise PresetValidationError("Preset name must be nonblank display text")
    if any(ord(char) < 32 and char not in "\n\t" for char in description):
        raise PresetValidationError("Preset description contains control characters")
    if model_name not in MODEL_DEFAULTS or mode not in SUPPORTED_MODES:
        raise PresetValidationError("Unsupported preset model or mode")
    if not revision.strip() or any(ord(char) < 32 for char in revision):
        raise PresetValidationError("Preset revision must be nonblank text")


def _identifier(value):
    try:
        return TypeAdapter(UUIDString).validate_python(value)
    except (ValidationError, TypeError, ValueError) as error:
        raise PresetValidationError("Preset ID must be a canonical UUID") from error


def _unique_keys(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("Duplicate metadata key")
        result[key] = value
    return result


def _reject_nonfinite(_):
    raise ValueError("Non-finite metadata")


def _signature(value):
    return value.st_dev, value.st_ino


class PresetStore:
    """Read methods do not create directories. Save publishes one complete copy.

    ``fault_hook(stage, preset_id)`` is trusted test injection, never HTTP input.
    Unhandled process death can leave .pending-* directories; readers ignore
    these. No automatic cleanup of another attempt's staging directory exists.
    Flush/fsync plus same-parent rename is not a power-loss durability promise.
    """
    def __init__(self, workspace, *, fault_hook=None):
        self.workspace = workspace if isinstance(workspace, WorkspacePaths) else WorkspacePaths(workspace)
        self.fault_hook = fault_hook

    def _path(self, relative):
        # Even reads reject all junction/reparse traversal for immutable files.
        return self.workspace.resolve(relative, for_write=True)

    def _point(self, stage, preset_id):
        if self.fault_hook is not None:
            self.fault_hook(stage, preset_id)

    def save(self, *, name, model_name, mode, authored, schema_hash, pipeline_revision,
             description="", source_preset_id=None):
        """Save an authored mapping as a new immutable YAML + metadata copy."""
        try:
            encoded = _canonical(authored)
            if len(encoded) > MAX_YAML_BYTES:
                raise PresetValidationError("Preset authored content exceeds its size limit")
            value = json.loads(encoded)
            yaml_bytes = yaml.safe_dump(value, allow_unicode=True, sort_keys=False,
                                        default_flow_style=False).encode("utf-8")
            if len(yaml_bytes) > MAX_YAML_BYTES:
                raise PresetValidationError("Preset YAML exceeds its size limit")
            preset_id = str(uuid4())
            metadata = PresetMetadata(id=preset_id, name=name, description=description,
                model_name=model_name, mode=mode, schema_hash=schema_hash,
                pipeline_revision=pipeline_revision, source_preset_id=source_preset_id,
                created_at=datetime.now(timezone.utc).isoformat(),
                yaml_sha256=hashlib.sha256(yaml_bytes).hexdigest(),
                authored_digest=hashlib.sha256(encoded).hexdigest(), yaml_bytes=len(yaml_bytes))
            _validate_text(metadata.name, metadata.description, metadata.model_name, metadata.mode,
                           metadata.pipeline_revision)
        except (ValidationError, TypeError, ValueError, yaml.YAMLError, RecursionError) as error:
            if isinstance(error, PresetValidationError):
                raise
            raise PresetValidationError("Invalid preset input") from error
        if source_preset_id is not None:
            self.get(source_preset_id)  # A copy link refers to an existing local preset.
        payload = metadata.model_dump(mode="json")
        metadata_bytes = _canonical(payload)
        relative = f"presets/{preset_id}"
        stage_relative = f"presets/.pending-{preset_id}-{uuid4()}"
        stage_identity = None
        self._path("presets").mkdir(parents=True, exist_ok=True)
        # Native Windows rename refuses an existing destination. This check
        # also rejects a pre-existing empty directory before publication.
        if self._path(relative).exists():
            raise PresetConflict("Preset identity already exists")
        try:
            stage = self._path(stage_relative)
            stage.mkdir(exist_ok=False)
            stage_identity = _signature(stage.stat())
            for filename, data, point in (("v1.yaml", yaml_bytes, "after_yaml"),
                                          ("metadata.json", metadata_bytes, "after_metadata")):
                target = self._path(stage_relative + "/" + filename)
                with target.open("xb") as stream:
                    stream.write(data)
                    stream.flush()
                    os.fsync(stream.fileno())
                self._point(point, preset_id)
            self._point("before_publish", preset_id)
            stage = self._path(stage_relative)
            if _signature(stage.stat()) != stage_identity:
                raise PresetConflict("Preset staging identity changed")
            destination = self._path(relative)
            if destination.exists():
                raise PresetConflict("Preset identity already exists")
            try:
                os.rename(stage, destination)
            except FileExistsError as error:
                raise PresetConflict("Preset identity already exists") from error
            self._point("after_publish", preset_id)
            return payload
        except Exception:
            self._cleanup_owned_stage(stage_relative, stage_identity)
            raise

    def _cleanup_owned_stage(self, relative, identity):
        """Best effort, exact files only; never recursively traverse/delete."""
        if identity is None:
            return
        try:
            stage = self._path(relative)
            if not stage.exists() or _signature(stage.stat()) != identity:
                return
            for filename in ("v1.yaml", "metadata.json"):
                target = self._path(relative + "/" + filename)
                if target.exists() and target.is_file():
                    target.unlink()
            self._path(relative).rmdir()
        except (OSError, ValueError):
            pass  # Retain an invisible staging directory if cleanup is uncertain.

    def _read_file(self, relative, limit):
        path = self._path(relative)
        with path.open("rb") as stream:
            before = os.fstat(stream.fileno())
            if not stat.S_ISREG(before.st_mode) or before.st_size > limit:
                raise PresetCorrupt("Preset file is not a bounded regular file")
            content = stream.read(limit + 1)
            after = os.fstat(stream.fileno())
        current = self._path(relative).stat()
        if (len(content) > limit or before.st_size != len(content)
                or (before.st_size, before.st_mtime_ns, _signature(before)) !=
                   (after.st_size, after.st_mtime_ns, _signature(after))
                or _signature(current) != _signature(before)):
            raise PresetCorrupt("Preset changed during the read")
        return content

    def get(self, preset_id):
        preset_id = _identifier(preset_id)
        relative = f"presets/{preset_id}"
        directory = self._path(relative)
        if not directory.exists():
            raise PresetNotFound("Preset was not found")
        if not directory.is_dir():
            raise PresetCorrupt("Preset identity is not a directory")
        try:
            raw = self._read_file(relative + "/metadata.json", MAX_METADATA_BYTES)
            parsed = json.loads(raw.decode("utf-8"), object_pairs_hook=_unique_keys,
                                parse_constant=_reject_nonfinite)
            if type(parsed.get("schema_version")) is not int or type(parsed.get("version")) is not int:
                raise PresetCorrupt("Preset metadata version is invalid")
            metadata = PresetMetadata.model_validate(parsed)
            _validate_text(metadata.name, metadata.description, metadata.model_name, metadata.mode,
                           metadata.pipeline_revision)
            if metadata.id != preset_id or metadata.source_preset_id == preset_id:
                raise PresetCorrupt("Preset metadata identity is inconsistent")
            content = self._read_file(relative + "/v1.yaml", MAX_YAML_BYTES)
            if len(content) != metadata.yaml_bytes or hashlib.sha256(content).hexdigest() != metadata.yaml_sha256:
                raise PresetCorrupt("Preset YAML digest does not match metadata")
            text = content.decode("utf-8")
            authored = yaml.load(text, Loader=ConfigLoader)
            encoded = _canonical(authored)
            if hashlib.sha256(encoded).hexdigest() != metadata.authored_digest:
                raise PresetCorrupt("Preset authored digest does not match metadata")
        except PresetCorrupt:
            raise
        except (OSError, ValueError, TypeError, AttributeError, yaml.YAMLError, RecursionError) as error:
            raise PresetCorrupt("Preset is incomplete or malformed") from error
        return {"metadata": metadata.model_dump(mode="json"), "authored": json.loads(encoded), "yaml_text": text}

    def list(self, *, limit=100, offset=0):
        if type(limit) is not int or not 1 <= limit <= 500 or type(offset) is not int or not 0 <= offset <= MAX_LIST_ENTRIES:
            raise PresetValidationError("Preset page bounds are invalid")
        directory = self._path("presets")
        if not directory.exists():
            return {"items": [], "limit": limit, "offset": offset, "has_more": False}
        identities = []
        with os.scandir(directory) as entries:
            for index, entry in enumerate(entries):
                if index >= MAX_LIST_ENTRIES:
                    raise PresetValidationError("Preset directory exceeds the supported inventory size")
                try:
                    if str(UUID(entry.name)) != entry.name:
                        continue
                except (ValueError, AttributeError):
                    continue  # In particular, crash staging directories stay invisible.
                identities.append(entry.name)
        identities.sort()
        selected = identities[offset:offset + limit]
        items = [self.get(identity)["metadata"] for identity in selected]
        return {"items": items, "limit": limit, "offset": offset,
                "has_more": offset + len(selected) < len(identities)}
