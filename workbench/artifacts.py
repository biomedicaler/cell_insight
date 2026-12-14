"""Basic asset registration, bounded background verification and immutable pin.

The Web/actor path never imports torch or deserializes weights. Compatibility
is separate from verified file integrity, especially for LoRA bundles.
"""
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import threading
import time
from pathlib import Path
from typing import Literal

from pydantic import StrictBool, model_validator

from src.training.checkpoint_bundle import FORMAT, file_info, safe_path, verify_bundle
from .contracts import AbsolutePathString, Contract, ResourceRequest, SHA256, UUIDString
from .input_files import local_path, digest
from .repository import Conflict, NotFound


class AssetInput(Contract):
    mode: Literal["weights", "bundle"]
    source: AbsolutePathString
    expected_sha256: SHA256
    trusted: StrictBool
    source_artifact_id: UUIDString | None = None

    @model_validator(mode="after")
    def trust(self):
        if not self.trusted:
            raise ValueError("Local weights require explicit trust")
        local_path(self.source)
        return self


def asset_preflight(payload):
    try:
        request = AssetInput.model_validate(payload["input"])
        resource = ResourceRequest.model_validate(payload["resource"])
        if resource.resource_key != "cpu:heavy":
            raise ValueError("Asset preparation must use the CPU slot")
        # Hashing/copying occurs inside the CPU Worker, not this actor method.
        source = local_path(request.source)
        if not safe_path(source.parent, source.name).is_file():
            raise ValueError("Asset source missing")
        return {"passed": True, "fingerprint": digest(request.model_dump(mode="json")),
                "scope": "static_asset_request", "runtime_compatibility": "UNVERIFIED"}
    except (ValueError, KeyError, OSError):
        return {"passed": False, "code": "ASSET_INPUT_INVALID"}


class BundleVerifier:
    """At most two large reads; actor polls without waiting or holding SQLite."""
    def __init__(self):
        self.pool = None
        self.pending = {}
        self.stopped = threading.Event()

    def poll(self, key, path, expected):
        future = self.pending.get(key)
        if future is None:
            if len(self.pending) >= 2:
                return None
            if self.pool is None:
                self.pool = ThreadPoolExecutor(max_workers=2, thread_name_prefix="artifact-verify")
            deadline = time.monotonic() + 120
            def tick():
                if self.stopped.is_set() or time.monotonic() > deadline:
                    raise ValueError("Bundle verification interrupted or timed out")
            self.pending[key] = self.pool.submit(verify_bundle, path, expected_sha256=expected, tick=tick)
            return None
        if not future.done():
            return None
        self.pending.pop(key)
        return future.result()

    def close(self):
        self.stopped.set()
        if self.pool:
            self.pool.shutdown(wait=False, cancel_futures=True)


class ArtifactService:
    def __init__(self, database, supervisor, gate=None):
        self.database, self.supervisor, self.gate = database, supervisor, gate

    def _ready(self):
        if self.gate:
            self.gate()

    def get(self, artifact_id):
        self._ready()
        with self.database.read() as connection:
            row = connection.execute("SELECT * FROM artifacts WHERE id=?", (artifact_id,)).fetchone()
        if row is None:
            raise NotFound("Artifact not found")
        result = dict(row)
        for name in ("metadata", "bundle_manifest"):
            result[name] = json.loads(result.pop(name + "_json"))
        result["pinned"] = bool(result["pinned"])
        result["integrity_observation"] = "verified_at_commit_not_rechecked_by_get"
        valid = result['status'] == 'COMMITTED' and result['bundle_manifest'].get('format') == FORMAT
        result['allowed_actions'] = (['resume'] if result['pinned'] and result['kind'] == 'checkpoint'
            and result['metadata'].get('source_kind') == 'artifact' else ['pin'] if not result['pinned'] else []) if valid else []
        return result

    def list(self, *, run_id=None, limit=100, offset=0, include_pins=False):
        self._ready()
        if type(limit) is not int or not 1 <= limit <= 500 or type(offset) is not int or offset < 0:
            raise ValueError("Invalid artifact page")
        where, arguments = (' WHERE run_id=?', [run_id]) if run_id else ('', [])
        if run_id and include_pins:
            where = " WHERE run_id=? OR (pinned=1 AND json_extract(metadata_json,'$.source_artifact_id') IN (SELECT id FROM artifacts WHERE run_id=?))"
            arguments.append(run_id)
        with self.database.read() as connection:
            rows = connection.execute("SELECT id FROM artifacts" + where +
                " ORDER BY created_at,id LIMIT ? OFFSET ?", (*arguments, limit, offset)).fetchall()
        return {"items": [self.get(row[0]) for row in rows], "limit": limit, "offset": offset}

    def register(self, request, *, idempotency_key):
        self._ready()
        request = AssetInput.model_validate(request)
        if request.source_artifact_id is not None:
            raise ValueError("Use the artifact pin endpoint for an existing artifact")
        return self._create(request, idempotency_key)

    def _create(self, request, key):
        return self.supervisor.call("create_asset_prepare", payload=request.model_dump(mode="json"),
                                    resource=ResourceRequest(), idempotency_key=key)

    def pin(self, artifact_id, *, idempotency_key):
        source = self.get(artifact_id)
        if source["status"] != "COMMITTED" or source["bundle_manifest"].get("format") != FORMAT:
            raise Conflict("Pin requires a committed complete bundle")
        path = self.database.workspace.resolve(source["path"], for_write=True)
        if not safe_path(path.parent, path.name).is_file():
            raise FileNotFoundError("Selected checkpoint manifest is missing")
        request = AssetInput(mode="bundle", source=str(path), expected_sha256=source["sha256"],
                             trusted=True, source_artifact_id=artifact_id)
        return self._create(request, idempotency_key)
