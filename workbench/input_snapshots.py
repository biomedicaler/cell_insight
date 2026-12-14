"""Immutable preparation bundles; original CSV bytes and interpretation context."""
import base64
from copy import deepcopy
import json
import hashlib
import os
from uuid import UUID, uuid4

from .input_files import digest, read_file
from .paths import WorkspacePaths


class SnapshotStore:
    def __init__(self, workspace):
        self.paths = workspace if isinstance(workspace, WorkspacePaths) else WorkspacePaths(workspace)

    def save(self, record):
        record = deepcopy(record)
        identifier = str(uuid4())
        stage = "inputs/.pending-" + identifier
        final = "inputs/" + identifier
        self.paths.resolve(stage, for_write=True).mkdir(parents=True, exist_ok=False)
        record["id"] = identifier
        for manifest in record["result"]["datasets"]["manifests"]:
            name = manifest["role"] + ".csv"
            raw = base64.b64decode(manifest.pop("bytes_base64"), validate=True)
            if len(raw) != manifest["size_bytes"] or hashlib.sha256(raw).hexdigest() != manifest["sha256"]:
                raise ValueError("Manifest bytes differ from inspected evidence")
            manifest["snapshot_path"] = final + "/" + name
            self._write(stage + "/" + name, raw)
        encoded = json.dumps({"record": record, "sha256": digest(record)}, ensure_ascii=False,
                             allow_nan=False, separators=(",", ":")).encode("utf-8")
        if len(encoded) > 4 * 1024 * 1024:
            raise ValueError("Preparation record exceeds its read limit")
        self._write(stage + "/record.json", encoded)
        os.rename(self.paths.resolve(stage, for_write=True), self.paths.resolve(final, for_write=True))
        return record

    def _write(self, relative, value):
        with self.paths.resolve(relative, for_write=True).open("xb") as handle:
            handle.write(value)
            handle.flush()
            os.fsync(handle.fileno())

    def get(self, identifier):
        if str(UUID(identifier)) != identifier:
            raise ValueError("Invalid preparation identifier")
        _, raw = read_file(self.paths.resolve("inputs/" + identifier + "/record.json", for_write=True),
                           limit=4 * 1024 * 1024, retain=True)
        envelope = json.loads(raw)
        record = envelope["record"]
        if record["schema_version"] != 1 or record["id"] != identifier or digest(record) != envelope["sha256"]:
            raise ValueError("Preparation record is corrupt")
        for manifest in record["result"]["datasets"]["manifests"]:
            expected = "inputs/" + identifier + "/" + manifest["role"] + ".csv"
            if manifest["role"] not in {"primary", "secondary"} or manifest["snapshot_path"] != expected:
                raise ValueError("Invalid frozen manifest path")
            evidence, _ = read_file(self.paths.resolve(expected, for_write=True), limit=4 * 1024 * 1024)
            if evidence["sha256"] != manifest["sha256"] or evidence["size_bytes"] != manifest["size_bytes"]:
                raise ValueError("Frozen manifest is corrupt")
        return record
