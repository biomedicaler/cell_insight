"""Managed resume creation. No model import or checkpoint deserialization here."""
from copy import deepcopy
import json
from typing import Literal

from pydantic import Field, StrictInt

from .contracts import Contract, JSONObject, UUIDString
from .input_files import digest
from .repository import Conflict, NotFound, Repository


class ResumeInput(Contract):
    checkpoint_artifact_id: UUIDString
    mode: Literal["full", "weights_only"]
    overrides: JSONObject = Field(default_factory=dict)
    experiment_id: UUIDString | None = None
    priority: StrictInt = 0


class ResumeRejected(ValueError):
    def __init__(self, report):
        self.report = report
        super().__init__("Resume preflight failed")


def reference(database, artifact_id, parent_run_id):
    """Resolve a selected pin's provenance, never choose a newer checkpoint."""
    with database.read() as connection:
        artifact = connection.execute("SELECT * FROM artifacts WHERE id=?", (artifact_id,)).fetchone()
        if artifact is None:
            raise NotFound("Checkpoint artifact not found")
        artifact = dict(artifact)
        metadata = json.loads(artifact["metadata_json"])
        source_id = metadata.get("source_artifact_id")
        if (artifact["status"] != "COMMITTED" or not artifact["pinned"] or
                artifact["kind"] != "checkpoint" or not artifact["sha256"]):
            raise Conflict("Select a committed checkpoint pin; pin the selected artifact first")
        source = connection.execute("SELECT * FROM artifacts WHERE id=?", (source_id,)).fetchone() if source_id else None
        if source is None or source["run_id"] != parent_run_id or source["kind"] != "checkpoint":
            raise Conflict("Checkpoint pin does not originate from the selected parent Run")
        if (source["sha256"] != artifact["sha256"] or metadata.get("source_sha256") != artifact["sha256"] or
                source["version"] != artifact["version"] or metadata.get("source_kind") != "artifact"):
            raise Conflict("Checkpoint pin provenance changed")
    return {"artifact_id": artifact_id, "parent_run_id": parent_run_id, "source_artifact_id": source_id,
            "manifest_path": artifact["path"], "sha256": artifact["sha256"], "version": artifact["version"]}


def check_reference(database, resume):
    actual = reference(database, resume["artifact_id"], resume["parent_run_id"])
    if any(resume.get(key) != value for key, value in actual.items()):
        raise Conflict("Resume reference changed")


class ResumeService:
    def __init__(self, database, supervisor, preflight, gate=None):
        self.database, self.supervisor, self.preflight, self.gate = database, supervisor, preflight, gate

    def create(self, parent_id, request, *, idempotency_key):
        if self.gate:
            self.gate()
        request = ResumeInput.model_validate(request)
        identity = digest({"parent_run_id": parent_id, "request": request.model_dump(mode="json")})
        request_hash = digest({"resume": identity})
        repository = Repository(self.database)
        previous = repository.creation_by_key(idempotency_key, request_hash)
        if previous is not None:
            return previous
        parent = repository.get_run(parent_id)
        selected = reference(self.database, request.checkpoint_artifact_id, parent_id)
        selected.update(mode=request.mode, request_hash=identity)
        # Canonical authored values include the parent's explicit overrides,
        # without freezing all defaults or managed execution paths as authored.
        record = self.preflight.store.get(parent.input_snapshot["preparation_id"])
        authored = deepcopy(record["result"]["resolution"]["canonical_authored"])
        from src.utils.config import set_path
        from src.training.checkpoint_bundle import read_manifest
        path = self.database.workspace.resolve(selected["manifest_path"], for_write=True)
        manifest, _ = read_manifest(path)  # bounded metadata only; helper verifies bytes
        selected["entrypoint"] = manifest["entrypoint"]
        set_path(authored, "checkpoint.load_checkpoint", {
            "enabled": True, "path": str(path.parent / manifest["entrypoint"]), "load_weight": True,
            "load_optimizer": request.mode == "full", "load_lr_scheduler": request.mode == "full",
            "resume_epoch": request.mode == "full"})
        # The user cannot override the selected artifact or mode flags.
        if any(key == "checkpoint" or key.startswith("checkpoint.load_checkpoint") for key in request.overrides):
            raise ValueError("Resume selection is controlled by artifact and mode")
        schema = self.preflight.configuration.schema(parent.model_name, "train")
        prepared = self.preflight.prepare({"model_name": parent.model_name, "mode": "train",
            "schema_hash": schema["schema_hash"], "authored": authored, "overrides": request.overrides},
            trusted_weight_paths=record["trusted_weight_paths"], persist=True, resume=selected)
        if not prepared["report"]["passed"]:
            raise ResumeRejected(prepared["report"])
        submission = self.preflight.submission(prepared["preparation_id"],
            experiment_id=request.experiment_id or parent.experiment_id, priority=request.priority)
        return self.supervisor.call("create_resume", submission=submission, idempotency_key=idempotency_key,
                                    request_hash=request_hash)
