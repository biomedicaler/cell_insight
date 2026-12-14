"""Internal persistence operations; no process launch, GPU lock or Pipeline I/O.

Only trusted services may supply identity/exit/committed-artifact evidence.
These methods validate its consistency, not its truth at the OS/filesystem.
Future Worker/importer services own those checks before entering a transaction.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import json
import os
import sqlite3
from typing import Literal
from uuid import uuid4

from pydantic import Field, StrictBool, StrictInt, TypeAdapter, model_validator

from .contracts import (Contract, ControlAck, ControlFile, CreateTime, EventEnvelope, ExecutionOutcome,
                        IdentityFile, JSONObject, LaunchFile,
                        NonNegativeInt, PositiveInt, ProtocolError, ResourceRequest, RunDTO, SHA256,
                        ResultFile, StopMode, TaskDTO, TaskState, Text, UTCTimestamp, UUIDString)
from .db import Database, DEFAULT_EXPERIMENT_ID
from .task_state import TERMINAL_STATES, require_transition


class RepositoryError(RuntimeError):
    """A persistence operation could not meet its preconditions."""


class NotFound(RepositoryError):
    pass


class Conflict(RepositoryError):
    pass


class VersionConflict(Conflict):
    pass


class IdempotencyConflict(Conflict):
    pass


class ResourceBusy(Conflict):
    pass


class TrainSubmission(Contract):
    """Frozen input snapshot, not a substitute for Python training validation."""
    experiment_id: UUIDString = DEFAULT_EXPERIMENT_ID
    model_name: Text
    pipeline_type: Text
    input_config: JSONObject = Field(default_factory=dict)
    resolved_config: JSONObject = Field(default_factory=dict)
    provenance: JSONObject = Field(default_factory=dict)
    input_snapshot: JSONObject = Field(default_factory=dict)
    schema_hash: SHA256 | None = None
    config_digest: SHA256 | None = None
    source_revision: Text | None = None
    resource: ResourceRequest = Field(default_factory=ResourceRequest)
    priority: StrictInt = 0
    parent_run_id: UUIDString | None = None
    resume_artifact_id: UUIDString | None = None


class ReleaseEvidence(Contract):
    """Trusted caller assertion after OS verification, never client request data.

    never_spawned means the launch path conclusively did not create a process;
    a missing identity file alone is not such evidence. exited requires both the
    root identity and confirmation that its entire owned process tree is gone.
    """
    attempt_nonce: UUIDString
    kind: Literal["exited", "never_spawned"]
    checked_at: UTCTimestamp
    reason: Text
    pid: PositiveInt | None = None
    process_create_time: CreateTime | None = None
    root_exited: StrictBool = False
    children_exited: StrictBool = False

    @model_validator(mode="after")
    def complete(self):
        if self.kind == "exited":
            if not (self.root_exited and self.children_exited and self.pid and self.process_create_time):
                raise ValueError("Exit evidence requires root identity and complete process-tree exit")
        elif self.pid is not None or self.process_create_time is not None or self.root_exited or self.children_exited:
            raise ValueError("never_spawned evidence cannot contain process observations")
        return self


class ArtifactRecord(Contract):
    """Metadata only; publication, checksum verification and bundle pin are later work."""
    id: UUIDString = Field(default_factory=lambda: str(uuid4()))
    run_id: UUIDString | None = None
    task_id: UUIDString | None = None
    kind: Text
    logical_name: Text
    version: Text
    path: Text  # workspace-relative, checked by WorkspacePaths before the transaction
    media_type: Text = "application/octet-stream"
    size_bytes: NonNegativeInt = 0
    sha256: SHA256 | None = None
    metadata: JSONObject = Field(default_factory=dict)
    bundle_manifest: JSONObject = Field(default_factory=dict)
    status: Literal["WRITING", "COMMITTED", "CORRUPT", "MISSING", "DELETED"] = "WRITING"
    pinned: StrictBool = False
    committed_at: UTCTimestamp | None = None

    @model_validator(mode="after")
    def committed_metadata(self):
        if self.status == "COMMITTED" and (self.sha256 is None or self.committed_at is None):
            raise ValueError("Committed metadata requires checksum and commit time")
        return self


class MetricRecord(Contract):
    run_id: UUIDString
    event_id: PositiveInt
    series_key: Text
    name: Text
    split: str
    axis: Literal["optimizer_step", "epoch", "summary"]
    aggregation: Text
    axis_value: NonNegativeInt
    epoch: NonNegativeInt | None = None
    global_step: NonNegativeInt | None = None
    value: float | None = None
    value_status: Literal["VALID", "UNAVAILABLE", "NONFINITE"]
    observed_at: UTCTimestamp

    @model_validator(mode="after")
    def coordinate(self):
        if (self.value_status == "VALID") != (self.value is not None):
            raise ValueError("VALID needs a finite value; unavailable/nonfinite values must be null")
        if self.axis == "summary" and self.axis_value != 0:
            raise ValueError("Summary axis_value must be zero")
        return self


@dataclass(frozen=True)
class CreationResult:
    task: TaskDTO
    run: RunDTO | None
    replayed: bool


def _now() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def _json(value) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)


def _insert(connection, table, values):
    # Table/column names are internal constants/model fields, never caller SQL.
    connection.execute(f"INSERT INTO {table} ({','.join(values)}) VALUES ({','.join('?' for _ in values)})",
                       tuple(values.values()))


class Repository:
    def __init__(self, database: Database):
        self.database = database

    @staticmethod
    def _task(connection, task_id):
        row = connection.execute("SELECT * FROM tasks WHERE id=?", (task_id,)).fetchone()
        if row is None:
            raise NotFound("Task does not exist")
        return row

    @staticmethod
    def _task_dto(row):
        fields = {key: row[key] for key in TaskDTO.model_fields if key in row.keys()}
        fields["resource"] = json.loads(row["payload_json"])["resource"]
        return TaskDTO.model_validate(fields)

    @staticmethod
    def _run(connection, run_id):
        row = connection.execute("SELECT * FROM runs WHERE id=?", (run_id,)).fetchone()
        if row is None:
            raise NotFound("Run does not exist")
        values = {key: row[key] for key in RunDTO.model_fields if key in row.keys()}
        for key in ("input_config", "resolved_config", "provenance", "input_snapshot", "environment", "summary"):
            values[key] = json.loads(row[key + "_json"])
        return RunDTO.model_validate(values)

    def get_task(self, task_id: str) -> TaskDTO:
        with self.database.read() as connection:
            return self._task_dto(self._task(connection, task_id))

    def get_run(self, run_id: str) -> RunDTO:
        with self.database.read() as connection:
            return self._run(connection, run_id)

    def create_experiment(self, request):
        from .runs import ExperimentInput, experiment_value
        request = ExperimentInput.model_validate(request)
        now, identifier = _now(), str(uuid4())
        with self.database.write() as connection:
            _insert(connection, "experiments", {"id": identifier, "name": request.name, "description": request.description,
                "tags_json": _json(request.tags), "created_at": now, "updated_at": now})
            return experiment_value(connection.execute("SELECT * FROM experiments WHERE id=?", (identifier,)).fetchone())

    def update_experiment(self, identifier, request):
        from .runs import ExperimentUpdate, experiment_value
        request = ExperimentUpdate.model_validate(request)
        with self.database.write() as connection:
            row = connection.execute("SELECT * FROM experiments WHERE id=?", (identifier,)).fetchone()
            if row is None:
                raise NotFound("Experiment not found")
            if identifier == DEFAULT_EXPERIMENT_ID and request.archived:
                raise Conflict("Default Experiment cannot be archived")
            if row["updated_at"] != request.expected_updated_at:
                raise VersionConflict("Experiment changed")
            now = _now()
            archived = row["archived_at"] if request.archived is None else (row["archived_at"] or now) if request.archived else None
            connection.execute("UPDATE experiments SET name=?,description=?,tags_json=?,archived_at=?,updated_at=? WHERE id=?",
                (request.name if request.name is not None else row["name"],
                 request.description if request.description is not None else row["description"],
                 _json(request.tags) if request.tags is not None else row["tags_json"], archived, now, identifier))
            return experiment_value(connection.execute("SELECT * FROM experiments WHERE id=?", (identifier,)).fetchone())

    def organize_run(self, run_id, request):
        from .runs import RunUpdate
        request = RunUpdate.model_validate(request)
        with self.database.write() as connection:
            run = self._run(connection, run_id)
            if request.archived and run.status not in TERMINAL_STATES:
                raise Conflict("Only terminal Runs may be archived")
            experiment = request.experiment_id or run.experiment_id
            if request.experiment_id:
                active = connection.execute("SELECT archived_at FROM experiments WHERE id=?", (experiment,)).fetchone()
                if active is None or active[0] is not None:
                    raise Conflict("Run grouping requires an active Experiment")
            archived = run.archived_at if request.archived is None else (run.archived_at or _now()) if request.archived else None
            connection.execute("UPDATE runs SET experiment_id=?,archived_at=? WHERE id=?", (experiment, archived, run_id))
            return self._run(connection, run_id)

    def task_record(self, task_id: str) -> dict:
        """Internal snapshot including durable launch/control evidence, never a DTO API."""
        with self.database.read() as connection:
            return dict(self._task(connection, task_id))

    def payload(self, task_id: str) -> dict:
        return json.loads(self.task_record(task_id)["payload_json"])

    def list_tasks(self, states=None, *, limit: int = 100, offset: int = 0) -> list[TaskDTO]:
        if type(limit) is not int or not 1 <= limit <= 1000:
            raise ValueError("Task limit must be from 1 to 1000")
        TypeAdapter(NonNegativeInt).validate_python(offset)
        selected = None if states is None else tuple(TaskState(state).value for state in states)
        if selected == ():
            return []
        where, arguments = ("", ()) if selected is None else (
            " WHERE state IN (" + ",".join("?" for _ in selected) + ")", selected)
        with self.database.read() as connection:
            rows = connection.execute("SELECT * FROM tasks" + where +
                                      " ORDER BY priority DESC,COALESCE(queued_at,created_at),id LIMIT ? OFFSET ?",
                                      (*arguments, limit, offset)).fetchall()
            return [self._task_dto(row) for row in rows]

    @staticmethod
    def _event(connection, row, event_type, payload, now):
        _insert(connection, "task_events", {
            "task_id": row["id"], "producer_id": row["id"] + ":state",
            "source_seq": row["version"], "type": event_type,
            "payload_json": _json(payload), "created_at": now,
        })

    @staticmethod
    def _expect(row, version, nonce):
        TypeAdapter(PositiveInt).validate_python(version)
        if row["version"] != version:
            raise VersionConflict("Task version changed")
        if row["attempt_nonce"] != nonce:
            raise Conflict("Task attempt identity changed")

    def create_train(self, submission: TrainSubmission, *, idempotency_key: str) -> CreationResult:
        submission = TrainSubmission.model_validate(submission.model_dump(mode="json"))
        return self._create("train", submission.model_dump(mode="json"), idempotency_key)

    def creation_by_key(self, key, request_hash):
        with self.database.read() as connection:
            row = connection.execute("SELECT * FROM tasks WHERE idempotency_key=?", (key,)).fetchone()
            if row is None:
                return None
            if row["request_hash"] != request_hash:
                raise IdempotencyConflict("Idempotency key belongs to different input")
            return CreationResult(self._task_dto(row), self._run(connection, row["run_id"]) if row["run_id"] else None, True)

    def create_resume(self, submission: TrainSubmission, *, idempotency_key: str, request_hash: str):
        submission = TrainSubmission.model_validate(submission.model_dump(mode="json"))
        TypeAdapter(SHA256).validate_python(request_hash)
        from .input_files import digest
        if request_hash != digest({"resume": submission.input_snapshot["resume"]["request_hash"]}):
            raise Conflict("Resume request identity differs from preparation")
        return self._create("train", submission.model_dump(mode="json"), idempotency_key, request_hash=request_hash)

    def create_retry(self, submission: TrainSubmission, *, idempotency_key: str, request_hash: str):
        submission = TrainSubmission.model_validate(submission.model_dump(mode='json'))
        from .input_files import digest
        if request_hash != digest({'retry': submission.input_snapshot['retry']['request_hash']}):
            raise Conflict('Retry identity differs from preparation')
        return self._create('train', submission.model_dump(mode='json'), idempotency_key, request_hash=request_hash)

    def create_asset_prepare(self, payload: dict, *, resource: ResourceRequest,
                             idempotency_key: str) -> CreationResult:
        body = {"input": TypeAdapter(JSONObject).validate_python(payload),
                "resource": ResourceRequest.model_validate(resource.model_dump()).model_dump(mode="json"),
                "priority": 0}
        return self._create("asset_prepare", body, idempotency_key)

    def _create(self, kind, payload, idempotency_key, *, request_hash=None):
        if type(idempotency_key) is not str or not idempotency_key.strip() or len(idempotency_key) > 256:
            raise ValueError("Idempotency key must be a nonblank string of at most 256 characters")
        request_hash = request_hash or hashlib.sha256(_json({"kind": kind, "payload": payload}).encode("utf-8")).hexdigest()
        with self.database.write() as connection:
            previous = connection.execute("SELECT * FROM tasks WHERE idempotency_key=?", (idempotency_key,)).fetchone()
            if previous is not None:
                if previous["request_hash"] != request_hash:
                    raise IdempotencyConflict("Idempotency key belongs to different input")
                return CreationResult(self._task_dto(previous),
                                      self._run(connection, previous["run_id"]) if previous["run_id"] else None, True)
            now, task_id = _now(), str(uuid4())
            run_id = None
            if kind == "train":
                experiment = connection.execute("SELECT archived_at FROM experiments WHERE id=?", (payload["experiment_id"],)).fetchone()
                if experiment is None or experiment[0] is not None:
                    raise Conflict("New Runs require an active Experiment")
                self._check_lineage(connection, payload)
                run_id = str(uuid4())
                values = {key: payload[key] for key in ("experiment_id", "parent_run_id", "resume_artifact_id",
                          "model_name", "pipeline_type", "schema_hash", "config_digest", "source_revision")}
                values.update({key + "_json": _json(payload[key]) for key in
                               ("input_config", "resolved_config", "provenance", "input_snapshot")})
                _insert(connection, "runs", dict(values, id=run_id, created_at=now,
                    environment_json=_json(payload["input_snapshot"].get("environment", {}))))
            _insert(connection, "tasks", {"id": task_id, "run_id": run_id, "kind": kind,
                    "priority": payload["priority"], "payload_json": _json(payload),
                    "idempotency_key": idempotency_key, "request_hash": request_hash,
                    "created_at": now, "updated_at": now})
            row = self._task(connection, task_id)
            self._event(connection, row, "task.state_changed", {"from": None, "to": "CREATED"}, now)
            return CreationResult(self._task_dto(row), self._run(connection, run_id) if run_id else None, False)

    @staticmethod
    def _check_lineage(connection, payload):
        artifact_id, parent = payload["resume_artifact_id"], payload["parent_run_id"]
        if artifact_id is None:
            return  # A retry may retain a parent without a resume checkpoint.
        artifact = connection.execute("SELECT * FROM artifacts WHERE id=?", (artifact_id,)).fetchone()
        if artifact is None or artifact["kind"] != "checkpoint" or artifact["status"] != "COMMITTED" or not artifact["pinned"] or not artifact["sha256"] or not artifact["committed_at"]:
            raise Conflict("Resume requires a committed, pinned checkpoint with verified metadata")
        if artifact["run_id"] != parent:
            metadata = json.loads(artifact["metadata_json"])
            origin = connection.execute("SELECT * FROM artifacts WHERE id=?", (metadata.get("source_artifact_id"),)).fetchone()
            if (artifact["run_id"] is not None or origin is None or origin["run_id"] != parent or
                    origin["kind"] != "checkpoint" or origin["sha256"] != artifact["sha256"] or
                    origin["version"] != artifact["version"] or metadata.get("source_kind") != "artifact" or
                    metadata.get("source_sha256") != artifact["sha256"]):
                raise Conflict("Resume checkpoint must belong to the parent Run or its verified pin")
        if parent is None:
            metadata = json.loads(artifact["metadata_json"])
            if metadata.get("source_kind") != "external" or not isinstance(metadata.get("source_ref"), str) or not metadata["source_ref"].strip():
                raise Conflict("External checkpoint requires an explicit external source reference")

    def _update(self, connection, row, values, event_type, payload):
        now = _now()
        values = dict(values, version=row["version"] + 1, updated_at=now)
        cursor = connection.execute(
            f"UPDATE tasks SET {','.join(key + '=?' for key in values)} WHERE id=? AND version=? AND state=?",
            (*values.values(), row["id"], row["version"], row["state"]))
        if cursor.rowcount != 1:
            raise VersionConflict("Task changed during update")
        updated = self._task(connection, row["id"])
        self._event(connection, updated, event_type, payload, now)
        return self._task_dto(updated)

    def transition(self, task_id: str, *, expected_state: TaskState | str, expected_version: int,
                   target: TaskState | str, reason: str, expected_nonce: str | None = None,
                   exit_evidence: ReleaseEvidence | None = None) -> TaskDTO:
        """Persist a trusted service decision, not decide its execution outcome.

        CAS/topology/identity consistency are enforced here. The P1-04 service
        must additionally verify preflight, OS lock/start authorization, result,
        stop confirmation and required artifacts before choosing a target.
        A reason string alone is not evidence of successful/cancelled training.
        """
        target, expected_state = TaskState(target), TaskState(expected_state)
        TypeAdapter(Text).validate_python(reason)
        with self.database.write() as connection:
            row = self._task(connection, task_id)
            self._expect(row, expected_version, expected_nonce)
            if row["state"] != expected_state.value:
                raise VersionConflict("Task state changed")
            require_transition(expected_state, target)
            if target == TaskState.RUNNING and (not row["reserved_resource"] or not row["worker_pid"]):
                raise Conflict("RUNNING requires reservation and verified Worker identity")
            if target == TaskState.PREFLIGHT and row["attempt_nonce"] is not None:
                raise Conflict("Release a conclusively unlaunched attempt before repeating preflight")
            if expected_state == TaskState.QUEUED and target in TERMINAL_STATES and row["attempt_nonce"] is not None:
                if exit_evidence is None:
                    raise Conflict("A launched or reserved attempt needs proof that execution cannot start")
                if exit_evidence.kind == "exited":
                    self._check_exit(row, exit_evidence)
                else:
                    self._check_unlaunched(row, exit_evidence)
            if target == TaskState.FINALIZING:
                self._check_exit(row, exit_evidence)
            now = _now()
            values = {"state": target.value}
            run_values = {"status": target.value}
            if target == TaskState.QUEUED:
                values["queued_at"] = now
            if target == TaskState.RUNNING:
                values["started_at"] = run_values["started_at"] = now
            if target in TERMINAL_STATES:
                values["finished_at"] = run_values["finished_at"] = now
            if row["run_id"]:
                connection.execute(f"UPDATE runs SET {','.join(key + '=?' for key in run_values)} WHERE id=?",
                                   (*run_values.values(), row["run_id"]))
            payload = {"from": expected_state.value, "to": target.value, "reason": reason}
            if exit_evidence:
                payload["exit_evidence"] = exit_evidence.model_dump(mode="json")
            return self._update(connection, row, values, "task.state_changed", payload)

    def complete_preflight(self, task_id: str, *, expected_version: int, report: dict, passed: bool) -> TaskDTO:
        """Commit a trusted preflight decision and its report together."""
        TypeAdapter(StrictBool).validate_python(passed)
        report = TypeAdapter(JSONObject).validate_python(report)
        if "passed" in report and report["passed"] is not passed:
            raise ValueError("Preflight report contradicts the supplied decision")
        report = dict(report, passed=passed)
        target = TaskState.QUEUED if passed else TaskState.FAILED
        with self.database.write() as connection:
            row = self._task(connection, task_id)
            if row["state"] == target.value and json.loads(row["preflight_report_json"]) == report:
                return self._task_dto(row)
            self._expect(row, expected_version, None)
            if row["state"] != "PREFLIGHT":
                raise Conflict("Preflight can only finish a PREFLIGHT task")
            now = _now()
            values = {"state": target.value, "preflight_report_json": _json(report), "phase": None}
            if passed:
                values["queued_at"] = now
            else:
                values.update(finished_at=now, execution_outcome="failed",
                              error_json=_json({"code": "PREFLIGHT_FAILED", "message": "Preflight did not pass", "details": []}))
            if row["run_id"]:
                connection.execute("UPDATE runs SET status=?,finished_at=? WHERE id=?",
                                   (target.value, None if passed else now, row["run_id"]))
            return self._update(connection, row, values, "task.state_changed",
                                {"from": "PREFLIGHT", "to": target.value, "reason": "preflight_finished", "report": report})

    def reserve(self, task_id: str, *, expected_version: int, attempt_nonce: str, launch_digest: str,
                launch: LaunchFile | dict | None = None) -> TaskDTO:
        TypeAdapter(UUIDString).validate_python(attempt_nonce)
        TypeAdapter(SHA256).validate_python(launch_digest)
        if launch is not None:
            launch = LaunchFile.model_validate(launch.model_dump(mode="json") if isinstance(launch, LaunchFile) else launch)
            digest_input = launch.model_dump(mode="json", exclude={"launch_digest"})
            if hashlib.sha256(_json(digest_input).encode("utf-8")).hexdigest() != launch.launch_digest:
                raise Conflict("Prepared launch digest is inconsistent")
        with self.database.write() as connection:
            row = self._task(connection, task_id)
            self._expect(row, expected_version, None)
            if row["state"] != "QUEUED" or row["reserved_resource"] is not None:
                raise Conflict("Only an unreserved queued task may reserve a resource")
            key = self._task_dto(row).resource.resource_key
            if connection.execute("SELECT 1 FROM tasks WHERE reserved_resource=?", (key,)).fetchone():
                raise ResourceBusy("Resource is reserved by another task")
            if (connection.execute("SELECT 1 FROM tasks WHERE attempt_nonce=?", (attempt_nonce,)).fetchone()
                    or connection.execute("SELECT 1 FROM task_events WHERE type='task.resource_reserved' "
                                          "AND json_extract(payload_json,'$.attempt_nonce')=? LIMIT 1",
                                          (attempt_nonce,)).fetchone()):
                raise Conflict("Attempt nonce has already been used")
            values = {"reserved_resource": key, "attempt_nonce": attempt_nonce,
                      "launch_digest": launch_digest, "event_generation": attempt_nonce}
            if launch is not None:
                if (launch.task_id, launch.run_id, launch.attempt_nonce, launch.launch_digest, launch.kind.value,
                    launch.resource.resource_key) != (task_id, row["run_id"], attempt_nonce, launch_digest, row["kind"], key):
                    raise Conflict("Prepared launch does not match its reservation")
                payload = json.loads(row["payload_json"])
                payload["prepared_launch"] = launch.model_dump(mode="json")
                values["payload_json"] = _json(payload)
            return self._update(connection, row, values,
                                "task.resource_reserved", {"resource": key, "attempt_nonce": attempt_nonce})

    @staticmethod
    def _check_identity(row, identity):
        if (identity.task_id, identity.run_id, identity.attempt_nonce, identity.launch_digest) != (
                row["id"], row["run_id"], row["attempt_nonce"], row["launch_digest"]):
            raise Conflict("Worker identity does not match its launch")
        prepared = json.loads(row["payload_json"]).get("prepared_launch")
        if prepared is not None:
            for key in ("executable", "cwd"):
                if os.path.normcase(os.path.normpath(getattr(identity, key))) != os.path.normcase(os.path.normpath(prepared[key])):
                    raise Conflict("Worker path differs from the persisted launch")
        if row["worker_pid"] is not None:
            if (identity.pid, identity.process_create_time) != (row["worker_pid"], row["process_create_time"]):
                raise Conflict("Worker incarnation differs from original spawn registration")
            for key in ("executable", "cwd"):
                if os.path.normcase(os.path.normpath(getattr(identity, key))) != os.path.normcase(os.path.normpath(row[key])):
                    raise Conflict("Worker path differs from original spawn registration")

    def bind_spawn_identity(self, task_id: str, *, expected_version: int, identity: IdentityFile) -> TaskDTO:
        """Persist native spawn evidence before ready, without claiming readiness."""
        identity = IdentityFile.model_validate(identity.model_dump(mode="json"))
        with self.database.write() as connection:
            row = self._task(connection, task_id)
            self._expect(row, expected_version, identity.attempt_nonce)
            if row["state"] != "QUEUED" or not row["reserved_resource"]:
                raise Conflict("Spawn registration requires a reserved queued attempt")
            self._check_identity(row, identity)
            if row["worker_pid"] is not None:
                return self._task_dto(row)
            payload = json.loads(row["payload_json"])
            payload["spawn_identity"] = identity.model_dump(mode="json")
            values = {key: getattr(identity, key) for key in ("process_create_time", "executable", "cwd", "host_boot_id")}
            values.update(worker_pid=identity.pid, payload_json=_json(payload))
            return self._update(connection, row, values, "task.progress",
                                {"stage": "spawn_registered", "identity": identity.model_dump(mode="json")})

    def record_identity(self, task_id: str, *, expected_version: int, identity: IdentityFile) -> TaskDTO:
        identity = IdentityFile.model_validate(identity.model_dump(mode="json"))
        with self.database.write() as connection:
            row = self._task(connection, task_id)
            self._expect(row, expected_version, identity.attempt_nonce)
            if row["state"] != "QUEUED" or not row["reserved_resource"] or row["worker_identity_json"] != "{}":
                raise Conflict("Identity can only be bound once to a reserved queued attempt")
            self._check_identity(row, identity)
            values = {key: getattr(identity, key) for key in ("process_create_time", "executable", "cwd", "host_boot_id")}
            values.update(worker_pid=identity.pid, worker_identity_json=identity.model_dump_json())
            return self._update(connection, row, values, "worker.ready", identity.model_dump(mode="json"))

    def begin_spawn(self, task_id: str, *, expected_version: int, expected_nonce: str) -> TaskDTO:
        """One-way spawn fence. A repeated call is NOT permission to spawn again."""
        with self.database.write() as connection:
            row = self._task(connection, task_id)
            self._expect(row, expected_version, expected_nonce)
            payload = json.loads(row["payload_json"])
            if (row["state"] != "QUEUED" or not row["reserved_resource"] or row["worker_pid"] is not None
                    or "prepared_launch" not in payload or "spawn_intent" in payload or row["stop_request_id"]):
                raise Conflict("Task cannot enter a new spawn operation")
            payload["spawn_intent"] = {"created_at": _now(), "attempt_nonce": expected_nonce,
                                       "launch_digest": row["launch_digest"]}
            return self._update(connection, row, {"payload_json": _json(payload)}, "task.progress",
                                {"stage": "spawn_intent", **payload["spawn_intent"]})

    def authorize_start(self, task_id: str, *, expected_version: int, expected_nonce: str) -> TaskDTO:
        """Persist RUNNING plus one stable start request before file delivery."""
        with self.database.write() as connection:
            row = self._task(connection, task_id)
            payload = json.loads(row["payload_json"])
            if row["state"] == "RUNNING" and row["attempt_nonce"] == expected_nonce and "start_control" in payload:
                return self._task_dto(row)
            self._expect(row, expected_version, expected_nonce)
            if (row["state"] != "QUEUED" or not row["reserved_resource"] or not row["worker_pid"]
                    or row["worker_identity_json"] == "{}" or row["stop_request_id"] is not None):
                raise Conflict("Start authorization requires ready identity and no pending cancellation")
            now = _now()
            control = ControlFile(schema_version=1, task_id=task_id, run_id=row["run_id"], attempt_nonce=expected_nonce,
                                  request_id=str(uuid4()), action="start", requested_at=now)
            payload["start_control"] = control.model_dump(mode="json")
            if row["run_id"]:
                connection.execute("UPDATE runs SET status='RUNNING',started_at=? WHERE id=?", (now, row["run_id"]))
            return self._update(connection, row, {"state": "RUNNING", "started_at": now, "phase": "initializing",
                                "payload_json": _json(payload)}, "task.state_changed",
                                {"from": "QUEUED", "to": "RUNNING", "reason": "start_authorized",
                                 "request_id": control.request_id})

    def request_stop(self, task_id: str, *, expected_version: int, request_id: str, mode: StopMode | str,
                     save_checkpoint: bool, expected_nonce: str | None = None) -> TaskDTO:
        """Persist a request before delivery; never imply applied stop or exit."""
        TypeAdapter(UUIDString).validate_python(request_id)
        TypeAdapter(StrictBool).validate_python(save_checkpoint)
        mode = StopMode(mode)
        if mode == StopMode.FORCE and save_checkpoint:
            raise ValueError("Force termination cannot promise a checkpoint")
        with self.database.write() as connection:
            row = self._task(connection, task_id)
            payload = json.loads(row["payload_json"])
            requests = payload.setdefault("control_requests", {})
            if request_id in requests:
                previous = ControlFile.model_validate(requests[request_id])
                if (previous.mode, previous.save_checkpoint, previous.attempt_nonce) != (mode, save_checkpoint, expected_nonce):
                    raise IdempotencyConflict("Stop request ID belongs to different input")
                return self._task_dto(row)
            self._expect(row, expected_version, expected_nonce)
            if row["state"] not in {"QUEUED", "RUNNING"} or row["attempt_nonce"] is None:
                raise Conflict("Only an attempted queued/running task accepts stop requests")
            if row["stop_request_id"] and not (row["stop_mode"] == "boundary" and mode == StopMode.FORCE):
                raise Conflict("A stop is already pending; only boundary-to-force escalation is supported")
            control = ControlFile(schema_version=1, task_id=task_id, run_id=row["run_id"], attempt_nonce=expected_nonce,
                                  request_id=request_id, action="stop", requested_at=_now(), mode=mode,
                                  save_checkpoint=save_checkpoint)
            requests[request_id] = control.model_dump(mode="json")
            values = {"stop_request_id": request_id, "stop_mode": mode.value, "stop_requested_at": control.requested_at,
                      "stop_seen_at": None, "stop_ack_at": None, "phase": "stopping", "payload_json": _json(payload)}
            return self._update(connection, row, values, "task.stop_requested", control.model_dump(mode="json"))

    def set_health(self, task_id: str, *, expected_version: int, expected_nonce: str | None,
                   health: str, reason: str, heartbeat_at: str | None = None, phase: str | None = None) -> TaskDTO:
        """Persist changes, not a new control version for every heartbeat tick."""
        if health not in {"unknown", "healthy", "unresponsive", "blocked"}:
            raise ValueError("Unknown Task health")
        TypeAdapter(Text).validate_python(reason)
        if heartbeat_at is not None:
            heartbeat_at = TypeAdapter(UTCTimestamp).validate_python(heartbeat_at)
        with self.database.write() as connection:
            row = self._task(connection, task_id)
            self._expect(row, expected_version, expected_nonce)
            payload = json.loads(row["payload_json"])
            effective_phase = row["phase"] if phase is None else phase
            # Reuse the DTO phase validator instead of a second phase enum.
            TaskDTO.model_validate({**self._task_dto(row).model_dump(), "phase": effective_phase})
            if row["health"] == health and row["phase"] == effective_phase and payload.get("health_reason") == reason:
                return self._task_dto(row)
            payload["health_reason"] = reason
            values = {"health": health, "phase": effective_phase, "payload_json": _json(payload)}
            if heartbeat_at is not None:
                values["heartbeat_at"] = heartbeat_at
            return self._update(connection, row, values, "task.health_changed",
                                {"health": health, "reason": reason, "phase": effective_phase})

    def observe_stop(self, task_id: str, *, expected_version: int, ack: ControlAck) -> TaskDTO:
        """Project a verified acknowledgement, retaining superseded request history."""
        ack = ControlAck.model_validate(ack.model_dump(mode="json"))
        if ack.action != "stop":
            raise ValueError("observe_stop only accepts stop acknowledgements")
        with self.database.write() as connection:
            row = self._task(connection, task_id)
            payload = json.loads(row["payload_json"])
            request = payload.get("control_requests", {}).get(ack.request_id)
            if request is None:
                raise Conflict("Acknowledgement has no durable stop request")
            request = ControlFile.model_validate(request)
            if (ack.task_id, ack.run_id, ack.attempt_nonce, ack.mode) != (
                    task_id, row["run_id"], row["attempt_nonce"], request.mode):
                raise Conflict("Stop acknowledgement does not match its task/attempt/request")
            acks = payload.setdefault("control_acks", {}).setdefault(ack.request_id, {})
            encoded = ack.model_dump(mode="json")
            if ack.stage in acks:
                if acks[ack.stage] != encoded:
                    raise Conflict("An immutable stop acknowledgement changed")
                return self._task_dto(row)
            self._expect(row, expected_version, ack.attempt_nonce)
            # Start authorization is not execution.claim. Only the reconciler
            # sees that file and can distinguish an unstarted saving stop
            # (legitimately no checkpoint) from an executed saving stop.
            # Keep this transaction limited to scope/request consistency.
            acks[ack.stage] = encoded
            values = {"payload_json": _json(payload)}
            if ack.request_id == row["stop_request_id"]:
                if ack.stage == "seen":
                    values["stop_seen_at"] = ack.timestamp
                elif ack.stage == "applied":
                    values["stop_ack_at"] = ack.timestamp
            event = "task.stop_acknowledged" if ack.stage == "applied" else "task.stop_seen"
            return self._update(connection, row, values, event, encoded)

    def record_force_termination(self, task_id: str, *, expected_version: int, expected_nonce: str,
                                 request_id: str, pid: int, process_create_time: str,
                                 terminated_at: str) -> TaskDTO:
        """Record successful verified OS termination, not merely a force request."""
        receipt = {"request_id": TypeAdapter(UUIDString).validate_python(request_id),
                   "attempt_nonce": TypeAdapter(UUIDString).validate_python(expected_nonce),
                   "pid": TypeAdapter(PositiveInt).validate_python(pid),
                   "process_create_time": TypeAdapter(CreateTime).validate_python(process_create_time),
                   "terminated_at": TypeAdapter(UTCTimestamp).validate_python(terminated_at)}
        with self.database.write() as connection:
            row = self._task(connection, task_id)
            payload = json.loads(row["payload_json"])
            if payload.get("force_termination") == receipt:
                return self._task_dto(row)
            self._expect(row, expected_version, expected_nonce)
            if (row["state"] not in {"QUEUED", "RUNNING"} or row["stop_request_id"] != request_id
                    or row["stop_mode"] != "force" or (row["worker_pid"], row["process_create_time"]) != (pid, process_create_time)):
                raise Conflict("Force termination receipt does not match the active force request and identity")
            if "force_termination" in payload:
                raise Conflict("Force termination receipt is immutable")
            payload["force_termination"] = receipt
            return self._update(connection, row, {"payload_json": _json(payload)}, "task.progress",
                                {"stage": "force_terminated", **receipt})

    def finalize(self, task_id: str, *, expected_version: int, expected_nonce: str | None,
                 target: TaskState | str, outcome: ExecutionOutcome | str,
                 error: ProtocolError | dict | None = None, exit_code: int | None = None,
                 result: ResultFile | None = None, summary: dict | None = None,
                 exit_evidence: ReleaseEvidence | None = None, bind_result: bool = True) -> TaskDTO:
        """Commit a verified service decision, outcome, Run binding and event.

        File/OS checks remain outside SQL in the reconciler. This operation
        verifies cross-record consistency and requires actual cancellation
        evidence, not just a user's stop request. It never frees reservation.
        P1-05 Supervisor passes bind_result=False: verified run.bound events
        own the binding; the untrusted result remains in decision evidence.
        The default binding option is retained for trusted repository callers.
        """
        target, outcome = TaskState(target), ExecutionOutcome(outcome)
        if type(bind_result) is not bool:
            raise ValueError("bind_result must be boolean")
        if target not in TERMINAL_STATES:
            raise ValueError("Finalization requires a terminal target")
        if target != TaskState.FAILED and outcome.value != {
                TaskState.COMPLETED: "success", TaskState.CANCELLED: "cancelled", TaskState.INTERRUPTED: "interrupted"}[target]:
            raise ValueError("Terminal target and execution outcome disagree")
        if exit_code is not None:
            TypeAdapter(StrictInt).validate_python(exit_code)
        if result is not None:
            result = ResultFile.model_validate(result.model_dump(mode="json"))
        if error is not None:
            error = ProtocolError.model_validate(error.model_dump(mode="json") if isinstance(error, ProtocolError) else error)
        elif target == TaskState.FAILED:
            error = result.error if result and result.error else ProtocolError(code="TASK_FAILED", message="Task finalization failed")
        summary = TypeAdapter(JSONObject).validate_python({} if summary is None else summary)
        decision = {"target": target.value, "outcome": outcome.value, "error": error.model_dump(mode="json") if error else None,
                    "exit_code": exit_code, "result": result.model_dump(mode="json") if result else None, "summary": summary}
        with self.database.write() as connection:
            row = self._task(connection, task_id)
            payload = json.loads(row["payload_json"])
            if row["state"] in {state.value for state in TERMINAL_STATES}:
                if row["attempt_nonce"] == expected_nonce and payload.get("finalization", {}).get("decision") == decision:
                    return self._task_dto(row)
                raise Conflict("Terminal task cannot be finalized with a different decision")
            self._expect(row, expected_version, expected_nonce)
            require_transition(row["state"], target)
            if row["state"] not in {"FINALIZING", "QUEUED"}:
                raise Conflict("Only an ended execution or failed/cancelled queued launch can be finalized")
            if row["attempt_nonce"] is not None:
                if exit_evidence is None:
                    raise Conflict("Finalization requires explicit verified exit or unlaunched evidence")
                if exit_evidence.kind == "never_spawned":
                    self._check_unlaunched(row, exit_evidence)
                else:
                    self._check_exit(row, exit_evidence)
            if result is not None and (result.task_id, result.run_id, result.attempt_nonce) != (
                    task_id, row["run_id"], row["attempt_nonce"]):
                raise Conflict("Result does not match the finalized task/attempt")
            if target == TaskState.COMPLETED:
                if result is None or result.outcome != ExecutionOutcome.SUCCESS or not result.cleanup_complete or exit_code not in (None, 0):
                    raise Conflict("COMPLETED requires a successful result without contradictory exit evidence")
            if target == TaskState.CANCELLED:
                unstarted = row["state"] == "QUEUED" and payload.get("start_control") is None
                forced = payload.get("force_termination")
                forced = bool(forced and forced.get("attempt_nonce") == row["attempt_nonce"]
                              and forced.get("request_id") == row["stop_request_id"]
                              and row["stop_mode"] == "force")
                acknowledged = False
                if result and result.outcome == ExecutionOutcome.CANCELLED:
                    request = payload.get("control_requests", {}).get(result.stop_request_id)
                    ack = payload.get("control_acks", {}).get(result.stop_request_id, {}).get("applied")
                    acknowledged = bool(request and request.get("mode") == "boundary" and ack
                                        and ack.get("timestamp") == result.stop_ack_at and result.cleanup_complete)
                if not (unstarted or forced or acknowledged):
                    raise Conflict("Cancellation needs an applied boundary stop or verified force termination")
            now = _now()
            payload["finalization"] = {"decision": decision, "finished_at": now,
                                       "exit_evidence": exit_evidence.model_dump(mode="json") if exit_evidence else None}
            values = {"state": target.value, "finished_at": now, "phase": None, "health": "healthy",
                      "execution_outcome": outcome.value, "exit_code": exit_code,
                      "error_json": _json(error.model_dump(mode="json")) if error else None,
                      "payload_json": _json(payload)}
            if row["run_id"]:
                run_values = {"status": target.value, "finished_at": now, "summary_json": _json(summary)}
                if bind_result and result and result.pipeline_run_id is not None:
                    existing = self._run(connection, row["run_id"])
                    if existing.pipeline_run_id is not None and (existing.pipeline_run_id, existing.run_dir) != (result.pipeline_run_id, result.run_dir):
                        raise Conflict("Pipeline Run binding cannot be replaced")
                    run_values.update(pipeline_run_id=result.pipeline_run_id, run_dir=result.run_dir)
                connection.execute(f"UPDATE runs SET {','.join(key + '=?' for key in run_values)} WHERE id=?",
                                   (*run_values.values(), row["run_id"]))
            return self._update(connection, row, values, "task.state_changed",
                                {"from": row["state"], "to": target.value, "reason": "finalized", "decision": decision})

    def begin_finalizing(self, task_id: str, *, expected_version: int, expected_nonce: str,
                         exit_evidence: ReleaseEvidence, exit_code: int | None = None) -> TaskDTO:
        """Preserve observed OS exit code in the same transaction as FINALIZING.

        A backend crash after this commit must not erase a known nonzero exit
        code and later reinterpret the task as an unexplained interruption.
        """
        if exit_code is not None:
            TypeAdapter(StrictInt).validate_python(exit_code)
        with self.database.write() as connection:
            row = self._task(connection, task_id)
            self._expect(row, expected_version, expected_nonce)
            self._check_exit(row, exit_evidence)
            if row["state"] == "FINALIZING":
                if row["exit_code"] != exit_code:
                    raise Conflict("Finalizing exit evidence conflicts with its recorded exit code")
                return self._task_dto(row)
            require_transition(row["state"], "FINALIZING")
            payload = json.loads(row["payload_json"])
            payload["finalizing_exit"] = {"exit_code": exit_code, "evidence": exit_evidence.model_dump(mode="json")}
            if row["run_id"]:
                connection.execute("UPDATE runs SET status='FINALIZING' WHERE id=?", (row["run_id"],))
            return self._update(connection, row, {"state": "FINALIZING", "phase": "finalizing", "exit_code": exit_code,
                                "payload_json": _json(payload)}, "task.state_changed",
                                {"from": row["state"], "to": "FINALIZING", "reason": "execution_ended",
                                 "exit_code": exit_code, "exit_evidence": exit_evidence.model_dump(mode="json")})

    @staticmethod
    def _check_exit(row, evidence):
        if evidence is None:
            raise Conflict("Verified process-tree exit evidence is required")
        evidence = ReleaseEvidence.model_validate(evidence.model_dump(mode="json"))
        if evidence.kind != "exited" or (evidence.attempt_nonce, evidence.pid, evidence.process_create_time) != (row["attempt_nonce"], row["worker_pid"], row["process_create_time"]):
            raise Conflict("Exit evidence does not match the recorded attempt and process identity")

    @staticmethod
    def _check_unlaunched(row, evidence):
        evidence = ReleaseEvidence.model_validate(evidence.model_dump(mode="json"))
        if evidence.kind != "never_spawned" or evidence.attempt_nonce != row["attempt_nonce"]:
            raise Conflict("Unlaunched evidence does not match the reserved attempt")
        if row["worker_pid"] is not None or row["worker_identity_json"] != "{}" or row["last_source_seq"] or row["ingest_byte_offset"] or row["state"] not in {"QUEUED", "FAILED", "CANCELLED"}:
            raise Conflict("Recorded execution evidence contradicts never_spawned")

    def release_resource(self, task_id: str, *, expected_version: int, evidence: ReleaseEvidence) -> TaskDTO:
        evidence = ReleaseEvidence.model_validate(evidence.model_dump(mode="json"))
        with self.database.write() as connection:
            row = self._task(connection, task_id)
            self._expect(row, expected_version, evidence.attempt_nonce)
            if row["reserved_resource"] is None:
                raise Conflict("Task has no reservation")
            values = {"reserved_resource": None}
            if evidence.kind == "exited":
                self._check_exit(row, evidence)
            else:
                self._check_unlaunched(row, evidence)
                values.update(attempt_nonce=None, launch_digest=None, event_generation="")
                payload = json.loads(row["payload_json"])
                for key in ("prepared_launch", "spawn_intent", "spawn_identity"):
                    payload.pop(key, None)
                values["payload_json"] = _json(payload)
            return self._update(connection, row, values, "task.resource_released",
                                {"resource": row["reserved_resource"], "evidence": evidence.model_dump(mode="json")})

    def register_artifact(self, artifact: ArtifactRecord) -> str:
        artifact = ArtifactRecord.model_validate(artifact.model_dump(mode="json"))
        relative = self.database.workspace.resolve(artifact.path, for_write=True).relative_to(self.database.workspace.root)
        canonical_path = os.path.normcase(relative.as_posix()).replace("\\", "/")
        with self.database.write() as connection:
            if artifact.task_id:
                if self._task(connection, artifact.task_id)["run_id"] != artifact.run_id:
                    raise Conflict("Artifact Task and Run do not match")
            values = artifact.model_dump(exclude={"metadata", "bundle_manifest"})
            values.update(path=canonical_path, pinned=int(artifact.pinned), metadata_json=_json(artifact.metadata),
                          bundle_manifest_json=_json(artifact.bundle_manifest), created_at=_now())
            _insert(connection, "artifacts", values)
        return artifact.id

    @staticmethod
    def insert_metric(connection: sqlite3.Connection, metric: MetricRecord) -> None:
        """Importer primitive: caller owns SAME transaction as event and cursor.

        Does not commit or ingest JSONL. The P1-05 importer will batch these
        with event insertion/cursor advancement; standalone metric commits
        would break that future atomic projection boundary.
        """
        metric = MetricRecord.model_validate(metric.model_dump(mode="json"))
        if not connection.in_transaction:
            raise RepositoryError("Metric projection requires an active write transaction")
        event = connection.execute("SELECT e.type,t.run_id FROM task_events e JOIN tasks t ON t.id=e.task_id WHERE e.id=?",
                                   (metric.event_id,)).fetchone()
        if event is None or event["type"] != "metric.batch" or event["run_id"] != metric.run_id:
            raise Conflict("Metric event must belong to the same Run")
        _insert(connection, "metrics", metric.model_dump())

    def list_events(self, task_id: str, *, after_id: int = 0, limit: int = 100) -> list[EventEnvelope]:
        TypeAdapter(NonNegativeInt).validate_python(after_id)
        if type(limit) is not int or not 1 <= limit <= 1000:
            raise ValueError("Event limit must be from 1 to 1000")
        with self.database.read() as connection:
            task = self._task(connection, task_id)
            rows = connection.execute("SELECT * FROM task_events WHERE task_id=? AND id>? ORDER BY id LIMIT ?",
                                      (task_id, after_id, limit)).fetchall()
            return [EventEnvelope(event_id=row["id"], type=row["type"], task_id=task_id, run_id=task["run_id"],
                                  timestamp=row["created_at"], payload=json.loads(row["payload_json"])) for row in rows]
