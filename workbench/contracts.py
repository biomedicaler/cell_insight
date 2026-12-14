"""Version 1 Workbench DTOs and file protocols; no Pipeline/model imports.

These are data contracts, not an executor, state machine or persistence layer.
Cross-record ownership, lifecycle transitions and OS evidence belong to later
services. In particular a result file never proves that a process has exited.
"""
from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum
import math
from pathlib import PurePosixPath, PureWindowsPath
import re
from typing import Annotated, Literal
from uuid import UUID

from pydantic import (AfterValidator, BaseModel, BeforeValidator, ConfigDict, Field,
                      JsonValue, StrictBool, StrictInt, StrictStr, model_validator)

PROTOCOL_VERSION = 1


def _uuid(value: str) -> str:
    if str(UUID(value)) != value:
        raise ValueError("Use a canonical lowercase UUID string")
    return value


def _utc(value: str) -> str:
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError as error:
        raise ValueError("Expected an ISO-8601 timestamp") from error
    if parsed.tzinfo is None or parsed.utcoffset() is None:
        raise ValueError("A timezone is required")
    return parsed.astimezone(timezone.utc).isoformat().replace("+00:00", "Z")


def _absolute_path(value: str) -> str:
    # Lexical only: paths.py owns resolution and the allowed-root boundary.
    # Reject ambiguous paths before storing a protocol, without touching disk.
    if not value or any(ord(char) < 32 for char in value):
        raise ValueError("Expected an absolute path without control characters")
    path = PureWindowsPath(value) if PureWindowsPath(value).drive else PurePosixPath(value)
    if not path.is_absolute() or ".." in path.parts:
        raise ValueError("Expected an absolute path without parent traversal")
    return value


def _json(value: object) -> object:
    def visit(item: object, depth: int) -> None:
        if depth > 32:
            raise ValueError("JSON nesting exceeds 32 levels")
        if item is None or type(item) in (str, bool, int):
            return
        if type(item) is float and math.isfinite(item):
            return
        if type(item) is list:
            for child in item:
                visit(child, depth + 1)
            return
        if type(item) is dict and all(type(key) is str for key in item):
            for child in item.values():
                visit(child, depth + 1)
            return
        raise ValueError("Only finite JSON values with string object keys are allowed")
    visit(value, 0)
    if type(value) is not dict:
        raise ValueError("Expected a JSON object")
    return value


def _create_time(value: str) -> str:
    if not re.fullmatch(r"[1-9][0-9]{0,19}", value) or int(value) > 2**64 - 1:
        raise ValueError("Expected an exact positive Windows FILETIME decimal string")
    return value


UUIDString = Annotated[StrictStr, AfterValidator(_uuid)]
UTCTimestamp = Annotated[StrictStr, AfterValidator(_utc)]
AbsolutePathString = Annotated[StrictStr, AfterValidator(_absolute_path)]
SHA256 = Annotated[StrictStr, Field(pattern=r"^[0-9a-f]{64}$")]
CreateTime = Annotated[StrictStr, AfterValidator(_create_time)]
PositiveInt = Annotated[StrictInt, Field(gt=0)]
NonNegativeInt = Annotated[StrictInt, Field(ge=0)]
Text = Annotated[StrictStr, Field(min_length=1)]
JSONObject = Annotated[dict[str, JsonValue], BeforeValidator(_json)]
TaskPhase = Literal["initializing", "preflight", "training", "validating", "predicting", "stopping", "finalizing"]


class TaskState(str, Enum):
    CREATED = "CREATED"
    PREFLIGHT = "PREFLIGHT"
    QUEUED = "QUEUED"
    RUNNING = "RUNNING"
    FINALIZING = "FINALIZING"
    COMPLETED = "COMPLETED"
    FAILED = "FAILED"
    CANCELLED = "CANCELLED"
    INTERRUPTED = "INTERRUPTED"


class TaskKind(str, Enum):
    TRAIN = "train"
    ASSET_PREPARE = "asset_prepare"


class RunKind(str, Enum):
    TRAIN = "train"


class StopMode(str, Enum):
    BOUNDARY = "boundary"
    FORCE = "force"


class ExecutionOutcome(str, Enum):
    SUCCESS = "success"
    FAILED = "failed"
    CANCELLED = "cancelled"
    INTERRUPTED = "interrupted"


class Contract(BaseModel):
    model_config = ConfigDict(extra="forbid", validate_default=True, allow_inf_nan=False)


class VersionedContract(Contract):
    schema_version: Literal[1] = PROTOCOL_VERSION

    @model_validator(mode="before")
    @classmethod
    def exact_version(cls, data):
        if isinstance(data, dict) and "schema_version" in data:
            if type(data["schema_version"]) is not int or data["schema_version"] != PROTOCOL_VERSION:
                raise ValueError("Unsupported protocol version; expected integer 1")
        return data


class ErrorDetail(Contract):
    path: StrictStr = ""
    code: Text
    message: Text
    related_paths: list[StrictStr] = Field(default_factory=list)


class ProtocolError(Contract):
    code: Text
    message: Text
    details: list[ErrorDetail] = Field(default_factory=list)


class ErrorResponse(ProtocolError):
    request_id: Annotated[StrictStr, Field(min_length=1, max_length=128)]


class ResourceRequest(Contract):
    requires_gpu: StrictBool = False
    gpu_uuid: UUIDString | None = None

    @model_validator(mode="after")
    def gpu_identity(self):
        if self.requires_gpu != (self.gpu_uuid is not None):
            raise ValueError("GPU requests require a GPU UUID; CPU requests must not include one")
        return self

    @property
    def resource_key(self) -> str:
        return f"gpu:{self.gpu_uuid}" if self.requires_gpu else "cpu:heavy"


class TaskDTO(VersionedContract):
    allowed_actions: list[Literal['submit','cancel','stop','force_stop','retry']] = Field(default_factory=list)
    id: UUIDString
    run_id: UUIDString | None
    kind: TaskKind
    state: TaskState
    version: PositiveInt = 1
    priority: StrictInt = 0
    phase: TaskPhase | None = None
    health: Literal["unknown", "healthy", "unresponsive", "blocked"] = "unknown"
    resource: ResourceRequest = Field(default_factory=ResourceRequest)
    reserved_resource: StrictStr | None = None
    attempt_nonce: UUIDString | None = None
    created_at: UTCTimestamp
    updated_at: UTCTimestamp
    queued_at: UTCTimestamp | None = None
    started_at: UTCTimestamp | None = None
    finished_at: UTCTimestamp | None = None
    stop_request_id: UUIDString | None = None
    stop_mode: StopMode | None = None
    stop_requested_at: UTCTimestamp | None = None
    stop_seen_at: UTCTimestamp | None = None
    stop_ack_at: UTCTimestamp | None = None

    @model_validator(mode="after")
    def ownership(self):
        actions = []
        if self.state == TaskState.CREATED:
            actions.append('submit')
        if self.state in {TaskState.CREATED, TaskState.PREFLIGHT, TaskState.QUEUED} and not self.stop_request_id:
            actions.append('cancel')
        if self.state in {TaskState.QUEUED, TaskState.RUNNING} and self.attempt_nonce:
            if not self.stop_request_id:
                actions.append('stop')
            if self.stop_mode != StopMode.FORCE:
                actions.append('force_stop')
        if self.kind == TaskKind.TRAIN and self.state in {TaskState.COMPLETED,TaskState.FAILED,TaskState.CANCELLED,TaskState.INTERRUPTED}:
            actions.append('retry')
        self.allowed_actions = actions
        if (self.kind == TaskKind.TRAIN) != (self.run_id is not None):
            raise ValueError("A train task requires a Run; asset_prepare must not have a Run")
        if self.reserved_resource is not None and self.reserved_resource != self.resource.resource_key:
            raise ValueError("Reservation does not match the requested CPU/GPU resource")
        stop_fields = (self.stop_request_id, self.stop_mode, self.stop_requested_at)
        if any(value is not None for value in stop_fields) and any(value is None for value in stop_fields):
            raise ValueError("A stop request needs request_id, mode and requested_at together")
        if (self.stop_seen_at is not None or self.stop_ack_at is not None) and self.stop_request_id is None:
            raise ValueError("Stop observations require a stop request")
        if self.stop_ack_at is not None and self.stop_mode == StopMode.FORCE:
            raise ValueError("OS force termination must not fabricate a safe-boundary acknowledgement")
        return self


class RunDTO(VersionedContract):
    id: UUIDString
    experiment_id: UUIDString
    kind: RunKind = RunKind.TRAIN
    status: TaskState
    model_name: Text
    pipeline_type: Text
    parent_run_id: UUIDString | None = None
    resume_artifact_id: UUIDString | None = None
    input_config: JSONObject = Field(default_factory=dict)
    resolved_config: JSONObject = Field(default_factory=dict)
    provenance: JSONObject = Field(default_factory=dict)
    input_snapshot: JSONObject = Field(default_factory=dict)
    schema_hash: SHA256 | None = None
    config_digest: SHA256 | None = None
    source_revision: Text | None = None
    environment: JSONObject = Field(default_factory=dict)
    summary: JSONObject = Field(default_factory=dict)
    pipeline_run_id: Text | None = None
    run_dir: AbsolutePathString | None = None
    created_at: UTCTimestamp
    started_at: UTCTimestamp | None = None
    finished_at: UTCTimestamp | None = None
    archived_at: UTCTimestamp | None = None

    @model_validator(mode="after")
    def lineage(self):
        if self.parent_run_id == self.id:
            raise ValueError("A Run cannot be its own parent")
        if (self.pipeline_run_id is None) != (self.run_dir is None):
            raise ValueError("Bind pipeline_run_id and run_dir together after Pipeline creates them")
        return self


PersistentEventType = Literal[
    "worker.ready", "task.state_changed", "task.progress", "task.health_changed",
    "task.stop_requested", "task.stop_seen", "task.stop_acknowledged", "run.created",
    "run.bound", "metric.batch", "artifact.committed", "artifact.unavailable",
    "task.resource_reserved", "task.resource_released",
]
EphemeralEventType = Literal["resource.sample", "log.available", "stream.gap", "resync_required"]
WorkerEventType = Literal[
    "worker.ready", "task.progress", "task.stop_seen", "task.stop_acknowledged",
    "run.bound", "metric.batch", "artifact.committed", "artifact.unavailable",
]


class EventEnvelope(VersionedContract):
    """API delivery envelope; event_id is the committed SQLite replay cursor."""
    event_id: PositiveInt | None
    type: PersistentEventType | EphemeralEventType
    task_id: UUIDString | None = None
    run_id: UUIDString | None = None
    timestamp: UTCTimestamp
    ephemeral: StrictBool = False
    payload: JSONObject = Field(default_factory=dict)

    @model_validator(mode="after")
    def cursor_scope(self):
        ephemeral_types = {"resource.sample", "log.available", "stream.gap", "resync_required"}
        if self.ephemeral:
            if self.event_id is not None or self.type not in ephemeral_types:
                raise ValueError("Ephemeral notifications must not claim a persisted event cursor")
        elif self.event_id is None or self.task_id is None or self.type in ephemeral_types:
            raise ValueError("Persisted events require event_id and task_id and a persistent event type")
        if self.run_id is not None and self.task_id is None:
            raise ValueError("Run-scoped events require their owning task_id")
        if self.type in {"run.created", "run.bound", "metric.batch"} and self.run_id is None:
            raise ValueError("Run and metric events require a run_id")
        return self


class AttemptContract(VersionedContract):
    # Disk/JSONL inputs must declare a version. API DTO constructors can retain
    # the v1 default, but unversioned Worker evidence is never silently upgraded.
    schema_version: Literal[1] = Field(...)
    task_id: UUIDString
    run_id: UUIDString | None
    attempt_nonce: UUIDString


class WorkerEvent(AttemptContract):
    """JSONL record; only the importer assigns a database event_id later."""
    source_seq: PositiveInt
    type: WorkerEventType
    timestamp: UTCTimestamp
    payload: JSONObject = Field(default_factory=dict)

    @model_validator(mode="after")
    def run_scope(self):
        if self.type in {"run.bound", "metric.batch"} and self.run_id is None:
            raise ValueError("Run and metric events require a run_id")
        return self


class LaunchFile(AttemptContract):
    """Backend-owned specification, never an API request for arbitrary execution.

    kind selects a fixed future executor. No argv/shell/module/environment fields
    are accepted. paths.py must independently resolve every path before use.
    launch_digest is computed over the canonical specification excluding itself.
    """
    kind: TaskKind
    created_at: UTCTimestamp
    executable: AbsolutePathString
    cwd: AbsolutePathString
    task_dir: AbsolutePathString
    submission_path: AbsolutePathString
    resource: ResourceRequest
    config_digest: SHA256 | None = None
    launch_digest: SHA256

    @model_validator(mode="after")
    def launch_ownership(self):
        if (self.kind == TaskKind.TRAIN) != (self.run_id is not None):
            raise ValueError("A train launch requires a Run; asset_prepare must not have one")
        if self.kind == TaskKind.TRAIN and self.config_digest is None:
            raise ValueError("Train launch requires a resolved configuration digest")
        return self


class IdentityFile(AttemptContract):
    pid: PositiveInt
    process_create_time: CreateTime
    executable: AbsolutePathString
    cwd: AbsolutePathString
    launch_digest: SHA256
    created_at: UTCTimestamp
    host_boot_id: Text | None = None


class HeartbeatFile(AttemptContract):
    pid: PositiveInt
    heartbeat_seq: PositiveInt
    last_source_seq: NonNegativeInt
    timestamp: UTCTimestamp
    phase: TaskPhase | None = None


class ControlFile(AttemptContract):
    request_id: UUIDString
    action: Literal["start", "stop"]
    requested_at: UTCTimestamp
    mode: StopMode | None = None
    save_checkpoint: StrictBool | None = None

    @model_validator(mode="after")
    def control_shape(self):
        if self.action == "start":
            if self.mode is not None or self.save_checkpoint is not None:
                raise ValueError("Start authorization does not carry stop options")
        elif self.mode is None or self.save_checkpoint is None:
            raise ValueError("Stop requests require explicit mode and save_checkpoint")
        elif self.mode == StopMode.FORCE and self.save_checkpoint:
            raise ValueError("Force termination cannot promise to save a checkpoint")
        return self


class ControlAck(AttemptContract):
    request_id: UUIDString
    action: Literal["start", "stop"]
    stage: Literal["seen", "applied", "rejected", "too_late"]
    timestamp: UTCTimestamp
    mode: StopMode | None = None
    checkpoint_artifact_id: UUIDString | None = None
    checkpoint_status: Literal["saved", "not_requested", "not_started", "checkpoint_disabled"] | None = None
    reason: Text | None = None

    @model_validator(mode="after")
    def acknowledgement(self):
        if (self.action == "stop") != (self.mode is not None):
            raise ValueError("Only stop acknowledgements carry a stop mode")
        if self.action == "stop" and self.mode == StopMode.FORCE and self.stage == "applied":
            raise ValueError("Force-stop evidence belongs to the OS controller, not a Worker safe-stop ack")
        if self.checkpoint_artifact_id is not None and not (
            self.action == "stop" and self.mode == StopMode.BOUNDARY and self.stage == "applied"
        ):
            raise ValueError("A checkpoint acknowledgement requires an applied boundary stop")
        if self.checkpoint_status is not None:
            if not (self.action == "stop" and self.mode == StopMode.BOUNDARY and self.stage == "applied"):
                raise ValueError("Checkpoint status requires an applied boundary stop")
            if (self.checkpoint_status == "saved") != (self.checkpoint_artifact_id is not None):
                raise ValueError("Saved status and checkpoint identity must agree")
        return self


class ResultFile(AttemptContract):
    outcome: ExecutionOutcome
    finished_at: UTCTimestamp
    cleanup_complete: StrictBool
    final_source_seq: NonNegativeInt
    pipeline_run_id: Text | None = None
    run_dir: AbsolutePathString | None = None
    completion_reason: Text | None = None
    error: ProtocolError | None = None
    stop_request_id: UUIDString | None = None
    stop_ack_at: UTCTimestamp | None = None

    @model_validator(mode="after")
    def result_evidence(self):
        if self.outcome in (ExecutionOutcome.SUCCESS, ExecutionOutcome.CANCELLED) and not self.cleanup_complete:
            raise ValueError("Success or acknowledged cancellation requires completed cleanup")
        if self.outcome == ExecutionOutcome.SUCCESS and (self.error is not None or self.stop_ack_at is not None):
            raise ValueError("Success cannot contain an execution error or an applied cancellation")
        if self.outcome == ExecutionOutcome.CANCELLED and (self.stop_request_id is None or self.stop_ack_at is None):
            raise ValueError("Worker cancellation requires the applied stop request and acknowledgement time")
        if self.stop_ack_at is not None and self.stop_request_id is None:
            raise ValueError("Stop acknowledgement requires a request identity")
        if (self.pipeline_run_id is None) != (self.run_dir is None):
            raise ValueError("Pipeline run identity and directory must be bound together")
        if self.run_id is None and self.pipeline_run_id is not None:
            raise ValueError("An asset_prepare result must not bind a Pipeline Run")
        if self.outcome == ExecutionOutcome.SUCCESS and self.run_id is not None and self.pipeline_run_id is None:
            raise ValueError("A successful train result must bind its created Pipeline Run")
        return self


PROTOCOL_MODELS = {
    "task": TaskDTO, "run": RunDTO, "event": EventEnvelope, "worker_event": WorkerEvent,
    "launch": LaunchFile, "identity": IdentityFile, "heartbeat": HeartbeatFile,
    "control": ControlFile, "control_ack": ControlAck, "result": ResultFile,
}


def protocol_schemas() -> dict[str, dict]:
    """Export protocol schemas only; training rules remain in Python config."""
    return {name: model.model_json_schema() for name, model in PROTOCOL_MODELS.items()}
