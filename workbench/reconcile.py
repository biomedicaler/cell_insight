"""Read-only attempt evidence for the Supervisor; never launches or writes DB.

An immutable Worker result is not a process-exit proof. This inspector checks
the registered process incarnation first and inspects the exact named Job only
after the root is known gone. Ambiguous launch/identity evidence stays blocked.
Event scanning checks a final file's integrity only; P1-05 owns DB ingestion.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from datetime import datetime, timezone
import json
import math
from pathlib import Path
from typing import Literal

from pydantic import TypeAdapter

from .contracts import (AttemptContract, ControlAck, ControlFile, HeartbeatFile,
                        IdentityFile, JSONObject, LaunchFile, ProtocolError,
                        ResourceRequest, ResultFile, TaskState, UTCTimestamp,
                        UUIDString, WorkerEvent)
from .processes.identity import ProcessState, inspect_worker
from .processes.windows import job_tree_exited
from .repository import ReleaseEvidence
from .worker_io import (AttemptFiles, MAX_JSON_BYTES, ProtocolIOError,
                        _object_pairs, _reject_constant, launch_digest)


class _ExecutionClaim(AttemptContract):
    request_id: UUIDString
    claimed_at: UTCTimestamp


@dataclass(frozen=True)
class AttemptObservation:
    status: Literal["unlaunched", "live", "exited", "blocked"]
    launch: LaunchFile | None = None
    identity: IdentityFile | None = None
    ready: bool = False
    process_state: ProcessState | None = None
    health: Literal["unknown", "healthy", "unresponsive", "blocked"] = "unknown"
    heartbeat: HeartbeatFile | None = None
    result: ResultFile | None = None
    release_evidence: ReleaseEvidence | None = None
    terminal_state: TaskState | None = None
    error: ProtocolError | None = None
    stop_seen: ControlAck | None = None
    stop_ack: ControlAck | None = None
    events_complete: bool = False


def _error(code, message):
    return ProtocolError(code=code, message=message)


def _blocked(observation, reason):
    return replace(observation, status="blocked", health="blocked",
                   terminal_state=None, release_evidence=None,
                   error=_error("RECONCILE_BLOCKED", reason))


def _object(encoded):
    value = json.loads(encoded) if isinstance(encoded, str) else encoded
    return TypeAdapter(JSONObject).validate_python(value)


def _same_paths(left, right):
    return Path(left) == Path(right)


def _check_identity(identity, launch):
    if any(getattr(identity, field) != getattr(launch, field)
           for field in ("task_id", "run_id", "attempt_nonce", "launch_digest")):
        raise ProtocolIOError("Worker identity differs from its registered launch")
    if not _same_paths(identity.executable, launch.executable) or not _same_paths(identity.cwd, launch.cwd):
        raise ProtocolIOError("Worker identity paths differ from its registered launch")


def _registered_identity(row, payload, launch):
    encoded = _object(row.get("worker_identity_json", "{}"))
    if not encoded:
        encoded = payload.get("spawn_identity")
    if encoded is None or encoded == {}:
        if row.get("worker_pid") is not None:
            raise ProtocolIOError("PID exists without a complete registered process identity")
        return None
    identity = IdentityFile.model_validate(encoded)
    _check_identity(identity, launch)
    for column, field in (("worker_pid", "pid"), ("process_create_time", "process_create_time"),
                          ("executable", "executable"), ("cwd", "cwd")):
        if row.get(column) is not None and row[column] != getattr(identity, field):
            raise ProtocolIOError("Task columns and registered process identity disagree")
    return identity


def _controls(payload, launch):
    controls = {}
    encoded = payload.get("control_requests", {})
    if not isinstance(encoded, dict):
        raise ProtocolIOError("Persisted control history is malformed")
    values = list(encoded.items())
    if payload.get("start_control") is not None:
        start = ControlFile.model_validate(payload["start_control"])
        if start.action != "start":
            raise ProtocolIOError("Persisted start authorization is not a start request")
        values.append((start.request_id, start.model_dump(mode="json")))
    for request_id, value in values:
        control = ControlFile.model_validate(value)
        if (request_id != control.request_id or
                any(getattr(control, field) != getattr(launch, field) for field in ("task_id", "run_id", "attempt_nonce"))):
            raise ProtocolIOError("Persisted control history has a wrong attempt identity")
        if request_id in controls and controls[request_id] != control:
            raise ProtocolIOError("Persisted control identity has conflicting payloads")
        controls[request_id] = control
    return controls


def _check_controls(files, launch, controls, row):
    for control in files.read_controls():
        if control.request_id not in controls or controls[control.request_id] != control:
            raise ProtocolIOError("Disk control is not a persisted authorization")
    claim = files.read_model("execution.claim", _ExecutionClaim, missing_ok=True)
    if claim is not None:
        request = controls.get(claim.request_id)
        if request is None or request.action != "start":
            raise ProtocolIOError("Execution claim has no persisted start authorization")
    seen = applied = None
    current = controls.get(row.get("stop_request_id"))
    if current is not None:
        seen = _read_ack(files, current, "seen")
        applied = _read_ack(files, current, "applied")
    return claim, seen, applied


def _read_ack(files, control, stage):
    ack = files.read_model(f"ack/{control.request_id}.{stage}.json", ControlAck, missing_ok=True)
    if ack is not None and (ack.request_id != control.request_id or ack.action != control.action
                            or ack.mode != control.mode or ack.stage != stage):
        raise ProtocolIOError("Control acknowledgement does not match its request")
    return ack


def _final_events(files, launch, final_sequence):
    """Streaming, bounded-line validation without importing/projection writes."""
    path = files.path("events.jsonl")
    if not path.exists():
        if final_sequence == 0:
            return
        raise ProtocolIOError("Final result references a missing event stream")
    sequence = 0
    with path.open("rb") as stream:
        while True:
            line = stream.readline(MAX_JSON_BYTES + 1)
            if not line:
                break
            if len(line) > MAX_JSON_BYTES or not line.endswith(b"\n"):
                raise ProtocolIOError("Final event stream has an oversized or torn line")
            value = json.loads(line.decode("utf-8"), object_pairs_hook=_object_pairs,
                               parse_constant=_reject_constant)
            event = WorkerEvent.model_validate(value)
            sequence += 1
            if event.source_seq != sequence or any(getattr(event, field) != getattr(launch, field)
                                                  for field in ("task_id", "run_id", "attempt_nonce")):
                raise ProtocolIOError("Final event sequence or scope is inconsistent")
            if sequence > final_sequence:
                raise ProtocolIOError("Event stream extends beyond the final result cursor")
    if sequence != final_sequence:
        raise ProtocolIOError("Final event cursor does not match the complete stream")


def _valid_force_receipt(payload, controls, identity):
    receipt = payload.get("force_termination")
    if receipt is None:
        return False
    if not isinstance(receipt, dict):
        raise ProtocolIOError("Force termination receipt is malformed")
    request = controls.get(receipt.get("request_id"))
    if request is None or request.action != "stop" or request.mode.value != "force":
        raise ProtocolIOError("Force termination receipt has no persisted force request")
    if (receipt.get("attempt_nonce"), receipt.get("pid"), receipt.get("process_create_time")) != (
            identity.attempt_nonce, identity.pid, identity.process_create_time):
        raise ProtocolIOError("Force termination receipt differs from the registered incarnation")
    TypeAdapter(UTCTimestamp).validate_python(receipt.get("terminated_at"))
    return True


def inspect_attempt(row, workspace, *, owned_exit_code=None, now=None,
                    heartbeat_timeout: float = 10.0, validate_events=True) -> AttemptObservation:
    """Inspect a trusted task row; never mutate state or decide to spawn.

    owned_exit_code is only from this backend's original Popen.poll()/handle,
    never a caller-supplied PID lookup or result-file field. A terminal_state is
    an evidence-based proposal; Supervisor still owns transactional lifecycle,
    artifact policy and resource release. Real Pipeline artifact verification
    remains a later adapter obligation, not inferred from a valid result shape.
    """
    if owned_exit_code is not None and type(owned_exit_code) is not int:
        raise ValueError("Owned process exit code must be an integer or unknown")
    if type(heartbeat_timeout) not in (int, float) or not math.isfinite(heartbeat_timeout) or heartbeat_timeout <= 0:
        raise ValueError("Heartbeat timeout must be finite and positive")
    now = datetime.now(timezone.utc) if now is None else now
    if not isinstance(now, datetime) or now.tzinfo is None:
        raise ValueError("Observation time must be an aware datetime")
    timestamp = now.astimezone(timezone.utc).isoformat().replace("+00:00", "Z")
    row = dict(row)
    observation = AttemptObservation("blocked", health="blocked")
    if row.get("attempt_nonce") is None:
        return AttemptObservation("unlaunched")
    try:
        payload = _object(row["payload_json"])
        launch = LaunchFile.model_validate(payload["prepared_launch"])
        observation = replace(observation, launch=launch)
        if any(getattr(launch, field) != row.get(column) for field, column in
               (("task_id", "id"), ("run_id", "run_id"), ("attempt_nonce", "attempt_nonce"),
                ("launch_digest", "launch_digest"), ("kind", "kind"))):
            raise ProtocolIOError("Prepared launch differs from the reserved Task")
        if launch.launch_digest != launch_digest(launch):
            raise ProtocolIOError("Persisted launch digest is inconsistent")
        if ResourceRequest.model_validate(payload["resource"]) != launch.resource:
            raise ProtocolIOError("Prepared launch resource differs from the submitted resource")
        files = AttemptFiles(workspace, row["id"], row["attempt_nonce"])
        if Path(launch.task_dir) != files.directory or Path(launch.submission_path) != files.path("submission.json"):
            raise ProtocolIOError("Persisted launch paths escape the attempt directory")
        registered = _registered_identity(row, payload, launch)
        spawn_intent = payload.get("spawn_intent")
        if spawn_intent is not None:
            if (not isinstance(spawn_intent, dict)
                    or spawn_intent.get("attempt_nonce") != launch.attempt_nonce
                    or spawn_intent.get("launch_digest") != launch.launch_digest):
                raise ProtocolIOError("Persisted spawn intent does not match the reserved launch")
            TypeAdapter(UTCTimestamp).validate_python(spawn_intent.get("created_at"))
        disk_launch = files.path("launch.json").exists()
        claim = files.read_model("worker.claim", IdentityFile, missing_ok=True, check_scope=False)
        ready_identity = files.read_model("identity.json", IdentityFile, missing_ok=True, check_scope=False)
        evidence_present = any(value is not None for value in (registered, claim, ready_identity))
        evidence_present = evidence_present or files.path("execution.claim").exists() or files.path("result.json").exists()
        finalization = payload.get("finalization", {})
        if not isinstance(finalization, dict):
            raise ProtocolIOError("Persisted finalization evidence is malformed")
        final_exit = finalization.get("exit_evidence")
        if final_exit is not None and row.get("state") in {"COMPLETED", "FAILED", "CANCELLED", "INTERRUPTED"}:
            final_exit = ReleaseEvidence.model_validate(final_exit)
            if final_exit.kind == "never_spawned":
                if evidence_present or final_exit.attempt_nonce != launch.attempt_nonce:
                    raise ProtocolIOError("Never-spawned finalization conflicts with observed Worker evidence")
                # An original backend can prove synchronous CreateProcess
                # rejection even though it already committed the spawn fence.
                # A crash after terminal commit must not strand that slot.
                return replace(observation, status="unlaunched", health="unknown", release_evidence=final_exit)
        if spawn_intent is None and not evidence_present:
            # begin_spawn is a durable DB gate before Popen. Prepared launch
            # files alone are not evidence of spawning under that protocol.
            return replace(observation, status="unlaunched", health="unknown",
                           release_evidence=ReleaseEvidence(attempt_nonce=launch.attempt_nonce,
                               kind="never_spawned", checked_at=timestamp,
                               reason="No persisted spawn intent or Worker evidence"))
        if not disk_launch or files.load_launch() != launch:
            raise ProtocolIOError("Disk launch is missing or differs from persisted launch intent")
        files.read_submission(launch)
        for candidate in (registered, claim, ready_identity):
            if candidate is not None:
                _check_identity(candidate, launch)
        identity = registered or claim or ready_identity
        if identity is None:
            return _blocked(observation, "Spawn intent exists but no registered or claimed process identity is available")
        # A claim may bridge spawn->PID persistence, but any contradictory
        # incarnation is rejected rather than adopting the newest disk PID.
        for candidate in (claim, ready_identity):
            if candidate is not None:
                for field in ("pid", "process_create_time", "executable", "cwd", "host_boot_id"):
                    left, right = getattr(candidate, field), getattr(identity, field)
                    if (not _same_paths(left, right) if field in {"executable", "cwd"} else left != right):
                        raise ProtocolIOError("Worker files disagree with the registered process incarnation")
        observation = replace(observation, identity=identity, ready=ready_identity is not None)
        process = inspect_worker(identity, registered or identity, launch)
        observation = replace(observation, process_state=process.state)
        if process.state == ProcessState.UNKNOWN:
            return _blocked(observation, "The registered process cannot be inspected safely")
        if process.state == ProcessState.MATCHED and owned_exit_code is not None:
            return _blocked(observation, "Owned process exit evidence contradicts a live incarnation")
        controls = _controls(payload, launch)
    except (OSError, ValueError, TypeError, KeyError, ProtocolIOError) as error:
        return _blocked(observation, "Attempt identity or launch evidence is invalid: " + type(error).__name__)

    if process.state == ProcessState.MATCHED:
        observation = replace(observation, status="live", health="unknown")
        try:
            _, seen, applied = _check_controls(files, launch, controls, row)
            heartbeat = files.read_model("heartbeat.json", HeartbeatFile, missing_ok=True)
            if heartbeat is not None and heartbeat.pid != identity.pid:
                raise ProtocolIOError("Heartbeat PID differs from the registered Worker")
            stamp = heartbeat.timestamp if heartbeat else identity.created_at
            age = (now - datetime.fromisoformat(stamp.replace("Z", "+00:00"))).total_seconds()
            health = "healthy" if heartbeat is not None and -1 <= age <= heartbeat_timeout else "unresponsive" if age > heartbeat_timeout else "unknown"
            result = files.read_model("result.json", ResultFile, missing_ok=True)
            return replace(observation, heartbeat=heartbeat, health=health, result=result, stop_seen=seen, stop_ack=applied)
        except (OSError, ValueError, TypeError, ProtocolIOError):
            return _blocked(observation, "Live Worker protocol evidence is invalid or temporarily unreadable")

    # EXITED or MISMATCH both prove the registered incarnation is gone. A new
    # occupant of its PID is never controlled or treated as this Worker's tree.
    tree_exited = job_tree_exited(launch.task_id, launch.attempt_nonce)
    if tree_exited is not True:
        return _blocked(observation, "The registered root is gone but complete Job exit remains unconfirmed")
    release = ReleaseEvidence(attempt_nonce=launch.attempt_nonce, kind="exited", checked_at=timestamp,
                              reason="Registered root incarnation exited and its exact Job has no members",
                              pid=identity.pid, process_create_time=identity.process_create_time,
                              root_exited=True, children_exited=True)
    observation = replace(observation, status="exited", health="unknown", release_evidence=release)
    try:
        execution_claim, seen, applied = _check_controls(files, launch, controls, row)
        observation = replace(observation, stop_seen=seen, stop_ack=applied)
        result = files.read_model("result.json", ResultFile, missing_ok=True)
        if result is None:
            if _valid_force_receipt(payload, controls, identity):
                return replace(observation, terminal_state=TaskState.CANCELLED)
            target = TaskState.FAILED if owned_exit_code is not None or row.get("state") == "QUEUED" else TaskState.INTERRUPTED
            return replace(observation, terminal_state=target,
                           error=_error("LAUNCH_ENDED" if row.get("state") == "QUEUED" else "MISSING_RESULT",
                                        "Worker exited without a complete final result"))
        observation = replace(observation, result=result)
        if validate_events:
            _final_events(files, launch, result.final_source_seq)
            observation = replace(observation, events_complete=True)
        if owned_exit_code not in (None, 0) and result.outcome.value in {"success", "cancelled"}:
            raise ProtocolIOError("Nonzero owned exit code contradicts successful/cancelled result")
        if result.outcome.value == "success":
            if execution_claim is None or payload.get("start_control") is None or row.get("state") not in {"RUNNING", "FINALIZING", "COMPLETED"}:
                raise ProtocolIOError("Success result has no durable start/execution authorization")
            return replace(observation, terminal_state=TaskState.COMPLETED)
        if result.outcome.value == "cancelled":
            request = controls.get(result.stop_request_id)
            if request is None or request.action != "stop" or request.mode.value != "boundary":
                raise ProtocolIOError("Cancellation result has no persisted boundary request")
            ack = _read_ack(files, request, "applied")
            if ack is None or ack.timestamp != result.stop_ack_at:
                raise ProtocolIOError("Cancellation result has no matching applied acknowledgement")
            if request.save_checkpoint and ack.checkpoint_artifact_id is None and execution_claim is not None:
                # P1-12 exceptions are structured and backed by the owned
                # Pipeline receipt/config, never inferred from human text.
                if ack.checkpoint_status not in {"not_started", "checkpoint_disabled"} or result.run_dir is None:
                    raise ProtocolIOError("Saving stop was acknowledged without checkpoint evidence")
                from .worker_io import _read_json
                from src.utils.local_paths import io_path
                relative = Path(result.run_dir).relative_to(files.directory)
                receipt = _read_json(io_path(files.path(relative / "stop_receipt.json")), limit=MAX_JSON_BYTES)
                if ((receipt.get("request_id"), receipt.get("requested_at"), receipt.get("save_checkpoint"), receipt.get("checkpoint_status")) !=
                        (request.request_id, request.requested_at, True, ack.checkpoint_status) or
                        receipt.get("checkpoint_path") is not None or receipt.get("checkpoint_artifact_id") is not None):
                    raise ProtocolIOError("No-checkpoint acknowledgement lacks matching Pipeline receipt")
                if ack.checkpoint_status == "checkpoint_disabled":
                    if payload.get("resolved_config", {}).get("checkpoint", {}).get("enabled") is not False:
                        raise ProtocolIOError("Checkpoint was not disabled in the frozen submission")
                elif receipt.get("boundary") not in {"runner_initialization", "before_initialization", "after_initialization", "before_epoch"}:
                    raise ProtocolIOError("Not-started acknowledgement is not an initialization boundary")
            return replace(observation, terminal_state=TaskState.CANCELLED, stop_ack=ack)
        if result.outcome.value == "interrupted":
            target = TaskState.FAILED if row.get("state") == "QUEUED" else TaskState.INTERRUPTED
            return replace(observation, terminal_state=target, error=result.error)
        return replace(observation, terminal_state=TaskState.FAILED, error=result.error)
    except (OSError, ValueError, TypeError, ProtocolIOError):
        return replace(observation, terminal_state=TaskState.FAILED,
                       error=_error("INVALID_FINAL_EVIDENCE", "Final Worker result, controls or event stream are inconsistent"))
