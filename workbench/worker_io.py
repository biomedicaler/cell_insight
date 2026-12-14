"""Bounded, attempt-scoped files for the independent Worker.

No SQLite/model imports. Atomic replacement avoids exposing partial JSON, and
immutable publication uses a same-directory hard link rather than a racy
exists/replace pair. This requires a local filesystem with hard-link support
(the validated Windows NTFS environment). Flush/fsync do not promise recovery
from arbitrary power loss or defeat hostile same-user filesystem replacement.
"""
from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import threading
import time
from typing import TypeVar
from uuid import uuid4

from pydantic import BaseModel, TypeAdapter, ValidationError

from .contracts import (AttemptContract, ControlAck, ControlFile, HeartbeatFile,
                        IdentityFile, JSONObject, LaunchFile, ResultFile,
                        TaskKind, UUIDString, WorkerEvent)
from .paths import WorkspacePaths

MAX_JSON_BYTES = 1024 * 1024
MAX_SUBMISSION_BYTES = 16 * 1024 * 1024
MAX_CONTROLS = 256
_REPLACE_ATTEMPTS = 20
_REPLACE_DELAY = 0.025
Model = TypeVar("Model", bound=BaseModel)
# Field contracts are immutable. Compile this recursive validator once rather
# than regenerate its schema for every scalar event written during training.
_JSON_OBJECT = TypeAdapter(JSONObject)


class ProtocolIOError(RuntimeError):
    """Missing, malformed, mismatched or unsafe Worker protocol evidence."""


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def canonical_json(value: dict) -> bytes:
    """Stable finite JSON object encoding; also enforces bounded nesting."""
    validated = _JSON_OBJECT.validate_python(value)
    return json.dumps(validated, sort_keys=True, separators=(",", ":"),
                      ensure_ascii=False, allow_nan=False).encode("utf-8")


def config_digest(resolved_config: dict) -> str:
    """Digest the resolved Python configuration, not the entire submission."""
    return hashlib.sha256(canonical_json(resolved_config)).hexdigest()


def launch_digest(launch: LaunchFile | dict) -> str:
    value = launch.model_dump(mode="json") if isinstance(launch, LaunchFile) else dict(launch)
    value.pop("launch_digest", None)
    return hashlib.sha256(canonical_json(value)).hexdigest()


def _object_pairs(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ProtocolIOError("Duplicate JSON object key")
        result[key] = value
    return result


def _reject_constant(value):
    raise ProtocolIOError("Non-finite JSON constant is forbidden")


def _io_path(path: Path) -> Path:
    """Internal Win32 spelling AFTER WorkspacePaths validation, never authority.

    Keep serialized/returned paths ordinary and the Worker independent of src.
    UUID control/ack names can exceed MAX_PATH even when attempt files fit.
    """
    value = str(path)
    if os.name == 'nt' and path.is_absolute() and not value.startswith('\\\\') and len(value) >= 240:
        return Path('\\\\?\\' + value)
    return path


def _read_json(path: Path, *, limit: int, missing_ok: bool = False):
    try:
        with _io_path(path).open("rb") as stream:
            encoded = stream.read(limit + 1)
    except FileNotFoundError:
        if missing_ok:
            return None
        raise ProtocolIOError("Required protocol file is missing") from None
    if len(encoded) > limit:
        raise ProtocolIOError("Protocol file exceeds its size limit")
    try:
        value = json.loads(encoded.decode("utf-8"), object_pairs_hook=_object_pairs,
                           parse_constant=_reject_constant)
        return _JSON_OBJECT.validate_python(value)
    except (UnicodeError, ValueError, RecursionError) as error:
        raise ProtocolIOError("Malformed protocol JSON") from error


class AttemptFiles:
    """An explicit workspace/tasks/<task>/attempts/<nonce> directory.

    Construction is read-only. prepare() owns a new directory and never adopts
    an existing one, even if its previous owner did not finish preparation.
    All returned paths reject reparse traversal, including reads of controls.
    """

    def __init__(self, workspace: WorkspacePaths | str | os.PathLike[str], task_id: str, attempt_nonce: str):
        self.workspace = workspace if isinstance(workspace, WorkspacePaths) else WorkspacePaths(workspace)
        self.task_id = TypeAdapter(UUIDString).validate_python(task_id)
        self.attempt_nonce = TypeAdapter(UUIDString).validate_python(attempt_nonce)
        self.relative = f"tasks/{self.task_id}/attempts/{self.attempt_nonce}"
        self.directory = self.workspace.resolve(self.relative, for_write=True)

    def path(self, relative: str | os.PathLike[str]) -> Path:
        # Validate the child separately so an absolute child cannot become a
        # harmless-looking segment when joined to the attempt prefix.
        child = os.fspath(relative)
        if not isinstance(child, str):
            raise ProtocolIOError("Protocol path must be text")
        return WorkspacePaths(self.directory).resolve(child, for_write=True)

    def _scope(self, model: AttemptContract, launch: LaunchFile | None = None) -> None:
        if model.task_id != self.task_id or model.attempt_nonce != self.attempt_nonce:
            raise ProtocolIOError("Protocol Task or attempt nonce does not match its directory")
        if launch is not None and model.run_id != launch.run_id:
            raise ProtocolIOError("Protocol Run does not match its launch")

    def _atomic_json(self, relative: str, value: dict, *, replace: bool = False,
                     allow_identical: bool = True, limit: int = MAX_JSON_BYTES) -> Path:
        encoded = canonical_json(value) + b"\n"
        if len(encoded) > limit:
            raise ProtocolIOError("Protocol JSON exceeds its size limit")
        destination = self.path(relative)
        _io_path(destination.parent).mkdir(parents=True, exist_ok=True)
        destination = self.path(relative)
        # Keep the temporary basename shorter than request-id acknowledgement
        # names: appending a UUID to the full name can exceed Windows MAX_PATH
        # even when the final protocol path itself is supported.
        temporary_relative = str(Path(relative).parent / (uuid4().hex + ".tmp"))
        temporary = self.path(temporary_relative)
        created = False
        try:
            with _io_path(temporary).open("xb") as stream:
                created = True
                stream.write(encoded)
                stream.flush()
                os.fsync(stream.fileno())
            for attempt in range(_REPLACE_ATTEMPTS):
                # Recheck both paths just before the operation. This is not a
                # hostile-same-user sandbox; it avoids accepting known links.
                temporary, destination = self.path(temporary_relative), self.path(relative)
                try:
                    if replace:
                        os.replace(_io_path(temporary), _io_path(destination))
                        created = False
                    else:
                        os.link(_io_path(temporary), _io_path(destination))
                    return destination
                except FileExistsError:
                    if not replace and allow_identical:
                        previous = _read_json(destination, limit=limit)
                        if canonical_json(previous) == canonical_json(value):
                            return destination
                    raise
                except PermissionError:
                    if attempt + 1 == _REPLACE_ATTEMPTS:
                        raise
                    time.sleep(_REPLACE_DELAY)
        finally:
            if created:
                # Only the fresh random temporary owned by this invocation.
                _io_path(self.path(temporary_relative)).unlink(missing_ok=True)

    def prepare(self, launch: LaunchFile, submission: dict) -> None:
        launch = LaunchFile.model_validate(launch.model_dump(mode="json"))
        self._check_launch(launch)
        self._check_submission(launch, submission)
        # Validate sizes before creating anything. A partial preparation stays
        # as evidence if publication later fails; it is never silently reused.
        if len(canonical_json(submission)) + 1 > MAX_SUBMISSION_BYTES:
            raise ProtocolIOError("Submission exceeds its size limit")
        _io_path(self.directory.parent).mkdir(parents=True, exist_ok=True)
        _io_path(self.workspace.resolve(self.relative, for_write=True)).mkdir(exist_ok=False)
        self._atomic_json("submission.json", submission, allow_identical=False, limit=MAX_SUBMISSION_BYTES)
        # launch.json is the last publication and therefore the ready marker
        # for a completely written immutable submission.
        self._atomic_json("launch.json", launch.model_dump(mode="json"), allow_identical=False)

    def _check_launch(self, launch: LaunchFile) -> None:
        self._scope(launch)
        if (Path(launch.task_dir) != self.directory
                or Path(launch.submission_path) != self.path("submission.json")):
            raise ProtocolIOError("Launch paths must equal the controlled attempt paths")
        if launch.launch_digest != launch_digest(launch):
            raise ProtocolIOError("Launch specification digest does not match")

    @staticmethod
    def _check_submission(launch: LaunchFile, submission: dict) -> None:
        submission = _JSON_OBJECT.validate_python(submission)
        if launch.kind == TaskKind.TRAIN:
            resolved = submission.get("resolved_config")
            if not isinstance(resolved, dict) or config_digest(resolved) != launch.config_digest:
                raise ProtocolIOError("Resolved configuration digest does not match launch")

    def load_launch(self) -> LaunchFile:
        launch = self.read_model("launch.json", LaunchFile, check_scope=False)
        self._check_launch(launch)
        return launch

    def read_submission(self, launch: LaunchFile) -> dict:
        self._check_launch(launch)
        value = _read_json(self.path("submission.json"), limit=MAX_SUBMISSION_BYTES)
        self._check_submission(launch, value)
        return value

    def read_model(self, relative: str, model_type: type[Model], *, missing_ok: bool = False,
                   check_scope: bool = True) -> Model | None:
        value = _read_json(self.path(relative), limit=MAX_JSON_BYTES, missing_ok=missing_ok)
        if value is None:
            return None
        try:
            model = model_type.model_validate(value)
        except ValidationError as error:
            raise ProtocolIOError("Invalid protocol fields or version") from error
        if check_scope and isinstance(model, AttemptContract):
            self._scope(model, self.load_launch())
        return model

    def _write_model(self, relative: str, model: AttemptContract, *, replace=False, allow_identical=True) -> Path:
        model = type(model).model_validate(model.model_dump(mode="json"))
        self._scope(model, self.load_launch())
        return self._atomic_json(relative, model.model_dump(mode="json"), replace=replace,
                                 allow_identical=allow_identical)

    def claim_worker(self, identity: IdentityFile) -> Path:
        """One owner per generation, before any identity/event/result writes."""
        return self._write_identity("worker.claim", identity, allow_identical=False)

    def _write_identity(self, relative, identity, *, allow_identical):
        identity = IdentityFile.model_validate(identity.model_dump(mode="json"))
        launch = self.load_launch()
        self._scope(identity, launch)
        if (identity.launch_digest != launch.launch_digest
                or Path(identity.executable) != Path(launch.executable)
                or Path(identity.cwd) != Path(launch.cwd)):
            raise ProtocolIOError("Worker identity does not match the launch specification")
        return self._atomic_json(relative, identity.model_dump(mode="json"), allow_identical=allow_identical)

    def write_identity(self, identity: IdentityFile) -> Path:
        return self._write_identity("identity.json", identity, allow_identical=True)

    def write_heartbeat(self, heartbeat: HeartbeatFile) -> Path:
        return self._write_model("heartbeat.json", heartbeat, replace=True)

    def write_ack(self, ack: ControlAck) -> Path:
        ack = ControlAck.model_validate(ack.model_dump(mode="json"))
        return self._write_model(f"ack/{ack.request_id}.{ack.stage}.json", ack)

    def write_result(self, result: ResultFile) -> Path:
        return self._write_model("result.json", result)

    def write_control(self, control: ControlFile) -> Path:
        control = ControlFile.model_validate(control.model_dump(mode="json"))
        return self._write_model(f"control/{control.request_id}.json", control)

    def read_controls(self) -> list[ControlFile]:
        directory = self.path("control")
        if not _io_path(directory).exists():
            return []
        launch = self.load_launch()
        controls = []
        inspected = 0
        with os.scandir(_io_path(directory)) as entries:
            for entry in entries:
                inspected += 1
                if inspected > MAX_CONTROLS * 2:
                    raise ProtocolIOError("Control directory exceeds its entry limit")
                if not entry.name.endswith(".json"):
                    continue  # Atomic-write .tmp files are never requests.
                if len(controls) >= MAX_CONTROLS:
                    raise ProtocolIOError("Attempt has too many control requests")
                control = self.read_model("control/" + entry.name, ControlFile, check_scope=False)
                self._scope(control, launch)
                if entry.name != control.request_id + ".json":
                    raise ProtocolIOError("Control filename does not match its request identity")
                controls.append(control)
        return sorted(controls, key=lambda item: (datetime.fromisoformat(item.requested_at.replace("Z", "+00:00")), item.request_id))

    def claim_execution(self, request_id: str) -> Path:
        request_id = TypeAdapter(UUIDString).validate_python(request_id)
        launch = self.load_launch()
        return self._atomic_json("execution.claim", {
            "schema_version": 1, "task_id": launch.task_id, "run_id": launch.run_id,
            "attempt_nonce": launch.attempt_nonce, "request_id": request_id,
            "claimed_at": utc_now(),
        }, allow_identical=False)


class EventWriter:
    """Single-owner JSONL generation, with serialized sequence assignment.

    Existing files are never appended by a restarted writer. A write failure
    poisons this instance; it cannot silently resume after a possible torn line.
    The final flush(durable=True)/close must finish before publishing result.
    """

    def __init__(self, files: AttemptFiles, launch: LaunchFile):
        files._check_launch(launch)
        self.files, self.launch = files, launch
        self._lock = threading.Lock()
        self._last_source_seq = 0
        self._failed = False
        self._stream = _io_path(files.path("events.jsonl")).open("xb", buffering=0)
        try:
            os.set_inheritable(self._stream.fileno(), False)
        except BaseException:
            self._stream.close()
            raise

    @property
    def last_source_seq(self) -> int:
        with self._lock:
            return self._last_source_seq

    def append(self, event_type: str, payload: dict, timestamp: str | None = None) -> WorkerEvent:
        with self._lock:
            if self._stream.closed or self._failed:
                raise ProtocolIOError("Event writer is closed or has failed")
            event = WorkerEvent(schema_version=1, task_id=self.launch.task_id, run_id=self.launch.run_id,
                                attempt_nonce=self.launch.attempt_nonce, source_seq=self._last_source_seq + 1,
                                type=event_type, timestamp=timestamp or utc_now(), payload=payload)
            encoded = canonical_json(event.model_dump(mode="json")) + b"\n"
            if len(encoded) > MAX_JSON_BYTES:
                raise ProtocolIOError("Event exceeds its line size limit")
            try:
                remaining = memoryview(encoded)
                while remaining:
                    count = self._stream.write(remaining)
                    if not count:
                        raise OSError("Event stream write made no progress")
                    remaining = remaining[count:]
                self._stream.flush()
            except BaseException:
                self._failed = True
                raise
            self._last_source_seq = event.source_seq
            return event

    def flush(self, *, durable: bool = True) -> None:
        with self._lock:
            if self._stream.closed:
                raise ProtocolIOError("Event writer is closed")
            self._stream.flush()
            if durable:
                os.fsync(self._stream.fileno())

    def close(self) -> None:
        with self._lock:
            if not self._stream.closed:
                try:
                    self._stream.flush()
                    os.fsync(self._stream.fileno())
                finally:
                    self._stream.close()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()
