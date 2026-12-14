"""Bounded JSONL import with atomic event/projection/cursor commits.

The Worker owns an immutable generation and never writes SQLite. File parsing
and artifact hashing happen before the short writer transaction. An invalid
line blocks its generation; only its valid prefix is committed. This is an
append-only protocol, not a sandbox against a hostile same-user file writer.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import json
import os
from pathlib import Path
import stat
from typing import Annotated, Callable, Literal

from pydantic import Field, StrictStr, ValidationError, model_validator

from .contracts import (AbsolutePathString, Contract, EventEnvelope, JSONObject,
                        NonNegativeInt, SHA256, UTCTimestamp, UUIDString, WorkerEvent)
from .db import Database
from .paths import PathPolicyError
from .repository import Conflict, MetricRecord, Repository
from .worker_io import (AttemptFiles, MAX_JSON_BYTES, ProtocolIOError, _object_pairs,
                        _reject_constant, canonical_json)

Name = Annotated[StrictStr, Field(min_length=1, max_length=256)]
SeriesKey = Annotated[StrictStr, Field(min_length=1, max_length=512)]
Label = Annotated[StrictStr, Field(min_length=1, max_length=128)]
MAX_BATCH_EVENTS = 128
MAX_BATCH_BYTES = 2 * 1024 * 1024
MAX_BATCH_METRICS = 2048
# P1-05 indexes small, single-file reports. Large checkpoint/bundle verification
# needs the asynchronous bounded verifier planned for P1-10, not actor-thread I/O.
MAX_VERIFIED_ARTIFACT_BYTES = 16 * 1024 * 1024


class MetricPoint(Contract):
    """Worker metric payload; database ownership and event ID are never input."""
    series_key: SeriesKey
    name: Name
    split: Annotated[StrictStr, Field(max_length=128)]
    axis: Literal["optimizer_step", "epoch", "summary"]
    aggregation: Label
    axis_value: NonNegativeInt
    epoch: NonNegativeInt | None = None
    global_step: NonNegativeInt | None = None
    value: Annotated[float, Field(strict=True)] | None = None
    value_status: Literal["VALID", "UNAVAILABLE", "NONFINITE"]
    observed_at: UTCTimestamp | None = None

    @model_validator(mode="after")
    def coordinate(self):
        if (self.value_status == "VALID") != (self.value is not None):
            raise ValueError("VALID requires finite value; unavailable/nonfinite require null")
        if self.axis == "summary" and self.axis_value != 0:
            raise ValueError("Summary axis_value must be zero")
        if any(value is not None and value > 2**63 - 1 for value in (self.axis_value, self.epoch, self.global_step)):
            raise ValueError("Metric coordinates must fit SQLite's signed integer range")
        return self


class MetricBatch(Contract):
    metrics: Annotated[list[MetricPoint], Field(min_length=1, max_length=256)]

    @model_validator(mode="after")
    def unique_series(self):
        if len({point.series_key for point in self.metrics}) != len(self.metrics):
            raise ValueError("Each batch contains at most one point per series_key")
        return self


class RunBinding(Contract):
    pipeline_run_id: Name
    run_dir: AbsolutePathString
    config_digest: SHA256 | None = None


class ArtifactCommit(Contract):
    artifact_id: UUIDString
    kind: Label
    logical_name: Name
    version: Label
    path: Annotated[StrictStr, Field(min_length=1, max_length=4096)]
    size_bytes: NonNegativeInt
    sha256: SHA256
    media_type: Name = "application/octet-stream"
    metadata: JSONObject = Field(default_factory=dict)
    bundle_manifest: JSONObject = Field(default_factory=dict)


class ArtifactUnavailable(Contract):
    artifact_id: UUIDString
    status: Literal["MISSING", "CORRUPT"]
    reason: Annotated[StrictStr, Field(min_length=1, max_length=2048)]


@dataclass(frozen=True)
class ImportGap:
    code: str
    offset: int
    expected_source_seq: int


@dataclass(frozen=True)
class ImportResult:
    events: list[EventEnvelope]
    offset: int
    last_source_seq: int
    pending_tail: bool = False
    has_more: bool = False
    gap: ImportGap | None = None


@dataclass(frozen=True)
class _Prepared:
    start: int
    end: int
    event: WorkerEvent
    projection: Contract | None


class _Invalid(Exception):
    def __init__(self, code):
        super().__init__(code)
        self.code = code


class _VerificationPending(Exception):
    pass


def _json(value):
    return canonical_json(value).decode("utf-8")


def _signature(attributes):
    return {"device": attributes.st_dev, "inode": attributes.st_ino}


class EventImporter:
    def __init__(self, database: Database, *, fault_hook: Callable[[str, str], None] | None = None):
        self.database = database
        self.repository = Repository(database)
        self.fault_hook = fault_hook
        from .artifacts import BundleVerifier
        self.bundle_verifier = BundleVerifier()

    def close(self):
        self.bundle_verifier.close()

    def import_task(self, task_id: str, *, final: bool = False,
                    max_events: int = MAX_BATCH_EVENTS,
                    max_bytes: int = MAX_BATCH_BYTES,
                    expected_final_seq: int | None = None) -> ImportResult:
        """Import one bounded prefix; retry after a failed/lost commit is safe.

        ``events`` contains only newly committed SQLite envelopes. ``has_more``
        asks the actor to drain another batch before terminalizing a dead Worker.
        A live incomplete tail is pending; a final incomplete tail is a gap.
        """
        if type(max_events) is not int or not 1 <= max_events <= MAX_BATCH_EVENTS:
            raise ValueError("max_events must be from 1 to 128")
        if type(max_bytes) is not int or not MAX_JSON_BYTES <= max_bytes <= MAX_BATCH_BYTES:
            raise ValueError("max_bytes must be from 1 MiB to 2 MiB")
        if expected_final_seq is not None and (
                not final or type(expected_final_seq) is not int or expected_final_seq < 0):
            raise ValueError("expected_final_seq requires final=True and a nonnegative integer")
        snapshot = self.repository.task_record(task_id)
        offset, sequence = snapshot["ingest_byte_offset"], snapshot["last_source_seq"]
        if snapshot["attempt_nonce"] is None:
            return ImportResult([], offset, sequence)
        prepared, signature, gap = [], None, None
        pending, more = False, False
        try:
            if snapshot["event_generation"] != snapshot["attempt_nonce"]:
                raise _Invalid("generation_mismatch")
            files = AttemptFiles(self.database.workspace, task_id, snapshot["attempt_nonce"])
            path = files.path("events.jsonl")
            try:
                stream = path.open("rb")
            except FileNotFoundError:
                if offset or json.loads(snapshot["payload_json"]).get("ingest_file") is not None:
                    raise _Invalid("source_missing") from None
                return self._commit(snapshot, [], None, None, False, False, expected_final_seq)
            with stream:
                attributes = os.fstat(stream.fileno())
                signature = _signature(attributes)
                if not stat.S_ISREG(attributes.st_mode):
                    raise _Invalid("source_not_regular")
                stored = json.loads(snapshot["payload_json"]).get("ingest_file")
                if stored is not None and stored != signature:
                    raise _Invalid("source_replaced")
                if attributes.st_size < offset:
                    raise _Invalid("source_truncated")
                launch = files.load_launch()
                if (launch.run_id, launch.launch_digest) != (snapshot["run_id"], snapshot["launch_digest"]):
                    raise _Invalid("launch_mismatch")
                if offset:
                    stream.seek(offset - 1)
                    if stream.read(1) != b"\n":
                        raise _Invalid("cursor_not_line_boundary")
                stream.seek(offset)
                consumed = 0
                while len(prepared) < max_events:
                    start = stream.tell()
                    remaining = max_bytes - consumed
                    if not remaining:
                        break
                    # One look-ahead byte distinguishes a budget boundary from
                    # an incomplete final line, without reading a whole extra line.
                    line = stream.readline(min(MAX_JSON_BYTES + 1, remaining + 1))
                    if not line:
                        break
                    if len(line) > MAX_JSON_BYTES:
                        gap = ImportGap("line_too_large", start, sequence + 1)
                        break
                    if len(line) > remaining:
                        more = True
                        break
                    if not line.endswith(b"\n"):
                        if final:
                            gap = ImportGap("incomplete_final_line", start, sequence + 1)
                        else:
                            pending = True
                        break
                    try:
                        raw = json.loads(line.decode("utf-8"), object_pairs_hook=_object_pairs,
                                         parse_constant=_reject_constant)
                        if not isinstance(raw, dict) or type(raw.get("schema_version")) is not int:
                            raise _Invalid("invalid_event")
                        event = WorkerEvent.model_validate(raw)
                        if event.source_seq > 2**63 - 1:
                            raise _Invalid("invalid_event")
                        if (event.task_id, event.run_id, event.attempt_nonce) != (
                            task_id, snapshot["run_id"], snapshot["attempt_nonce"]):
                            raise _Invalid("scope_mismatch")
                        if event.source_seq > sequence + 1:
                            raise _Invalid("source_sequence_gap")
                    except _Invalid as error:
                        gap = ImportGap(error.code, start, sequence + 1)
                        break
                    except (ValueError, TypeError, UnicodeError, RecursionError, ProtocolIOError) as error:
                        gap = ImportGap("invalid_event", start, sequence + 1)
                        break
                    prepared.append(_Prepared(start, stream.tell(), event, None))
                    consumed += len(line)
                    sequence = max(sequence, event.source_seq)
                # The append-only writer may grow the open handle while reading.
                # Replacement/removal is not a new generation we can adopt.
                current = files.path("events.jsonl").stat()
                if _signature(current) != signature:
                    raise _Invalid("source_replaced")
                if current.st_size < stream.tell():
                    raise _Invalid("source_truncated")
                end = prepared[-1].end if prepared else offset
                more = more or (not pending and gap is None and current.st_size > end)
            # Resolve database replay first. An already committed artifact event
            # remains replayable even if its file was subsequently unavailable.
            # Neither this read snapshot nor a writer is held during hashing.
            if prepared:
                producer = task_id + ":" + snapshot["attempt_nonce"]
                sequences = list({item.event.source_seq for item in prepared})
                with self.database.read() as connection:
                    existing = {row["source_seq"]: dict(row) for row in connection.execute(
                        "SELECT * FROM task_events WHERE producer_id=? AND source_seq IN (" +
                        ",".join("?" for _ in sequences) + ")", (producer, *sequences))}
                checked, count_metrics, verified_bytes = [], 0, 0
                sequence = snapshot["last_source_seq"]
                for item in prepared:
                    try:
                        previous = existing.get(item.event.source_seq)
                        if previous is not None:
                            if not self._same_event(previous, item.event):
                                raise _Invalid("source_sequence_conflict")
                            projection = None
                        else:
                            if item.event.type == "artifact.committed":
                                candidate = ArtifactCommit.model_validate(item.event.payload)
                                if candidate.size_bytes > MAX_VERIFIED_ARTIFACT_BYTES:
                                    raise _Invalid("artifact_verification_limit")
                                if verified_bytes + candidate.size_bytes > MAX_VERIFIED_ARTIFACT_BYTES:
                                    pending, more, gap = False, True, None
                                    break
                                verified_bytes += candidate.size_bytes
                            projection = self._prepare_projection(item.event, files, launch.config_digest)
                        points = len(projection.metrics) if isinstance(projection, MetricBatch) else 0
                        if count_metrics + points > MAX_BATCH_METRICS:
                            pending, more, gap = False, True, None
                            break
                        checked.append(_Prepared(item.start, item.end, item.event, projection))
                        count_metrics += points
                        sequence = max(sequence, item.event.source_seq)
                    except _VerificationPending:
                        pending, more, gap = False, True, None
                        break
                    except _Invalid as error:
                        gap = ImportGap(error.code, item.start, sequence + 1)
                        break
                    except (ValueError, TypeError, OSError, ProtocolIOError):
                        gap = ImportGap("invalid_event", item.start, sequence + 1)
                        break
                prepared = checked
        except _Invalid as error:
            prepared = []
            gap = ImportGap(error.code, offset, snapshot["last_source_seq"] + 1)
            pending, more = False, False
            # Never bless a replacement as the generation's new source.
            signature = None
        except (OSError, PathPolicyError, ProtocolIOError, ValidationError):
            prepared = []
            gap = ImportGap("source_unreadable", offset, snapshot["last_source_seq"] + 1)
            signature, pending, more = None, False, False
        return self._commit(snapshot, prepared, signature, gap, pending, more, expected_final_seq)

    def _prepare_projection(self, event, files, config_digest):
        if event.type == "metric.batch":
            return MetricBatch.model_validate(event.payload)
        if event.type == "run.bound":
            binding = RunBinding.model_validate(event.payload)
            try:
                relative = Path(binding.run_dir).relative_to(files.directory)
                directory = files.path(relative)
            except (ValueError, PathPolicyError):
                raise _Invalid("run_directory_outside_attempt") from None
            from src.utils.local_paths import io_path
            if not io_path(directory).is_dir():
                raise _Invalid("run_directory_missing")
            if binding.config_digest is not None and binding.config_digest != config_digest:
                raise _Invalid("run_config_mismatch")
            return binding.model_copy(update={"run_dir": str(directory)})
        if event.type == "artifact.committed":
            artifact = ArtifactCommit.model_validate(event.payload)
            if artifact.bundle_manifest:
                from src.training.checkpoint_bundle import FORMAT, file_info
                if artifact.bundle_manifest != {"format": FORMAT}:
                    raise _Invalid("bundle_verification_not_supported")
                try:
                    raw_path = Path(artifact.path)
                    relative = raw_path.relative_to(self.database.workspace.root).as_posix() if raw_path.is_absolute() else artifact.path
                    path = self.database.workspace.resolve(relative, for_write=True)
                    launch = files.load_launch()
                    if launch.kind == "asset_prepare":
                        expected = self.database.workspace.resolve(f"artifacts/pins/{event.task_id}/{event.attempt_nonce}/manifest.json", for_write=True)
                        if path != expected:
                            raise ValueError("Pin path does not belong to this attempt")
                        from .artifacts import AssetInput
                        request = AssetInput.model_validate(files.read_submission(launch)["input"])
                        if (artifact.metadata.get("source_ref") != request.source or
                                artifact.metadata.get("source_sha256") != request.expected_sha256 or
                                artifact.metadata.get("source_artifact_id") != request.source_artifact_id):
                            raise ValueError("Pin provenance mismatch")
                    else:
                        path.relative_to(files.directory)
                    # Only the small manifest is read here; all member hashing
                    # takes place in the bounded background verifier.
                    from src.utils.local_paths import io_path
                    if (artifact.size_bytes > MAX_JSON_BYTES or io_path(path).stat().st_size != artifact.size_bytes
                            or file_info(path, limit=MAX_JSON_BYTES) != {"size_bytes": artifact.size_bytes, "sha256": artifact.sha256}):
                        raise ValueError("Manifest size/digest mismatch")
                    key = (event.task_id, event.attempt_nonce, event.source_seq, artifact.sha256)
                    manifest = self.bundle_verifier.poll(key, path, artifact.sha256)
                    if manifest is None:
                        raise _VerificationPending()
                    if manifest["version"] != artifact.version or manifest["kind"] != artifact.kind:
                        raise ValueError("Manifest metadata mismatch")
                    if launch.kind == "asset_prepare" and request.mode == "weights" and manifest["kind"] != "weights":
                        raise ValueError("Wrong asset kind")
                except (OSError, ValueError, KeyError, TypeError):
                    raise _Invalid("bundle_verification_failed") from None
                return artifact.model_copy(update={"path": os.path.normcase(relative).replace("\\", "/"), "bundle_manifest": manifest})
            if artifact.size_bytes > MAX_VERIFIED_ARTIFACT_BYTES:
                raise _Invalid("artifact_verification_limit")
            try:
                path = self.database.workspace.resolve(artifact.path, for_write=True)
                path.relative_to(files.directory)
            except (ValueError, PathPolicyError):
                raise _Invalid("artifact_outside_attempt") from None
            try:
                with path.open("rb") as source:
                    before = os.fstat(source.fileno())
                    if not stat.S_ISREG(before.st_mode) or before.st_size != artifact.size_bytes:
                        raise _Invalid("artifact_size_mismatch")
                    digest = hashlib.sha256()
                    remaining = artifact.size_bytes
                    while remaining:
                        chunk = source.read(min(MAX_JSON_BYTES, remaining))
                        if not chunk:
                            raise _Invalid("artifact_changed_during_read")
                        digest.update(chunk)
                        remaining -= len(chunk)
                    if source.read(1):
                        raise _Invalid("artifact_changed_during_read")
                    after = os.fstat(source.fileno())
                current = self.database.workspace.resolve(artifact.path, for_write=True).stat()
            except OSError:
                raise _Invalid("artifact_unreadable") from None
            if (before.st_size, before.st_mtime_ns, _signature(before)) != (
                    after.st_size, after.st_mtime_ns, _signature(after)) or (
                    current.st_size, current.st_mtime_ns, _signature(current)) != (
                    before.st_size, before.st_mtime_ns, _signature(before)):
                raise _Invalid("artifact_changed_during_read")
            if digest.hexdigest() != artifact.sha256:
                raise _Invalid("artifact_hash_mismatch")
            relative = path.relative_to(self.database.workspace.root).as_posix()
            return artifact.model_copy(update={"path": os.path.normcase(relative).replace("\\", "/")})
        if event.type == "artifact.unavailable":
            return ArtifactUnavailable.model_validate(event.payload)
        return None

    def _check_projection(self, connection, event, projection):
        if isinstance(projection, MetricBatch):
            for point in projection.metrics:
                previous = connection.execute(
                    "SELECT name,split,axis,aggregation FROM metrics WHERE run_id=? AND series_key=? LIMIT 1",
                    (event.run_id, point.series_key)).fetchone()
                if previous is not None and tuple(previous) != (point.name, point.split, point.axis, point.aggregation):
                    raise _Invalid("metric_series_metadata_changed")
        elif isinstance(projection, RunBinding):
            run = connection.execute("SELECT pipeline_run_id,run_dir FROM runs WHERE id=?", (event.run_id,)).fetchone()
            if run is None:
                raise _Invalid("run_missing")
            if run[0] is not None and tuple(run) != (projection.pipeline_run_id, projection.run_dir):
                raise _Invalid("run_binding_changed")
            other = connection.execute(
                "SELECT 1 FROM runs WHERE id<>? AND (pipeline_run_id=? OR run_dir=?) LIMIT 1",
                (event.run_id, projection.pipeline_run_id, projection.run_dir)).fetchone()
            if other:
                raise _Invalid("run_binding_already_owned")
        elif isinstance(projection, ArtifactCommit):
            previous = connection.execute("SELECT * FROM artifacts WHERE id=?", (projection.artifact_id,)).fetchone()
            if previous is not None:
                expected = self._artifact_values(event, projection)
                keys = ("run_id", "task_id", "kind", "logical_name", "version", "path", "media_type",
                        "size_bytes", "sha256", "metadata_json", "bundle_manifest_json")
                if any(previous[key] != expected[key] for key in keys) or previous["status"] == "DELETED":
                    raise _Invalid("artifact_identity_changed")
            if connection.execute("SELECT 1 FROM artifacts WHERE path=? AND version=? AND id<>?",
                                  (projection.path, projection.version, projection.artifact_id)).fetchone():
                raise _Invalid("artifact_path_already_owned")
        elif isinstance(projection, ArtifactUnavailable):
            previous = connection.execute("SELECT run_id,task_id,status FROM artifacts WHERE id=?",
                                          (projection.artifact_id,)).fetchone()
            if previous is None or (previous[0], previous[1]) != (event.run_id, event.task_id):
                raise _Invalid("artifact_not_owned")
            if previous[2] == "DELETED":
                raise _Invalid("artifact_deleted")

    @staticmethod
    def _artifact_values(event, artifact):
        return dict(id=artifact.artifact_id, run_id=event.run_id, task_id=event.task_id,
                    kind=artifact.kind, logical_name=artifact.logical_name, version=artifact.version,
                    path=artifact.path, media_type=artifact.media_type, size_bytes=artifact.size_bytes,
                    sha256=artifact.sha256, metadata_json=_json(artifact.metadata),
                    bundle_manifest_json=_json(artifact.bundle_manifest), status="COMMITTED",
                    pinned=int(event.run_id is None and bool(artifact.bundle_manifest)),
                    created_at=event.timestamp, committed_at=event.timestamp)

    @staticmethod
    def _same_event(previous, event):
        return (previous["task_id"], previous["type"], previous["payload_json"], previous["created_at"]) == (
            event.task_id, event.type, _json(event.payload), event.timestamp)

    def _project(self, connection, event, event_id, projection):
        if isinstance(projection, MetricBatch):
            for point in projection.metrics:
                values = point.model_dump()
                values["observed_at"] = point.observed_at or event.timestamp
                Repository.insert_metric(connection, MetricRecord(run_id=event.run_id, event_id=event_id, **values))
        elif isinstance(projection, RunBinding):
            connection.execute("UPDATE runs SET pipeline_run_id=?,run_dir=? WHERE id=?",
                               (projection.pipeline_run_id, projection.run_dir, event.run_id))
        elif isinstance(projection, ArtifactCommit):
            values = self._artifact_values(event, projection)
            if connection.execute("SELECT 1 FROM artifacts WHERE id=?", (projection.artifact_id,)).fetchone():
                connection.execute("UPDATE artifacts SET status='COMMITTED',committed_at=? WHERE id=?",
                                   (event.timestamp, projection.artifact_id))
            else:
                connection.execute(f"INSERT INTO artifacts ({','.join(values)}) VALUES ({','.join('?' for _ in values)})",
                                   tuple(values.values()))
        elif isinstance(projection, ArtifactUnavailable):
            connection.execute("UPDATE artifacts SET status=? WHERE id=?", (projection.status, projection.artifact_id))

    def _commit(self, snapshot, prepared, signature, gap, pending, more, expected_final_seq=None):
        offset, sequence = snapshot["ingest_byte_offset"], snapshot["last_source_seq"]
        events = []
        with self.database.write() as connection:
            current = self.repository._task(connection, snapshot["id"])
            fields = ("attempt_nonce", "event_generation", "ingest_byte_offset", "last_source_seq")
            if any(current[key] != snapshot[key] for key in fields):
                raise Conflict("Event import cursor or generation changed; retry with a fresh snapshot")
            producer = current["id"] + ":" + current["attempt_nonce"]
            for item in prepared:
                event = item.event
                encoded = _json(event.payload)
                previous = connection.execute("SELECT * FROM task_events WHERE producer_id=? AND source_seq=?",
                                              (producer, event.source_seq)).fetchone()
                if previous is not None:
                    if not self._same_event(previous, event):
                        gap = ImportGap("source_sequence_conflict", item.start, sequence + 1)
                        break
                else:
                    if event.source_seq != sequence + 1:
                        gap = ImportGap("source_sequence_missing", item.start, sequence + 1)
                        break
                    try:
                        self._check_projection(connection, event, item.projection)
                    except _Invalid as error:
                        gap = ImportGap(error.code, item.start, sequence + 1)
                        break
                    cursor = connection.execute(
                        "INSERT INTO task_events(task_id,producer_id,source_seq,type,payload_json,created_at) VALUES (?,?,?,?,?,?)",
                        (event.task_id, producer, event.source_seq, event.type, encoded, event.timestamp))
                    event_id = cursor.lastrowid
                    self._project(connection, event, event_id, item.projection)
                    events.append(EventEnvelope(event_id=event_id, type=event.type, task_id=event.task_id,
                                                run_id=event.run_id, timestamp=event.timestamp, payload=event.payload))
                offset, sequence = item.end, max(sequence, event.source_seq)
            if (gap is None and not pending and not more and expected_final_seq is not None
                    and sequence != expected_final_seq):
                gap = ImportGap("final_sequence_mismatch", offset, sequence + 1)
            payload = json.loads(current["payload_json"])
            if signature is not None:
                payload["ingest_file"] = signature
            if gap is not None:
                payload["ingest_gap"] = asdict(gap)
                pending, more = False, False
            else:
                payload.pop("ingest_gap", None)
            encoded = _json(payload)
            if (offset, sequence, encoded) != (current["ingest_byte_offset"], current["last_source_seq"], current["payload_json"]):
                connection.execute("UPDATE tasks SET ingest_byte_offset=?,last_source_seq=?,payload_json=? WHERE id=?",
                                   (offset, sequence, encoded, current["id"]))
            if self.fault_hook is not None:
                self.fault_hook("before_commit", snapshot["id"])
        if self.fault_hook is not None:
            self.fault_hook("after_commit", snapshot["id"])
        return ImportResult(events, offset, sequence, pending, more, gap)
