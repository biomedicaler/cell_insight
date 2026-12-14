"""Independent Windows Worker protocol with fixed, lazily imported adapters.

Only call run_worker in a dedicated child process. Its self-owned kill Job must
remain open until process teardown: the CLI ends with os._exit, after explicit
cleanup and durable output. No SQLite, WebSocket, Pipeline or model imports.
The optional Python callable is an internal test/adapter injection, never a
launch.json field, command-line import path or HTTP execution option.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import math
import os
from pathlib import Path
import sys
import threading
import time
import traceback
from typing import Callable

from .contracts import (ControlAck, ControlFile, ExecutionOutcome, HeartbeatFile,
                        IdentityFile, ProtocolError, ResultFile, StopMode)
from .worker_io import AttemptFiles, EventWriter, ProtocolIOError, utc_now


class WorkerFailure(RuntimeError):
    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code


class ExecutionCancelled(Exception):
    """Raised only after an executor explicitly applies a boundary stop."""


@dataclass(frozen=True)
class ExecutionResult:
    pipeline_run_id: str | None = None
    run_dir: str | None = None
    completion_reason: str = "completed"


def _default_executor(context):
    if context.launch.kind == "asset_prepare":
        from .adapters.asset_prepare import prepare
        return ExecutionResult(**prepare(context))
    if context.launch.kind == "train":
        from .adapters.training import train
        return ExecutionResult(**train(context))
    raise WorkerFailure("EXECUTOR_UNAVAILABLE", "Unknown fixed executor")


class WorkerContext:
    """Small adapter contract; Pipeline boundaries are verified by the adapter.

    poll_controls observes requests. apply_stop must be called by the adapter
    only after its own consistency/Checkpoint boundary; polling alone does not
    acknowledge cancellation. Force termination belongs to the OS controller.
    """

    def __init__(self, files, launch, submission, identity, job, events):
        self.files, self.launch, self.submission = files, launch, submission
        self.identity, self.job, self.events = identity, job, events
        self.started = False
        self.stop_request: ControlFile | None = None
        self.stop_ack_at: str | None = None
        self.binding = None
        self._seen: dict[str, ControlFile] = {}
        self._phase = "initializing"
        self._heartbeat_stop = threading.Event()
        self._heartbeat_error: Exception | None = None
        self._heartbeat_thread: threading.Thread | None = None

    def _scope(self):
        return {"schema_version": 1, "task_id": self.launch.task_id,
                "run_id": self.launch.run_id, "attempt_nonce": self.launch.attempt_nonce}

    def set_phase(self, phase):
        # Validate against the existing protocol, not an independent phase list.
        HeartbeatFile(**self._scope(), pid=self.identity.pid, heartbeat_seq=1,
                      last_source_seq=self.events.last_source_seq, timestamp=utc_now(), phase=phase)
        self._phase = phase

    def _check_background(self):
        if self._heartbeat_error is not None:
            raise WorkerFailure("HEARTBEAT_IO_FAILED", "Worker heartbeat could not be persisted") from self._heartbeat_error

    def emit(self, event_type, payload):
        self._check_background()
        return self.events.append(event_type, payload)

    def bind_run(self, directory):
        from src.utils.local_paths import io_path
        directory = Path(directory)
        directory.relative_to(self.files.directory)
        if self.launch.run_id is None or self.binding is not None or not io_path(directory).is_dir():
            raise WorkerFailure("INVALID_RUN_BINDING", "Run binding must be unique and owned by the attempt")
        self.binding = {"pipeline_run_id": directory.name, "run_dir": str(directory)}
        self.emit("run.bound", {**self.binding, "config_digest": self.launch.config_digest})

    def apply_pipeline_stop(self, receipt, *, checkpoint_enabled, epochs_trained):
        """Called only after the training adapter verifies its durable report."""
        request = self.stop_request
        if request is None or (receipt["request_id"], receipt["requested_at"], receipt["save_checkpoint"]) != (
                request.request_id, request.requested_at, request.save_checkpoint):
            raise WorkerFailure("INVALID_STOP_APPLICATION", "Pipeline receipt differs from its control request")
        status, artifact = receipt["checkpoint_status"], receipt["checkpoint_artifact_id"]
        allowed = (status == "saved" and request.save_checkpoint and checkpoint_enabled and artifact is not None or
                   status == "not_requested" and not request.save_checkpoint and artifact is None or
                   status == "not_started" and request.save_checkpoint and epochs_trained == 0 and artifact is None or
                   status == "checkpoint_disabled" and request.save_checkpoint and not checkpoint_enabled and artifact is None)
        if not allowed:
            raise WorkerFailure("INVALID_STOP_APPLICATION", "Stop checkpoint evidence is inconsistent")
        self._apply_stop(request, checkpoint_artifact_id=artifact,
                         no_checkpoint_reason=status if status in {"not_started", "checkpoint_disabled"} else None)

    def _ack(self, request, stage, *, reason=None, checkpoint_artifact_id=None, checkpoint_status=None):
        ack = ControlAck(**self._scope(), request_id=request.request_id,
                         action=request.action, stage=stage, mode=request.mode,
                         timestamp=utc_now(), reason=reason,
                         checkpoint_artifact_id=checkpoint_artifact_id, checkpoint_status=checkpoint_status)
        self.files.write_ack(ack)
        return ack

    def _scan_controls(self, *, waiting):
        self._check_background()
        start = None
        # An unstarted task with both requests visible is cancelled without
        # executing. Once execution.claim exists, start never re-enters code.
        requests = sorted(self.files.read_controls(), key=lambda request: request.action == "start")
        for request in requests:
            previous = self._seen.get(request.request_id)
            if previous is not None:
                if request != previous:
                    raise ProtocolIOError("An immutable control request was changed")
                continue
            self._seen[request.request_id] = request
            self._ack(request, "seen")
            if request.action == "start":
                if waiting and start is None and self.stop_request is None:
                    start = request
                else:
                    self._ack(request, "too_late", reason="Execution already authorized or cancellation pending")
            else:
                self.emit("task.stop_seen", {"request_id": request.request_id, "mode": request.mode.value})
                if request.mode == StopMode.FORCE:
                    self._ack(request, "rejected", reason="Force termination requires verified OS process control")
                elif self.stop_request is not None:
                    self._ack(request, "rejected", reason="A boundary stop request is already pending")
                else:
                    self.stop_request = request
        return start

    def poll_controls(self) -> ControlFile | None:
        self._scan_controls(waiting=False)
        return self.stop_request

    def apply_stop(self, request: ControlFile, checkpoint_artifact_id: str | None = None):
        self._apply_stop(request, checkpoint_artifact_id=checkpoint_artifact_id, unstarted=False)

    def _apply_stop(self, request, *, checkpoint_artifact_id=None, unstarted=False, no_checkpoint_reason=None):
        if request != self.stop_request or request.mode != StopMode.BOUNDARY or self.stop_ack_at is not None:
            raise WorkerFailure("INVALID_STOP_APPLICATION", "Only the current unapplied boundary request can be acknowledged")
        if request.save_checkpoint and checkpoint_artifact_id is None and not unstarted and no_checkpoint_reason is None:
            raise WorkerFailure("CHECKPOINT_REQUIRED", "Saving stop needs a committed checkpoint before acknowledgement")
        ack = self._ack(request, "applied", checkpoint_artifact_id=checkpoint_artifact_id,
                        checkpoint_status="not_started" if unstarted else no_checkpoint_reason or ("saved" if checkpoint_artifact_id else "not_requested"),
                        reason="Cancelled before execution; no checkpoint created" if unstarted else
                        f"Pipeline boundary; no new checkpoint: {no_checkpoint_reason}" if no_checkpoint_reason else "Executor reached its boundary")
        self.stop_ack_at = ack.timestamp
        self.emit("task.stop_acknowledged", {"request_id": request.request_id, "mode": "boundary",
                                           "checkpoint_artifact_id": checkpoint_artifact_id,
                                           "checkpoint_status": ack.checkpoint_status,
                                           "applied_at": ack.timestamp})
        raise ExecutionCancelled()

    def _wait_for_start(self, timeout):
        deadline = time.monotonic() + timeout
        while True:
            request = self._scan_controls(waiting=True)
            if self.stop_request is not None:
                self._apply_stop(self.stop_request, unstarted=True)
            if request is not None:
                # A durable no-replace claim is made before acknowledging start
                # and before any execution side effect. A failed claim cannot
                # be retried by this or another Worker for the same attempt.
                self.files.claim_execution(request.request_id)
                self._ack(request, "applied")
                self.started = True
                return
            if time.monotonic() >= deadline:
                raise WorkerFailure("START_TIMEOUT", "No valid start authorization arrived before the ready deadline")
            self._heartbeat_stop.wait(min(0.05, max(0.0, deadline - time.monotonic())))

    def _start_heartbeat(self, interval):
        def heartbeat():
            sequence = 0
            try:
                while not self._heartbeat_stop.is_set():
                    sequence += 1
                    self.files.write_heartbeat(HeartbeatFile(
                        **self._scope(), pid=self.identity.pid, heartbeat_seq=sequence,
                        last_source_seq=self.events.last_source_seq, timestamp=utc_now(), phase=self._phase))
                    self._heartbeat_stop.wait(interval)
            except Exception as error:
                self._heartbeat_error = error

        self._heartbeat_thread = threading.Thread(target=heartbeat, name="workbench-heartbeat", daemon=True)
        self._heartbeat_thread.start()

    def _stop_heartbeat(self):
        self._heartbeat_stop.set()
        if self._heartbeat_thread is not None:
            self._heartbeat_thread.join(timeout=3)
            if self._heartbeat_thread.is_alive():
                return False
        return self._heartbeat_error is None


def _error(error: BaseException) -> ProtocolError:
    if isinstance(error, WorkerFailure):
        return ProtocolError(code=error.code, message=str(error))
    if isinstance(error, ProtocolIOError):
        return ProtocolError(code="INVALID_PROTOCOL", message="Worker protocol evidence is invalid or inconsistent")
    return ProtocolError(code="WORKER_FAILED", message="Worker failed; inspect the task stderr log")


def _flush_logs():
    for stream in (sys.stdout, sys.stderr):
        stream.flush()
        os.fsync(stream.fileno())


def _positive_seconds(value, name):
    if type(value) not in (float, int) or not math.isfinite(value) or not 0 < value <= 300:
        raise ValueError(f"{name} must be finite and between 0 and 300 seconds")


def run_worker(workspace, task_id, attempt_nonce, *,
               executor: Callable[[WorkerContext], ExecutionResult] | None = None,
               ready_timeout: float = 30.0, heartbeat_interval: float = 1.0,
               cleanup_timeout: float = 5.0) -> int:
    """Execute one attempt in a dedicated Windows child, then return exit code.

    The caller MUST immediately os._exit(code). A self-owned Job handle is
    intentionally kept until OS teardown. Not usable inside FastAPI or tests'
    main process. Tests inject a callable only through their fixed harness.
    Product CLI never accepts executor, Python module, argv or environment data.
    """
    for value, name in ((ready_timeout, "ready_timeout"), (heartbeat_interval, "heartbeat_interval"),
                        (cleanup_timeout, "cleanup_timeout")):
        _positive_seconds(value, name)
    if cleanup_timeout > 60:
        raise ValueError("cleanup_timeout must be at most 60 seconds")
    if os.name != "nt":
        raise RuntimeError("P1-03 Worker requires Windows")
    from .processes.identity import observe
    from .processes.locks import ResourceLock
    from .processes.windows import WorkerJob

    # Invalid/unowned generations must not write failure evidence into another
    # Worker's directory. Claim only after verifying immutable launch/input.
    try:
        files = AttemptFiles(workspace, task_id, attempt_nonce)
        launch = files.load_launch()
        submission = files.read_submission(launch)
        expected_cwd = Path(__file__).resolve().parents[1]
        if (Path(launch.executable).resolve() != Path(sys.executable).resolve()
                or Path(launch.cwd).resolve() != expected_cwd or Path.cwd().resolve() != expected_cwd):
            raise ProtocolIOError("Worker interpreter or working directory differs from the fixed launch policy")
        actual = observe()
        identity = IdentityFile(schema_version=1, task_id=task_id, run_id=launch.run_id,
                                attempt_nonce=attempt_nonce, pid=actual.pid,
                                process_create_time=actual.process_create_time,
                                executable=actual.executable, cwd=str(Path.cwd()),
                                launch_digest=launch.launch_digest, created_at=utc_now())
        files.claim_worker(identity)
    except Exception:
        traceback.print_exc()
        return 2

    job = resource_lock = context = events = None
    outcome = ExecutionOutcome.FAILED
    execution = ExecutionResult()
    failure = None
    # Set before any future executor imports training modules/CUDA. No launch
    # field can supply arbitrary process environment overrides.
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    try:
        job = WorkerJob(task_id, attempt_nonce)
        resource_lock = ResourceLock(launch.resource.resource_key)
        if not resource_lock.acquire():
            raise WorkerFailure("RESOURCE_BUSY", "The requested OS resource lock is already held")
        events = EventWriter(files, launch)
        files.write_identity(identity)
        context = WorkerContext(files, launch, submission, identity, job, events)
        context.emit("worker.ready", {"pid": identity.pid, "process_create_time": identity.process_create_time,
                                     "launch_digest": launch.launch_digest,
                                     "resource": launch.resource.resource_key,
                                     "abandoned_lock": bool(resource_lock.abandoned)})
        context._start_heartbeat(heartbeat_interval)
        context._wait_for_start(ready_timeout)
        candidate = (executor or _default_executor)(context)
        if context.stop_ack_at is not None:
            raise WorkerFailure("INVALID_EXECUTOR_RESULT", "Executor returned after applying cancellation")
        if not isinstance(candidate, ExecutionResult):
            raise WorkerFailure("INVALID_EXECUTOR_RESULT", "Executor must return ExecutionResult")
        # Validate adapter bindings before storing them for final publication.
        # A malformed return becomes a FAILED result with a usable summary,
        # rather than poisoning the ResultFile constructor during finalization.
        ResultFile(**context._scope(), outcome=ExecutionOutcome.SUCCESS, finished_at=utc_now(),
                   cleanup_complete=True, final_source_seq=events.last_source_seq,
                   pipeline_run_id=candidate.pipeline_run_id, run_dir=candidate.run_dir,
                   completion_reason=candidate.completion_reason)
        execution = candidate
        if context.binding is not None and context.binding != {"pipeline_run_id": candidate.pipeline_run_id, "run_dir": candidate.run_dir}:
            raise WorkerFailure("INVALID_EXECUTOR_RESULT", "Executor result differs from its Run binding")
        context.poll_controls()
        if context.stop_request is not None:
            context._ack(context.stop_request, "too_late", reason="Execution finished before the stop was applied")
        outcome = ExecutionOutcome.SUCCESS
    except ExecutionCancelled:
        if context is None or context.stop_ack_at is None:
            failure = ProtocolError(code="INVALID_CANCELLATION", message="Executor did not apply a stop request")
        else:
            outcome = ExecutionOutcome.CANCELLED
            execution = ExecutionResult(**(context.binding or {}), completion_reason="boundary_stop" if context.started else "cancelled_before_start")
    except BaseException as error:
        traceback.print_exc()
        failure = _error(error)

    # Result publication is last. In particular, neither an executor return nor
    # a stop acknowledgement is proof that DataLoader/child processes exited.
    cleanup_complete = True
    if context is not None:
        context._phase = "finalizing"
        if not context._stop_heartbeat():
            cleanup_complete = False
            failure = ProtocolError(code="HEARTBEAT_IO_FAILED", message="Heartbeat did not finish cleanly")
    if job is not None:
        try:
            if not job.cleanup_children(timeout=cleanup_timeout):
                cleanup_complete = False
                failure = ProtocolError(code="CLEANUP_INCOMPLETE", message="Worker could not confirm that its child processes exited")
        except BaseException:
            traceback.print_exc()
            cleanup_complete = False
            failure = ProtocolError(code="CLEANUP_FAILED", message="Worker process-tree cleanup failed")
    final_source_seq = 0
    try:
        if events is not None:
            events.close()  # Flush + fsync before result; no more event writers.
        _flush_logs()
    except BaseException:
        traceback.print_exc()
        failure = ProtocolError(code="FINAL_FLUSH_FAILED", message="Final event or log flush failed")
    finally:
        # close() serializes with append and seals the stream. Sampling before
        # close could miss an adapter's last concurrent event between the two.
        if events is not None:
            final_source_seq = events.last_source_seq
    if failure is not None or not cleanup_complete:
        outcome = ExecutionOutcome.FAILED
    if context is not None and context.binding is not None:
        execution = ExecutionResult(**context.binding, completion_reason=execution.completion_reason)
        if outcome == ExecutionOutcome.FAILED:
            try:
                from src.utils.run_record import finish_run
                finish_run(execution.run_dir, RuntimeError(failure.code if failure else "CLEANUP_INCOMPLETE"))
            except BaseException:
                traceback.print_exc()
                failure = ProtocolError(code="RUN_FINALIZATION_FAILED", message="Failed to persist final Run failure")
    try:
        result = ResultFile(schema_version=1, task_id=task_id, run_id=launch.run_id,
                            attempt_nonce=attempt_nonce, outcome=outcome, finished_at=utc_now(),
                            cleanup_complete=cleanup_complete, final_source_seq=final_source_seq,
                            pipeline_run_id=execution.pipeline_run_id, run_dir=execution.run_dir,
                            completion_reason=execution.completion_reason if outcome != ExecutionOutcome.FAILED else None,
                            error=failure, stop_request_id=context.stop_request.request_id if context and context.stop_request else None,
                            stop_ack_at=context.stop_ack_at if context else None)
        files.write_result(result)
    except BaseException:
        traceback.print_exc()
        # E.g. bad adapter binding, disk full, corrupt launch or duplicate result.
        # No success fallback can overwrite previously published evidence.
        if context is not None and context.binding is not None:
            try:
                from src.utils.run_record import finish_run
                finish_run(context.binding["run_dir"], RuntimeError("RESULT_PUBLICATION_FAILED"))
            except BaseException:
                traceback.print_exc()
        return 3
    finally:
        if resource_lock is not None and cleanup_complete:
            resource_lock.release()
        # On incomplete cleanup, do not explicitly unlock while known child
        # processes may still run. OS teardown closes the Job and mutex. Those
        # closures are not an atomic tree-exit proof; reconciliation must still
        # confirm all descendants before scheduling the resource again.
    return 0 if outcome in (ExecutionOutcome.SUCCESS, ExecutionOutcome.CANCELLED) else 1


def main(argv=None):
    parser = argparse.ArgumentParser(description="Cell Insight independent Worker (training and asset preparation)")
    parser.add_argument("--workspace", type=Path, required=True)
    parser.add_argument("--task-id", required=True)
    parser.add_argument("--attempt-nonce", required=True)
    arguments = parser.parse_args(argv)
    return run_worker(arguments.workspace, arguments.task_id, arguments.attempt_nonce)


if __name__ == "__main__":
    os._exit(main())
