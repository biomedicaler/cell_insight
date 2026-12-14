"""Single-thread control actor; Workers outlive this object's shutdown.

All scheduling/control decisions run on the thread owning the Windows singleton
mutex. HTTP handlers enqueue bounded commands; no database transaction spans
OS calls. Dependencies/fault hooks are internal Python injection for tests, never
request fields. The application injects P1-08 background preflight; standalone
instances without that adapter retain the unavailable gate.
"""
from __future__ import annotations

from concurrent.futures import Future, TimeoutError as FutureTimeout
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import queue
import sys
import threading
from uuid import uuid4

from pydantic import TypeAdapter

from .contracts import (ControlAck, ControlFile, IdentityFile, JSONObject, LaunchFile,
                        ProtocolError, ResourceRequest, SHA256, TaskState)
from .db import Database
from .events import EventImporter
from .paths import WorkspacePaths
from .preflight import PreflightPending
from .repository import (Conflict, ReleaseEvidence, Repository, ResourceBusy,
                         VersionConflict)
from .task_state import TERMINAL_STATES
from .tasks import SupervisorUnavailable, TaskServiceUnavailable
from .worker_io import AttemptFiles, launch_digest, utc_now


class Supervisor:
    def __init__(self, workspace, *, preflight=None, launcher=None, inspector=None,
                 fault_hook=None, poll_interval=0.2, heartbeat_timeout=10.0):
        if type(poll_interval) not in (float, int) or not math.isfinite(poll_interval) or not 0.01 <= poll_interval <= 10:
            raise ValueError("poll_interval must be between 0.01 and 10 seconds")
        self.workspace = workspace if isinstance(workspace, WorkspacePaths) else WorkspacePaths(workspace)
        self.database = Database(self.workspace)
        self.repository = Repository(self.database)
        self.event_importer = EventImporter(self.database)
        self.preflight, self.launcher, self.inspector = preflight, launcher, inspector
        self.fault_hook = fault_hook
        self.poll_interval, self.heartbeat_timeout = poll_interval, heartbeat_timeout
        self._commands = queue.Queue(maxsize=256)
        self._stop = threading.Event()
        self._started = threading.Event()
        self._thread = None
        self._failure = None
        self._readiness = "initializing"
        self._processes = {}

    @property
    def readiness(self):
        return self._readiness

    @property
    def running(self):
        return bool(self._thread and self._thread.is_alive() and not self._stop.is_set() and self._failure is None)

    def start(self, timeout=15.0):
        if self._thread is not None:
            if self.running and self._readiness == "ready":
                return
            raise SupervisorUnavailable()
        self._thread = threading.Thread(target=self._run, name="workbench-supervisor", daemon=True)
        self._thread.start()
        if not self._started.wait(timeout) or self._failure is not None:
            self.close()
            raise SupervisorUnavailable() from self._failure

    def close(self, timeout=15.0):
        """Stop control/dispatch only. Never cancel, terminate or wait for Workers."""
        self._stop.set()
        if self._thread and self._thread.ident != threading.get_ident():
            self._thread.join(timeout)
            if self._thread.is_alive():
                raise SupervisorUnavailable()

    def call(self, action, **kwargs):
        if not self.running or self._readiness != "ready":
            raise SupervisorUnavailable()
        # WAL readers own short-lived read-only connections. They must not
        # queue behind filesystem/process reconciliation on the single writer.
        # Mutations still enter the actor and retain CAS/idempotency semantics.
        readers = {"get_task": self.repository.get_task,
                   "list_tasks": self.repository.list_tasks,
                   "preflight_report": self._preflight_report}
        if action in readers:
            result = readers[action](**kwargs)
            if not self.running or self._readiness != "ready":
                raise SupervisorUnavailable()
            return result
        future = Future()
        try:
            self._commands.put_nowait((future, action, kwargs))
            return future.result(timeout=30)
        except (queue.Full, FutureTimeout):
            future.cancel()  # If already running, outcome may still commit.
            raise SupervisorUnavailable() from None

    def _point(self, name, task_id):
        if self.fault_hook:
            self.fault_hook(name, task_id)

    def _run(self):
        from .processes.locks import SingletonLock
        lock = SingletonLock(self.workspace.root)
        try:
            if not lock.acquire():
                raise SupervisorUnavailable()
            self.database.initialize()
            self._readiness = "reconciling"
            self._reconcile_all(allow_start=False)
            self._readiness = "ready"
            self._started.set()
            while not self._stop.is_set():
                try:
                    future, action, arguments = self._commands.get(timeout=self.poll_interval)
                except queue.Empty:
                    pass
                else:
                    if future.set_running_or_notify_cancel():
                        try:
                            future.set_result(self._command(action, arguments))
                        except Exception as error:
                            future.set_exception(error)
                if not self._stop.is_set():
                    self._reconcile_all(allow_start=True)
                    self._dispatch()
        except BaseException as error:
            self._failure = error
        finally:
            self._readiness = "initializing"
            self.event_importer.close()
            if hasattr(self.preflight, "close"):
                self.preflight.close()
            self._started.set()
            while True:
                try:
                    future, _, _ = self._commands.get_nowait()
                except queue.Empty:
                    break
                if not future.done():
                    future.set_exception(SupervisorUnavailable())
            lock.release()  # Same actor thread that acquired the mutex.

    def _command(self, action, values):
        if action == 'update_settings':
            from .settings import write_settings
            return write_settings(self.database, **values)
        methods = {"create_train": self.repository.create_train,
                   "create_retry": self.repository.create_retry,
                   "create_resume": self.repository.create_resume,
                   "create_experiment": self.repository.create_experiment,
                   "update_experiment": self.repository.update_experiment,
                   "organize_run": self.repository.organize_run,
                   "create_asset_prepare": self.repository.create_asset_prepare,
                   "get_task": self.repository.get_task, "list_tasks": self.repository.list_tasks,
                   "submit": self._submit, "cancel": self._cancel, "stop": self._request_stop,
                   "preflight_report": self._preflight_report}
        if action not in methods:
            raise ValueError("Unsupported Supervisor action")
        return methods[action](**values)

    def _check(self, row):
        if row["kind"] == "asset_prepare":
            from .artifacts import asset_preflight
            return asset_preflight(json.loads(row["payload_json"]))
        if self.preflight is None:
            raise TaskServiceUnavailable("PREFLIGHT_UNAVAILABLE")
        payload = json.loads(row["payload_json"])
        if hasattr(self.preflight, "poll"):
            key = (row["id"], row["state"], row["attempt_nonce"])
            report = self.preflight.poll(key, payload)
        else:
            report = self.preflight(payload)
        report = TypeAdapter(JSONObject).validate_python(report)
        if type(report.get("passed")) is not bool:
            raise ValueError("Internal preflight adapter must return an explicit passed boolean")
        if report["passed"]:
            TypeAdapter(SHA256).validate_python(report.get("fingerprint"))
        return report

    def _preflight_report(self, task_id):
        row = self.repository.task_record(task_id)
        return {"task_id": task_id, "state": row["state"], "report": json.loads(row["preflight_report_json"]),
                "wait_reason": json.loads(row["payload_json"]).get("health_reason")}

    def _advance_preflights(self):
        if not hasattr(self.preflight, "poll"):
            return
        for task in self.repository.list_tasks(states=[TaskState.PREFLIGHT], limit=1000):
            if task.attempt_nonce is not None:
                continue
            try:
                report = self._check(self.repository.task_record(task.id))
            except PreflightPending:
                continue
            except Exception:
                report = {"passed": False, "code": "PREFLIGHT_ERROR"}
            self.repository.complete_preflight(task.id, expected_version=task.version, report=report, passed=report["passed"])

    def _submit(self, task_id, expected_version):
        # Do not mutate a draft when no real validation capability exists.
        if self.preflight is None and self.repository.get_task(task_id).kind != "asset_prepare":
            raise TaskServiceUnavailable("PREFLIGHT_UNAVAILABLE")
        task = self.repository.get_task(task_id)
        if task.version != expected_version:
            raise VersionConflict("Task version changed")
        if task.state == TaskState.CREATED:
            task = self.repository.transition(task_id, expected_state=task.state, expected_version=task.version,
                                              target="PREFLIGHT", reason="submitted")
        elif task.state != TaskState.PREFLIGHT or task.attempt_nonce is not None:
            raise Conflict("Only an unlaunched draft/preflight task can be submitted")
        try:
            report = self._check(self.repository.task_record(task_id))
        except PreflightPending:
            return task
        except Exception:
            report = {"passed": False, "code": "PREFLIGHT_ERROR"}
        return self.repository.complete_preflight(task_id, expected_version=task.version,
                                                  report=report, passed=report["passed"])

    def _cancel(self, task_id, expected_version, request_id):
        task = self.repository.get_task(task_id)
        if task.state == TaskState.CANCELLED:
            return task
        if task.version != expected_version:
            raise VersionConflict("Task version changed")
        if task.state in {TaskState.CREATED, TaskState.PREFLIGHT, TaskState.QUEUED} and task.attempt_nonce is None:
            return self.repository.transition(task_id, expected_state=task.state, expected_version=task.version,
                                              target="CANCELLED", reason="cancelled_before_launch")
        if task.state == TaskState.QUEUED:
            row = self.repository.task_record(task_id)
            observation = self._inspect(row)
            if observation.status == "unlaunched" and observation.release_evidence:
                task = self.repository.finalize(task_id, expected_version=task.version, expected_nonce=task.attempt_nonce,
                                                target="CANCELLED", outcome="cancelled", exit_evidence=observation.release_evidence)
                return self.repository.release_resource(task_id, expected_version=task.version, evidence=observation.release_evidence)
        return self._request_stop(task_id, expected_version=expected_version, request_id=request_id,
                                  mode="boundary", save_checkpoint=False)

    def _request_stop(self, task_id, expected_version, request_id, mode, save_checkpoint):
        task = self.repository.get_task(task_id)
        return self.repository.request_stop(task_id, expected_version=expected_version, expected_nonce=task.attempt_nonce,
                                            request_id=request_id, mode=mode, save_checkpoint=save_checkpoint)

    def _health(self, row, health, reason, heartbeat=None):
        self.repository.set_health(row["id"], expected_version=row["version"], expected_nonce=row["attempt_nonce"],
                                   health=health, reason=reason,
                                   heartbeat_at=heartbeat.timestamp if heartbeat else None,
                                   phase=heartbeat.phase if heartbeat else row["phase"])

    def _inspect(self, row):
        from .reconcile import inspect_attempt
        process = self._processes.get(row["id"])
        exit_code = process.poll() if process is not None else None
        if exit_code is None:
            exit_code = row["exit_code"]
        options = {"owned_exit_code": exit_code, "heartbeat_timeout": self.heartbeat_timeout}
        if self.inspector is None:
            # The incremental importer owns event validation/projection. Avoid
            # rescanning the entire JSONL every tick while draining a backlog.
            options["validate_events"] = False
        return (self.inspector or inspect_attempt)(row, self.workspace, **options)

    def _reconcile_all(self, *, allow_start):
        # Snapshot IDs before changing states; no OFFSET over a shrinking filter.
        with self.database.read() as connection:
            ids = [row[0] for row in connection.execute(
                "SELECT id FROM tasks WHERE reserved_resource IS NOT NULL OR state='FINALIZING' ORDER BY created_at,id")]
        for task_id in ids:
            if self._stop.is_set():
                return
            try:
                self._reconcile_one(task_id, allow_start=allow_start)
            except (Conflict, OSError, ValueError, RuntimeError):
                row = self.repository.task_record(task_id)
                self._health(row, "blocked", "RECONCILE_ERROR")

    @staticmethod
    def _publish(files, control):
        relative = f"control/{control.request_id}.json"
        previous = files.read_model(relative, ControlFile, missing_ok=True)
        if previous is None:
            files.write_control(control)
        elif previous != control:
            raise Conflict("Persisted and disk control differ")

    def _acks(self, task_id, files):
        payload = self.repository.payload(task_id)
        for request_id in payload.get("control_requests", {}):
            for stage in ("seen", "applied", "rejected", "too_late"):
                ack = files.read_model(f"ack/{request_id}.{stage}.json", ControlAck, missing_ok=True)
                if ack is not None:
                    row = self.repository.task_record(task_id)
                    self.repository.observe_stop(task_id, expected_version=row["version"], ack=ack)

    def _reconcile_one(self, task_id, *, allow_start):
        from .processes.identity import terminate_worker
        row = self.repository.task_record(task_id)
        observation = self._inspect(row)
        process = self._processes.get(task_id)
        if observation.status == "exited" and process is not None:
            # poll() at the beginning of inspection may precede actual exit;
            # the OS/Job checks later in that same inspection can observe it.
            # Do not classify a handle-owned exit as restart-unknown merely
            # because the first sample was None.
            if process.poll() is None:
                return  # Original handle still pending; keep reservation.
            observation = self._inspect(row)
        if observation.status == "blocked":
            self._health(row, "blocked", observation.error.code if observation.error else "UNKNOWN_IDENTITY")
            return
        if observation.status == "unlaunched":
            if observation.release_evidence and row["reserved_resource"]:
                if row["state"] in {state.value for state in TERMINAL_STATES}:
                    self.repository.release_resource(task_id, expected_version=row["version"], evidence=observation.release_evidence)
                elif row["stop_request_id"]:
                    task = self.repository.finalize(task_id, expected_version=row["version"], expected_nonce=row["attempt_nonce"],
                                                    target="CANCELLED", outcome="cancelled", exit_evidence=observation.release_evidence)
                    self.repository.release_resource(task_id, expected_version=task.version, evidence=observation.release_evidence)
            return  # Dispatch is separate and happens only after startup scan.
        if observation.identity is not None and row["worker_pid"] is None:
            self.repository.bind_spawn_identity(task_id, expected_version=row["version"], identity=observation.identity)
            row = self.repository.task_record(task_id)
        if observation.ready and row["worker_identity_json"] == "{}" and row["state"] == "QUEUED":
            self.repository.record_identity(task_id, expected_version=row["version"], identity=observation.identity)
            row = self.repository.task_record(task_id)
        imported = self.event_importer.import_task(task_id, final=observation.status == "exited",
            expected_final_seq=observation.result.final_source_seq
                if observation.status == "exited" and observation.result is not None else None)
        files = AttemptFiles(self.workspace, task_id, row["attempt_nonce"])
        try:
            self._acks(task_id, files)
        except (OSError, ValueError, RuntimeError):
            # Invalid ack evidence must forbid cancellation, but cannot prevent
            # FAILED finalization once root + complete tree exit are proven.
            if observation.status != "exited" or observation.terminal_state != TaskState.FAILED:
                raise
        row = self.repository.task_record(task_id)
        payload = json.loads(row["payload_json"])
        if observation.status == "live":
            if (row["state"] == "QUEUED" and observation.ready and not row["stop_request_id"]
                    and allow_start and imported.gap is None):
                try:
                    report = self._check(row)
                    prior = json.loads(row["preflight_report_json"])
                    authorized = report["passed"] and report.get("fingerprint") == prior.get("fingerprint")
                except Exception:
                    authorized = False
                if not authorized:
                    self._health(row, "blocked", "PREFLIGHT_NOT_CONFIRMED")
                    return  # No start; caller may cancel, otherwise ready timeout exits.
            self._health(row, "blocked" if imported.gap else observation.health,
                         "EVENT_STREAM_GAP" if imported.gap else "WORKER_" + observation.health.upper(),
                         observation.heartbeat)
            row = self.repository.task_record(task_id)
            if row["state"] in {state.value for state in TERMINAL_STATES}:
                self._health(row, "blocked", "TERMINAL_WORKER_STILL_LIVE")
                return
            for value in payload.get("control_requests", {}).values():
                self._publish(files, ControlFile.model_validate(value))
            if row["stop_mode"] == "force" and "force_termination" not in payload:
                if observation.result is not None:
                    age = (datetime.now(timezone.utc) - datetime.fromisoformat(observation.result.finished_at.replace("Z", "+00:00"))).total_seconds()
                    if -1 <= age < 2:
                        return  # Give a just-published result time to exit normally.
                registered = IdentityFile.model_validate(json.loads(row["worker_identity_json"]) or payload["spawn_identity"])
                if terminate_worker(observation.identity, registered, observation.launch):
                    self._point("after_force_exit", task_id)
                    self.repository.record_force_termination(task_id, expected_version=row["version"],
                        expected_nonce=row["attempt_nonce"], request_id=row["stop_request_id"],
                        pid=registered.pid, process_create_time=registered.process_create_time, terminated_at=utc_now())
                return
            if (row["state"] == "QUEUED" and observation.ready and not row["stop_request_id"]
                    and allow_start and imported.gap is None):
                self.repository.authorize_start(task_id, expected_version=row["version"], expected_nonce=row["attempt_nonce"])
                self._point("after_running", task_id)
                payload = self.repository.payload(task_id)
                row = self.repository.task_record(task_id)
            if row["state"] == "RUNNING" and payload.get("start_control"):
                self._publish(files, ControlFile.model_validate(payload["start_control"]))
                self._point("after_start", task_id)
            return

        evidence = observation.release_evidence
        if evidence is None:
            self._health(row, "blocked", "NO_TREE_EXIT_PROOF")
            return
        if row["state"] in {state.value for state in TERMINAL_STATES}:
            if row["reserved_resource"]:
                self.repository.release_resource(task_id, expected_version=row["version"], evidence=evidence)
            self._processes.pop(task_id, None)
            return
        process = self._processes.get(task_id)
        exit_code = process.poll() if process is not None else row["exit_code"]
        if row["state"] == "RUNNING":
            self.repository.begin_finalizing(task_id, expected_version=row["version"], expected_nonce=row["attempt_nonce"],
                                              exit_evidence=evidence, exit_code=exit_code)
            self._point("after_finalizing", task_id)
            row = self.repository.task_record(task_id)
        # Process exit is not enough: all valid final events/projections must
        # commit before terminal state and resource release. Each tick is bounded.
        if imported.has_more and imported.gap is None:
            return
        target = observation.terminal_state
        if target is None:
            self._health(row, "blocked", "NO_FINAL_DECISION")
            return
        error = observation.error
        events_complete = (imported.gap is None and not imported.pending_tail and
                           (observation.result is None or
                            imported.last_source_seq == observation.result.final_source_seq))
        if not events_complete:
            target = TaskState.FAILED
            error = ProtocolError(code="EVENT_STREAM_GAP", message="Worker event stream could not be fully projected")
        if row["run_id"] and observation.result and observation.result.pipeline_run_id is not None:
            run = self.repository.get_run(row["run_id"])
            if (run.pipeline_run_id, run.run_dir) != (observation.result.pipeline_run_id, observation.result.run_dir):
                target = TaskState.FAILED
                error = ProtocolError(code="FINAL_RUN_BINDING_INVALID", message="Result differs from the verified Run binding")
        outcome = {TaskState.COMPLETED: "success", TaskState.CANCELLED: "cancelled",
                   TaskState.FAILED: "failed", TaskState.INTERRUPTED: "interrupted"}[target]
        # Keep the underlying outcome if final evidence failed after execution.
        if observation.result is not None and target == TaskState.FAILED:
            outcome = observation.result.outcome.value
        task = self.repository.finalize(task_id, expected_version=row["version"], expected_nonce=row["attempt_nonce"],
            target=target, outcome=outcome, error=error, exit_code=exit_code,
            result=observation.result, exit_evidence=evidence, bind_result=False,
            summary={"events_complete": events_complete,
                     "final_source_seq": observation.result.final_source_seq if observation.result else None})
        self._point("after_terminal", task_id)
        if task.reserved_resource is not None:
            self.repository.release_resource(task_id, expected_version=task.version, evidence=evidence)
        self._processes.pop(task_id, None)

    def _dispatch(self):
        self._advance_preflights()
        # Snapshot the ordered queue before mutating it. A page full of blocked
        # GPU requests must not permanently hide a later runnable CPU request.
        with self.database.read() as connection:
            ids = [row[0] for row in connection.execute(
                "SELECT id FROM tasks WHERE state='QUEUED' "
                "ORDER BY priority DESC,coalesce(queued_at,created_at),id")]
        for task_id in ids:
            if self._stop.is_set():
                return
            task = self.repository.get_task(task_id)
            row = self.repository.task_record(task.id)
            if row["attempt_nonce"] is not None:
                try:
                    if self._inspect(row).status == "unlaunched":
                        self._spawn_reserved(row)
                except (Conflict, OSError, ValueError, RuntimeError):
                    self._health(self.repository.task_record(task.id), "blocked", "LAUNCH_PREPARATION_FAILED")
                continue
            try:
                report = self._check(row)
            except PreflightPending:
                continue
            except TaskServiceUnavailable:
                self._health(row, "blocked", "PREFLIGHT_UNAVAILABLE")
                continue
            except Exception:
                report = {"passed": False, "code": "PREFLIGHT_ERROR"}
            prior = json.loads(row["preflight_report_json"])
            if not report["passed"] or report.get("fingerprint") != prior.get("fingerprint"):
                task = self.repository.transition(task.id, expected_state="QUEUED", expected_version=row["version"],
                    target="PREFLIGHT", reason="inputs_changed_or_invalid")
                if not report["passed"]:
                    self.repository.complete_preflight(task.id, expected_version=task.version, report=report, passed=False)
                continue
            if report.get("wait_reasons"):
                self._health(row, "blocked", report["wait_reasons"][0])
                continue
            if task.kind == "train" and not getattr(self.preflight, "execution_enabled", True):
                self._health(row, "blocked", "TRAINING_EXECUTOR_UNAVAILABLE")
                continue
            try:
                payload = json.loads(row["payload_json"])
                nonce = str(uuid4())
                files = AttemptFiles(self.workspace, task.id, nonce)
                values = {"schema_version": 1, "task_id": task.id, "run_id": task.run_id, "attempt_nonce": nonce,
                          "kind": task.kind, "created_at": utc_now(), "executable": payload.get('input_snapshot', {}).get('execution_policy', {}).get('values', {}).get('python_executable', str(Path(sys.executable).resolve())),
                          "cwd": str(Path(__file__).resolve().parents[1]), "task_dir": str(files.directory),
                          "submission_path": str(files.path("submission.json")), "resource": task.resource,
                          "config_digest": payload.get("config_digest"), "launch_digest": "0" * 64}
                launch = LaunchFile(**values)
                launch = launch.model_copy(update={"launch_digest": launch_digest(launch)})
                self.repository.reserve(task.id, expected_version=row["version"], attempt_nonce=nonce,
                                        launch_digest=launch.launch_digest, launch=launch)
                self._point("after_reserve", task.id)
                self._spawn_reserved(self.repository.task_record(task.id))
            except ResourceBusy:
                continue
            except (ValueError, OSError, RuntimeError):
                row = self.repository.task_record(task.id)
                if row["attempt_nonce"] is None:
                    self.repository.finalize(task.id, expected_version=row["version"], expected_nonce=None,
                                             target="FAILED", outcome="failed",
                                             error=ProtocolError(code="LAUNCH_INVALID", message="Launch input could not be prepared"))
                else:
                    self._health(row, "blocked", "LAUNCH_PREPARATION_FAILED")

    def _spawn_reserved(self, row):
        from .processes.identity import observe_spawn
        from .processes.windows import launch_worker
        payload = json.loads(row["payload_json"])
        if payload.get("spawn_intent"):
            return
        # A backend can restart between reservation and actual creation. Recheck
        # the fingerprint before reusing that unlaunched reservation.
        try:
            report = self._check(row)
        except PreflightPending:
            return
        except TaskServiceUnavailable:
            self._health(row, "blocked", "PREFLIGHT_UNAVAILABLE")
            return
        prior = json.loads(row["preflight_report_json"])
        if not report["passed"] or report.get("fingerprint") != prior.get("fingerprint"):
            evidence = ReleaseEvidence(attempt_nonce=row["attempt_nonce"], kind="never_spawned", checked_at=utc_now(),
                                       reason="Inputs changed before the durable spawn gate")
            task = self.repository.release_resource(row["id"], expected_version=row["version"], evidence=evidence)
            task = self.repository.transition(task.id, expected_state="QUEUED", expected_version=task.version,
                                              target="PREFLIGHT", reason="inputs_changed_before_spawn")
            if not report["passed"]:
                self.repository.complete_preflight(task.id, expected_version=task.version, report=report, passed=False)
            return
        launch = LaunchFile.model_validate(payload["prepared_launch"])
        files = AttemptFiles(self.workspace, row["id"], row["attempt_nonce"])
        # Do not include mutable Supervisor control history in immutable input.
        submission = {key: value for key, value in payload.items() if key not in {
            "prepared_launch", "spawn_intent", "spawn_identity", "start_control", "control_requests",
            "control_acks", "force_termination", "health_reason", "finalization"}}
        try:
            if files.directory.exists():
                if files.load_launch() != launch:
                    raise Conflict("Prepared launch differs")
                files.read_submission(launch)
            else:
                files.prepare(launch, submission)
        except Exception:
            evidence = ReleaseEvidence(attempt_nonce=row["attempt_nonce"], kind="never_spawned",
                                       checked_at=utc_now(), reason="Preparation failed before the durable spawn gate")
            task = self.repository.finalize(row["id"], expected_version=row["version"], expected_nonce=row["attempt_nonce"],
                target="FAILED", outcome="failed", exit_evidence=evidence,
                error=ProtocolError(code="PREPARE_FAILED", message="Launch files could not be prepared"))
            self.repository.release_resource(task.id, expected_version=task.version, evidence=evidence)
            return
        self._point("after_prepare", row["id"])
        task = self.repository.begin_spawn(row["id"], expected_version=row["version"], expected_nonce=row["attempt_nonce"])
        self._point("before_spawn", task.id)
        try:
            process = (self.launcher or launch_worker)(launch, self.workspace)
        except OSError:
            # The fixed Popen launcher propagates CreateProcess failure. A test
            # wrapper that spawned and then crashed must use the crash hook,
            # not misrepresent that as a no-process creation failure.
            evidence = ReleaseEvidence(attempt_nonce=task.attempt_nonce, kind="never_spawned", checked_at=utc_now(),
                                       reason="CreateProcess rejected this launch before returning a process")
            task = self.repository.finalize(task.id, expected_version=task.version, expected_nonce=task.attempt_nonce,
                target="FAILED", outcome="failed", exit_evidence=evidence,
                error=ProtocolError(code="SPAWN_FAILED", message="Windows could not create the Worker"))
            self.repository.release_resource(task.id, expected_version=task.version, evidence=evidence)
            return
        self._processes[task.id] = process
        self._point("after_spawn", task.id)
        actual = observe_spawn(process, launch.executable)
        identity = IdentityFile(schema_version=1, task_id=task.id, run_id=task.run_id, attempt_nonce=task.attempt_nonce,
                                pid=actual.pid, process_create_time=actual.process_create_time,
                                executable=actual.executable, cwd=launch.cwd, launch_digest=launch.launch_digest,
                                created_at=utc_now())
        self.repository.bind_spawn_identity(task.id, expected_version=task.version, identity=identity)
        self._point("after_pid", task.id)
