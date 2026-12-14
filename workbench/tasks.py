"""Task service facade for the single Supervisor actor.

This layer has no scheduler, SQL, process control or training validation. Every
operation enters the Supervisor readiness gate. Writes enter its actor; reads
use independent WAL snapshots without waiting for process reconciliation.
Test executors/preflight adapters are never
accepted through this service's public request contracts.
"""
from __future__ import annotations

from typing import Protocol

from pydantic import StrictBool, model_validator

from .contracts import (Contract, PositiveInt, RunDTO, StopMode, TaskDTO,
                        TaskState, UUIDString)
from .repository import CreationResult, TrainSubmission


class TaskServiceUnavailable(RuntimeError):
    """Expected service gate; code is server-selected, not exception text."""

    def __init__(self, code: str = "SUPERVISOR_UNAVAILABLE"):
        if code not in {"SUPERVISOR_UNAVAILABLE", "PREFLIGHT_UNAVAILABLE", "TASK_MANAGEMENT_DISABLED"}:
            raise ValueError("Unknown task service availability code")
        self.code = code
        super().__init__(code)


class SupervisorUnavailable(TaskServiceUnavailable):
    def __init__(self):
        super().__init__("SUPERVISOR_UNAVAILABLE")


class SupervisorActor(Protocol):
    def call(self, action: str, **kwargs): ...


class TaskVersionRequest(Contract):
    expected_version: PositiveInt


class CancelTaskRequest(TaskVersionRequest):
    request_id: UUIDString


class StopTaskRequest(CancelTaskRequest):
    mode: StopMode
    save_checkpoint: StrictBool

    @model_validator(mode="after")
    def force_cannot_save(self):
        if self.mode == StopMode.FORCE and self.save_checkpoint:
            raise ValueError("Force termination cannot promise a saved checkpoint")
        return self


class TaskCreationResponse(Contract):
    task: TaskDTO
    run: RunDTO | None
    replayed: StrictBool


class TaskListResponse(Contract):
    items: list[TaskDTO]
    limit: PositiveInt
    offset: int


class TaskService:
    def __init__(self, supervisor: SupervisorActor):
        self.supervisor = supervisor

    def create_train(self, submission: TrainSubmission, *, idempotency_key: str) -> CreationResult:
        return self.supervisor.call("create_train", submission=submission, idempotency_key=idempotency_key)

    def list_tasks(self, *, states: list[TaskState] | None = None, limit: int = 100, offset: int = 0) -> list[TaskDTO]:
        return self.supervisor.call("list_tasks", states=states, limit=limit, offset=offset)

    def get_task(self, task_id: str) -> TaskDTO:
        return self.supervisor.call("get_task", task_id=task_id)

    def submit(self, task_id: str, *, expected_version: int) -> TaskDTO:
        return self.supervisor.call("submit", task_id=task_id, expected_version=expected_version)

    def preflight_report(self, task_id: str):
        return self.supervisor.call("preflight_report", task_id=task_id)

    def cancel(self, task_id: str, *, expected_version: int, request_id: str) -> TaskDTO:
        return self.supervisor.call("cancel", task_id=task_id, expected_version=expected_version, request_id=request_id)

    def stop(self, task_id: str, *, expected_version: int, request_id: str,
             mode: StopMode, save_checkpoint: bool) -> TaskDTO:
        return self.supervisor.call("stop", task_id=task_id, expected_version=expected_version,
                                    request_id=request_id, mode=mode, save_checkpoint=save_checkpoint)
