"""Local-session Task API; all lifecycle operations enter the Supervisor actor."""
from __future__ import annotations

from typing import Annotated

from fastapi import APIRouter, Query, Request
from fastapi.encoders import jsonable_encoder
from starlette.responses import JSONResponse

from ..contracts import TaskDTO, TaskState, UUIDString
from ..repository import Conflict, IdempotencyConflict, NotFound, ResourceBusy, TrainSubmission, VersionConflict
from ..security import error_response
from ..tasks import (CancelTaskRequest, StopTaskRequest, TaskCreationResponse,
                     TaskListResponse, TaskService, TaskServiceUnavailable, TaskVersionRequest)


_UNAVAILABLE_MESSAGES = {
    "SUPERVISOR_UNAVAILABLE": "Task management is not ready; retry with the same request identity.",
    "PREFLIGHT_UNAVAILABLE": "Training preflight is not implemented; the draft has not been queued.",
    "TASK_MANAGEMENT_DISABLED": "Task management is not enabled for this application.",
}


def _invoke(request, operation):
    """Only known, fixed messages cross the HTTP boundary."""
    try:
        return operation()
    except TaskServiceUnavailable as error:
        return error_response(503, error.code, _UNAVAILABLE_MESSAGES[error.code], request.state.request_id)
    except NotFound:
        return error_response(404, "TASK_NOT_FOUND", "Task was not found.", request.state.request_id)
    except IdempotencyConflict:
        return error_response(409, "IDEMPOTENCY_CONFLICT", "The idempotency key belongs to different input.", request.state.request_id)
    except VersionConflict:
        return error_response(409, "TASK_VERSION_CONFLICT", "Task changed; reload its current version.", request.state.request_id)
    except ResourceBusy:
        return error_response(409, "RESOURCE_BUSY", "The requested resource is reserved.", request.state.request_id)
    except Conflict:
        return error_response(409, "TASK_CONFLICT", "The operation conflicts with the current task state.", request.state.request_id)
    except TimeoutError:
        return error_response(503, "SUPERVISOR_UNAVAILABLE", _UNAVAILABLE_MESSAGES["SUPERVISOR_UNAVAILABLE"], request.state.request_id)


def router_factory(service: TaskService) -> APIRouter:
    router = APIRouter(prefix="/api/v1/tasks", tags=["tasks"])

    @router.post("", response_model=TaskCreationResponse, status_code=201)
    def create_task(request: Request, body: TrainSubmission):
        # Duplicate headers must not silently select one request identity.
        keys = request.headers.getlist("idempotency-key")
        if len(keys) != 1 or not 1 <= len(keys[0]) <= 256 or any(ord(char) < 33 or ord(char) > 126 for char in keys[0]):
            return error_response(400, "INVALID_IDEMPOTENCY_KEY", "Supply one nonblank Idempotency-Key of at most 256 visible ASCII characters.", request.state.request_id)
        result = _invoke(request, lambda: service.create_train(body, idempotency_key=keys[0]))
        if isinstance(result, JSONResponse):
            return result
        response = TaskCreationResponse(task=result.task, run=result.run, replayed=result.replayed)
        return JSONResponse(jsonable_encoder(response), status_code=200 if result.replayed else 201)

    @router.get("", response_model=TaskListResponse)
    def list_tasks(request: Request, state: Annotated[list[TaskState] | None, Query()] = None,
                   limit: Annotated[int, Query(ge=1, le=500)] = 100,
                   offset: Annotated[int, Query(ge=0)] = 0):
        result = _invoke(request, lambda: service.list_tasks(states=state, limit=limit, offset=offset))
        if isinstance(result, JSONResponse):
            return result
        return TaskListResponse(items=result, limit=limit, offset=offset)

    @router.get("/{task_id}", response_model=TaskDTO)
    def get_task(task_id: UUIDString, request: Request):
        return _invoke(request, lambda: service.get_task(task_id))

    @router.post("/{task_id}/submit", response_model=TaskDTO, status_code=202)
    def submit_task(task_id: UUIDString, request: Request, body: TaskVersionRequest):
        return _invoke(request, lambda: service.submit(task_id, expected_version=body.expected_version))

    @router.get("/{task_id}/preflight")
    def preflight_report(task_id: UUIDString, request: Request):
        return _invoke(request, lambda: service.preflight_report(task_id))

    @router.post("/{task_id}/cancel", response_model=TaskDTO, status_code=202)
    def cancel_task(task_id: UUIDString, request: Request, body: CancelTaskRequest):
        return _invoke(request, lambda: service.cancel(task_id, **body.model_dump()))

    @router.post("/{task_id}/stop", response_model=TaskDTO, status_code=202)
    def stop_task(task_id: UUIDString, request: Request, body: StopTaskRequest):
        return _invoke(request, lambda: service.stop(task_id, **body.model_dump()))

    return router
