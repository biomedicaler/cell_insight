"""Run results and explicit selected-checkpoint resume creation."""
from typing import Annotated

from fastapi import APIRouter, Query, Request
from fastapi.encoders import jsonable_encoder
from starlette.responses import JSONResponse

from ..contracts import TaskState, UUIDString
from ..configuration.service import ConfigurationError
from ..configuration.revision import RevisionChanged
from ..repository import Conflict, IdempotencyConflict, NotFound
from ..resume import ResumeInput, ResumeRejected
from ..runs import RunUpdate
from ..security import error_response
from ..tasks import TaskServiceUnavailable


def invoke(request, operation):
    try:
        return operation()
    except ResumeRejected as error:
        details = [{"path": item.get("path", ""), "code": item["code"],
                    "message": item.get("message", "Resume preflight rejected this input."), "related_paths": []}
                   for item in error.report.get("errors", [])]
        return error_response(422, "RESUME_PREFLIGHT_FAILED", "Resume preflight failed; no Run was created.", request.state.request_id, details)
    except NotFound:
        return error_response(404, "RUN_RESOURCE_NOT_FOUND", "Run, Experiment or artifact not found.", request.state.request_id)
    except IdempotencyConflict:
        return error_response(409, "IDEMPOTENCY_CONFLICT", "The key belongs to another request.", request.state.request_id)
    except Conflict as error:
        return error_response(409, "RUN_CONFLICT", str(error), request.state.request_id)
    except ConfigurationError as error:
        return error_response(error.status, error.code, str(error), request.state.request_id, error.details)
    except RevisionChanged:
        return error_response(409, "CONFIGURATION_CODE_CHANGED", "Restart and reload the schema.", request.state.request_id)
    except TaskServiceUnavailable:
        return error_response(503, "RUN_SERVICE_UNAVAILABLE", "Task management is not ready.", request.state.request_id)
    except (ValueError, TypeError, KeyError):
        return error_response(422, "RUN_INPUT_INVALID", "Run input or saved evidence is invalid.", request.state.request_id)
    except OSError:
        return error_response(409, "RUN_EVIDENCE_UNAVAILABLE", "Required local evidence is unavailable.", request.state.request_id)


def router_factory(service, resume):
    router = APIRouter(prefix="/api/v1/runs", tags=["runs"])

    @router.get("")
    def list_runs(request: Request, experiment_id: UUIDString | None = None, status: TaskState | None = None,
                  archived: bool = False, limit: Annotated[int, Query(ge=1, le=500)] = 100,
                  offset: Annotated[int, Query(ge=0)] = 0):
        return invoke(request, lambda: service.list(experiment_id=experiment_id, status=status, archived=archived, limit=limit, offset=offset))

    @router.get("/{run_id}")
    def get(run_id: UUIDString, request: Request):
        return invoke(request, lambda: service.get(run_id))

    @router.patch("/{run_id}")
    def update(run_id: UUIDString, body: RunUpdate, request: Request):
        return invoke(request, lambda: service.update(run_id, body))

    @router.get("/{run_id}/configuration")
    def configuration(run_id: UUIDString, request: Request):
        return invoke(request, lambda: service.configuration(run_id))

    @router.get("/{run_id}/environment")
    def environment(run_id: UUIDString, request: Request):
        return invoke(request, lambda: service.environment(run_id))

    @router.get("/{run_id}/results")
    def results(run_id: UUIDString, request: Request):
        return invoke(request, lambda: service.result(run_id))

    @router.get("/{run_id}/artifacts")
    def artifacts(run_id: UUIDString, request: Request, limit: Annotated[int, Query(ge=1, le=500)] = 100,
                  offset: Annotated[int, Query(ge=0)] = 0):
        def operation():
            service.get(run_id)
            return service.artifacts.list(run_id=run_id, limit=limit, offset=offset)
        return invoke(request, operation)

    @router.post("/{run_id}/resume", status_code=201)
    def create_resume(run_id: UUIDString, body: ResumeInput, request: Request):
        keys = request.headers.getlist("idempotency-key")
        if len(keys) != 1 or not 1 <= len(keys[0]) <= 256 or any(not 33 <= ord(c) <= 126 for c in keys[0]):
            return error_response(400, "INVALID_IDEMPOTENCY_KEY", "Supply one visible ASCII Idempotency-Key.", request.state.request_id)
        def operation():
            created = resume.create(run_id, body, idempotency_key=keys[0])
            return JSONResponse(jsonable_encoder(created), status_code=200 if created.replayed else 201)
        return invoke(request, operation)

    return router
