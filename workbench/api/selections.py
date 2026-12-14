"""Basic catalog, manifest selection and explicit preparation API."""
from typing import Annotated

from fastapi import APIRouter, Request
from fastapi.encoders import jsonable_encoder
from pydantic import Field, StrictInt, StrictStr
from starlette.responses import JSONResponse

from .configurations import ConfigurationInput
from .tasks import _invoke as invoke_task
from ..catalog import model_catalog
from ..configuration.service import ConfigurationError
from ..configuration.revision import RevisionChanged
from ..contracts import Contract, UUIDString
from ..db import DEFAULT_EXPERIMENT_ID
from ..security import error_response
from ..tasks import TaskServiceUnavailable


class PreflightInput(Contract):
    configuration: ConfigurationInput
    trusted_weight_paths: Annotated[list[StrictStr], Field(max_length=16)] = Field(default_factory=list)


class PreparedTaskInput(Contract):
    experiment_id: UUIDString = DEFAULT_EXPERIMENT_ID
    priority: StrictInt = 0


def router_factory(service, tasks):
    router = APIRouter(prefix="/api/v1", tags=["preflight"])

    def invoke(request, operation):
        try:
            return operation()
        except TaskServiceUnavailable:
            return error_response(503, "PREFLIGHT_UNAVAILABLE", "Preflight service is not ready.", request.state.request_id)
        except ConfigurationError as error:
            return error_response(error.status, error.code, str(error), request.state.request_id, error.details)
        except RevisionChanged:
            return error_response(409, "CONFIGURATION_CODE_CHANGED", "Restart the backend and reload the schema.", request.state.request_id)
        except FileNotFoundError:
            return error_response(404, "INPUT_NOT_FOUND", "Prepared input or local file was not found.", request.state.request_id)
        except (ValueError, TypeError, KeyError):
            return error_response(422, "INPUT_INVALID", "Input cannot be inspected or its snapshot is invalid.", request.state.request_id)
        except OSError:
            return error_response(503, "INPUT_IO_FAILED", "Local input operation failed.", request.state.request_id)

    @router.get("/catalog/models")
    def models(request: Request):
        def load():
            service._ready()
            return model_catalog()
        return invoke(request, load)

    @router.post("/dataset-selections/resolve")
    @router.post("/configurations/preflight")
    def preflight(request: Request, body: PreflightInput):
        return invoke(request, lambda: service.prepare(body.configuration.model_dump(exclude_none=True),
                      trusted_weight_paths=body.trusted_weight_paths))

    @router.post("/training-inputs")
    def prepare(request: Request, body: PreflightInput):
        return invoke(request, lambda: service.prepare(body.configuration.model_dump(exclude_none=True),
                      trusted_weight_paths=body.trusted_weight_paths, persist=True))

    @router.get("/training-inputs/{preparation_id}")
    def get(preparation_id: UUIDString, request: Request):
        return invoke(request, lambda: service.get(preparation_id))

    @router.post("/training-inputs/{preparation_id}/tasks", status_code=201)
    def create(preparation_id: UUIDString, request: Request, body: PreparedTaskInput):
        keys = request.headers.getlist("idempotency-key")
        if len(keys) != 1 or not 1 <= len(keys[0]) <= 256 or any(not 33 <= ord(c) <= 126 for c in keys[0]):
            return error_response(400, "INVALID_IDEMPOTENCY_KEY", "Supply one visible ASCII Idempotency-Key.", request.state.request_id)
        def operation():
            submission = service.submission(preparation_id, **body.model_dump())
            result = invoke_task(request, lambda: tasks.create_train(submission, idempotency_key=keys[0]))
            if isinstance(result, JSONResponse):
                return result
            return JSONResponse(jsonable_encoder(result), status_code=200 if result.replayed else 201)
        return invoke(request, operation)

    return router
