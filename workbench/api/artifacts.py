"""Local trusted asset task creation and metadata queries; no Web deserialization."""
from typing import Annotated

from fastapi import APIRouter, Query, Request
from fastapi.encoders import jsonable_encoder
from starlette.responses import JSONResponse

from ..artifacts import AssetInput
from ..contracts import UUIDString
from ..repository import Conflict, NotFound
from ..security import error_response
from ..tasks import TaskServiceUnavailable


def router_factory(service):
    router = APIRouter(prefix="/api/v1/artifacts", tags=["artifacts"])

    def invoke(request, operation):
        try:
            return operation()
        except NotFound:
            return error_response(404, "ARTIFACT_NOT_FOUND", "Artifact not found.", request.state.request_id)
        except Conflict:
            return error_response(409, "ARTIFACT_CONFLICT", "Artifact or request identity conflicts with this operation.", request.state.request_id)
        except TaskServiceUnavailable:
            return error_response(503, "ARTIFACT_SERVICE_UNAVAILABLE", "Task management is not ready.", request.state.request_id)
        except (ValueError, KeyError, TypeError):
            return error_response(422, "ASSET_INPUT_INVALID", "Asset input is invalid.", request.state.request_id)
        except OSError:
            return error_response(409, "ARTIFACT_UNAVAILABLE", "Artifact source is missing or unreadable.", request.state.request_id)

    def create(request, operation):
        keys = request.headers.getlist("idempotency-key")
        if len(keys) != 1 or not 1 <= len(keys[0]) <= 256 or any(not 33 <= ord(c) <= 126 for c in keys[0]):
            return error_response(400, "INVALID_IDEMPOTENCY_KEY", "Supply one visible ASCII Idempotency-Key.", request.state.request_id)
        def result():
            created = operation(keys[0])
            return JSONResponse(jsonable_encoder(created), status_code=200 if created.replayed else 201)
        return invoke(request, result)

    @router.post("/register", status_code=201)
    def register(request: Request, body: AssetInput):
        return create(request, lambda key: service.register(body, idempotency_key=key))

    @router.post("/{artifact_id}/pin", status_code=201)
    def pin(artifact_id: UUIDString, request: Request):
        return create(request, lambda key: service.pin(artifact_id, idempotency_key=key))

    @router.get("")
    def list_artifacts(request: Request, run_id: UUIDString | None = None,
                       include_pins: bool = False,
                       limit: Annotated[int, Query(ge=1, le=500)] = 100,
                       offset: Annotated[int, Query(ge=0)] = 0):
        return invoke(request, lambda: service.list(run_id=run_id, limit=limit, offset=offset, include_pins=include_pins))

    @router.get("/{artifact_id}")
    def get(artifact_id: UUIDString, request: Request):
        return invoke(request, lambda: service.get(artifact_id))

    return router
