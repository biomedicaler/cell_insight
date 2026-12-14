from fastapi import APIRouter, Request
from fastapi.encoders import jsonable_encoder
from starlette.responses import JSONResponse
from .runs import invoke
from ..tasks import TaskVersionRequest
from ..contracts import UUIDString
from ..security import error_response


def router_factory(service):
    router = APIRouter(prefix='/api/v1/tasks', tags=['tasks'])
    @router.post('/{task_id}/retry', status_code=201)
    def retry(task_id: UUIDString, request: Request, body: TaskVersionRequest):
        keys = request.headers.getlist('idempotency-key')
        if len(keys) != 1 or not 1 <= len(keys[0]) <= 256 or any(not 33 <= ord(c) <= 126 for c in keys[0]):
            return error_response(400, 'INVALID_IDEMPOTENCY_KEY', 'Supply one visible ASCII Idempotency-Key.', request.state.request_id)
        def operation():
            value = service.create(task_id, body.expected_version, idempotency_key=keys[0])
            return JSONResponse(jsonable_encoder(value), status_code=200 if value.replayed else 201)
        return invoke(request, operation)
    return router
