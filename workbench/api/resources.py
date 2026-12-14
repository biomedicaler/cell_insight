from fastapi import APIRouter, Request
from ..security import error_response
from ..tasks import TaskServiceUnavailable


def router_factory(service):
    router = APIRouter(prefix='/api/v1/resources', tags=['resources'])
    @router.get('')
    def get(request: Request):
        try:
            return service.get()
        except TaskServiceUnavailable:
            return error_response(503, 'RESOURCES_UNAVAILABLE', 'Resource service is not ready.', request.state.request_id)
    return router
