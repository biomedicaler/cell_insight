from fastapi import APIRouter, Request
from ..settings import SettingsUpdate
from ..repository import VersionConflict
from ..security import error_response
from ..tasks import TaskServiceUnavailable
import subprocess


def router_factory(service):
    router = APIRouter(prefix='/api/v1/settings', tags=['settings'])
    @router.get('')
    def get(request: Request):
        try:
            return service.get()
        except TaskServiceUnavailable:
            return error_response(503, 'SETTINGS_UNAVAILABLE', 'Settings service is not ready.', request.state.request_id)

    @router.patch('')
    def update(request: Request, body: SettingsUpdate):
        try:
            return service.update(body)
        except VersionConflict:
            return error_response(409, 'SETTINGS_VERSION_CONFLICT', 'Reload settings before saving.', request.state.request_id)
        except (ValueError, OSError, subprocess.SubprocessError):
            return error_response(422, 'SETTINGS_INVALID', 'Select a valid local Python and existing input directories.', request.state.request_id)
        except TaskServiceUnavailable:
            return error_response(503, 'SETTINGS_UNAVAILABLE', 'Settings service is not ready.', request.state.request_id)
    return router
