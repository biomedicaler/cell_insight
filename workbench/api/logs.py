"""Read fixed Task stdout/stderr streams through explicit byte cursors."""
from typing import Annotated, Literal

from fastapi import APIRouter, Query, Request

from ..contracts import UUIDString
from ..paths import PathPolicyError
from ..repository import NotFound
from ..security import error_response
from ..tasks import TaskServiceUnavailable


def router_factory(service):
    router = APIRouter(prefix="/api/v1/tasks", tags=["logs"])

    @router.get("/{task_id}/logs")
    def logs(task_id: UUIDString, request: Request, stream: Literal["stdout", "stderr"] = "stdout",
             generation: Annotated[str | None, Query(pattern=r"^[0-9a-f]{64}$")] = None,
             offset: Annotated[int, Query(ge=0, le=2**63 - 1)] = 0,
             max_bytes: Annotated[int, Query(ge=4, le=262144)] = 65536):
        try:
            return service.read(task_id, stream=stream, generation=generation, offset=offset, max_bytes=max_bytes)
        except NotFound:
            return error_response(404, "TASK_NOT_FOUND", "Task was not found.", request.state.request_id)
        except TaskServiceUnavailable:
            return error_response(503, "SUPERVISOR_UNAVAILABLE", "Task management is not ready.", request.state.request_id)
        except PathPolicyError:
            return error_response(409, "LOG_PATH_UNAVAILABLE", "Log stream cannot be safely read.", request.state.request_id)
        except OSError:
            return error_response(503, "LOG_READ_UNAVAILABLE", "Log stream is temporarily unavailable.", request.state.request_id)
        except ValueError:
            return error_response(400, "INVALID_LOG_QUERY", "Log cursor is invalid.", request.state.request_id)

    return router
