"""Bounded raw Metrics REST query; existing session boundary applies."""
from typing import Annotated, Literal

from fastapi import APIRouter, Query, Request

from ..contracts import UUIDString
from ..repository import NotFound
from ..security import error_response
from ..tasks import TaskServiceUnavailable


def router_factory(service):
    router = APIRouter(prefix="/api/v1/runs", tags=["metrics"])

    @router.get("/{run_id}/metrics")
    def metrics(run_id: UUIDString, request: Request,
                series_key: Annotated[str | None, Query(min_length=1, max_length=512)] = None,
                axis: Literal["optimizer_step", "epoch", "summary"] | None = None,
                from_value: Annotated[int | None, Query(alias="from", ge=0, le=2**63 - 1)] = None,
                to_value: Annotated[int | None, Query(alias="to", ge=0, le=2**63 - 1)] = None,
                after_id: Annotated[int, Query(ge=0, le=2**63 - 1)] = 0,
                max_points: Annotated[int, Query(ge=1, le=2000)] = 1000):
        try:
            return service.query(run_id, series_key=series_key, axis=axis, from_value=from_value,
                                 to_value=to_value, after_id=after_id, max_points=max_points)
        except NotFound:
            return error_response(404, "RUN_NOT_FOUND", "Run was not found.", request.state.request_id)
        except TaskServiceUnavailable:
            return error_response(503, "SUPERVISOR_UNAVAILABLE", "Task management is not ready.", request.state.request_id)
        except ValueError:
            return error_response(400, "INVALID_METRIC_QUERY", "Metric query is invalid.", request.state.request_id)

    return router
