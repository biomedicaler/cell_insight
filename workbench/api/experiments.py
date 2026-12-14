from typing import Annotated

from fastapi import APIRouter, Query, Request

from .runs import invoke
from ..contracts import UUIDString
from ..runs import ExperimentInput, ExperimentUpdate


def router_factory(service):
    router = APIRouter(prefix="/api/v1/experiments", tags=["experiments"])

    @router.get("")
    def list_experiments(request: Request, archived: bool = False,
                         limit: Annotated[int, Query(ge=1, le=500)] = 100,
                         offset: Annotated[int, Query(ge=0)] = 0):
        return invoke(request, lambda: service.list_experiments(archived=archived, limit=limit, offset=offset))

    @router.post("", status_code=201)
    def create(request: Request, body: ExperimentInput):
        return invoke(request, lambda: service.create_experiment(body))

    @router.get("/{experiment_id}")
    def get(experiment_id: UUIDString, request: Request):
        return invoke(request, lambda: service.get_experiment(experiment_id))

    @router.patch("/{experiment_id}")
    def update(experiment_id: UUIDString, body: ExperimentUpdate, request: Request):
        return invoke(request, lambda: service.update_experiment(experiment_id, body))

    return router
