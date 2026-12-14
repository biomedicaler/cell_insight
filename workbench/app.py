"""Local Workbench app; tasks and monitoring remain an explicit opt-in."""
from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from enum import Enum
from http import HTTPStatus
from pathlib import Path
import re
import secrets

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from starlette.exceptions import HTTPException
from starlette.responses import JSONResponse

from . import __version__
from . import contracts
from .paths import WorkspacePaths
from .security import LocalBoundary, error_response, normalize_origin


class Readiness(str, Enum):
    INITIALIZING = "initializing"
    RECONCILING = "reconciling"
    READY = "ready"


@dataclass(frozen=True)
class AppSettings:
    workspace: Path
    port: int = 8765
    session_token: str = field(default_factory=lambda: secrets.token_urlsafe(32), repr=False)
    development_origins: tuple[str, ...] = ()
    enable_task_management: bool = False
    frontend_dir: Path | None = None

    def __post_init__(self):
        if type(self.port) is not int or not 1 <= self.port <= 65535:
            raise ValueError("Port must be between 1 and 65535")
        if type(self.enable_task_management) is not bool:
            raise ValueError("enable_task_management must be a boolean")
        if not isinstance(self.session_token, str) or not re.fullmatch(r"[A-Za-z0-9_-]{32,128}", self.session_token):
            raise ValueError("Local session must be a 32-128 character URL-safe token")
        object.__setattr__(self, "workspace", WorkspacePaths(self.workspace).root)
        if self.frontend_dir is not None:
            object.__setattr__(self, "frontend_dir", WorkspacePaths(self.frontend_dir).root)
        object.__setattr__(self, "development_origins", tuple(normalize_origin(v) for v in self.development_origins))

    @property
    def allowed_origins(self):
        return tuple(sorted({normalize_origin(f"http://127.0.0.1:{self.port}"),
                             normalize_origin(f"http://localhost:{self.port}"), *self.development_origins}))


def create_app(settings: AppSettings, *, supervisor_factory=None) -> FastAPI:
    """Construct without writes/network; optional lifespan owns the Supervisor.

    supervisor_factory is trusted dependency injection for integration tests,
    never a settings/CLI/HTTP field. Production selects the fixed Supervisor.
    The default foundation still performs only read-only workspace validation.
    """
    supervisor = None
    preflight_service = None
    resource_service = None
    if settings.enable_task_management:
        if supervisor_factory is None:
            from .supervisor import Supervisor
            from .preflight import BackgroundPreflight, PreflightService
            preflight_service = PreflightService(WorkspacePaths(settings.workspace))
            supervisor = Supervisor(WorkspacePaths(settings.workspace), preflight=BackgroundPreflight(preflight_service))
        else:
            supervisor = supervisor_factory(WorkspacePaths(settings.workspace))

    @asynccontextmanager
    async def lifespan(app):
        app.state.readiness = Readiness.INITIALIZING
        app.state.workspace = WorkspacePaths(settings.workspace)
        try:
            if supervisor is not None:
                app.state.readiness = Readiness.RECONCILING
                # Native waits, SQLite setup and actor-thread coordination must
                # not block the ASGI event loop. start reconciles before dispatch.
                await asyncio.to_thread(supervisor.start)
            app.state.readiness = Readiness.READY
            yield
        finally:
            app.state.readiness = Readiness.INITIALIZING
            if resource_service is not None:
                resource_service.close()
            if supervisor is not None:
                # Stops dispatch only. A web shutdown must not cancel Workers.
                await asyncio.to_thread(supervisor.close)

    app = FastAPI(title="Cell Insight Workbench", version=__version__, lifespan=lifespan,
                  docs_url=None, redoc_url=None, openapi_url=None, redirect_slashes=False)
    app.state.readiness = Readiness.INITIALIZING
    app.state.workspace = WorkspacePaths(settings.workspace)
    app.state.supervisor = supervisor
    if supervisor is not None:
        from .api.tasks import router_factory
        from .api.metrics import router_factory as metrics_router
        from .api.logs import router_factory as logs_router
        from .api.events import create_events_router
        from .api.configurations import router_factory as configuration_router
        from .configuration.service import ConfigurationService
        from .db import Database
        from .metrics import MetricsService
        from .logs import LogsService
        from .streams import EventReader, TicketStore
        from .tasks import TaskService, SupervisorUnavailable
        database = getattr(supervisor, "database", None) or Database(app.state.workspace)

        def monitoring_ready():
            if not supervisor.running or supervisor.readiness != "ready":
                raise SupervisorUnavailable()

        app.state.task_service = TaskService(supervisor)
        app.include_router(router_factory(app.state.task_service))
        app.include_router(metrics_router(MetricsService(database, gate=monitoring_ready)))
        app.include_router(logs_router(LogsService(database, gate=monitoring_ready)))
        app.state.event_reader = EventReader(database)
        app.state.ws_tickets = TicketStore()
        app.include_router(create_events_router(app.state.event_reader, app.state.ws_tickets, gate=monitoring_ready))
        app.state.configuration_service = ConfigurationService(app.state.workspace, gate=monitoring_ready)
        app.include_router(configuration_router(app.state.configuration_service))
        from .preflight import PreflightService
        from .api.selections import router_factory as selections_router
        preflight_service = preflight_service or PreflightService(app.state.workspace, configuration=app.state.configuration_service)
        preflight_service.gate = monitoring_ready
        from .settings import SettingsService
        from .resources import ResourceService
        from .retry import RetryService
        from .api.settings import router_factory as settings_router
        from .api.resources import router_factory as resources_router
        from .api.retries import router_factory as retries_router
        app.state.settings_service = SettingsService(database, supervisor, gate=monitoring_ready)
        preflight_service.settings = app.state.settings_service
        resource_service = ResourceService(database, gate=monitoring_ready)
        app.state.resource_service = resource_service
        app.include_router(settings_router(app.state.settings_service))
        app.include_router(resources_router(resource_service))
        app.include_router(retries_router(RetryService(database, supervisor, preflight_service, gate=monitoring_ready)))
        app.state.preflight_service = preflight_service
        app.include_router(selections_router(preflight_service, app.state.task_service))
        from .artifacts import ArtifactService
        from .api.artifacts import router_factory as artifacts_router
        app.state.artifact_service = ArtifactService(database, supervisor, gate=monitoring_ready)
        app.include_router(artifacts_router(app.state.artifact_service))
        from .runs import RunService
        from .resume import ResumeService
        from .api.runs import router_factory as runs_router
        from .api.experiments import router_factory as experiments_router
        app.state.run_service = RunService(database, supervisor, app.state.artifact_service, gate=monitoring_ready)
        app.state.resume_service = ResumeService(database, supervisor, preflight_service, gate=monitoring_ready)
        app.include_router(runs_router(app.state.run_service, app.state.resume_service))
        app.include_router(experiments_router(app.state.run_service))
    app.add_middleware(LocalBoundary, port=settings.port, session_token=settings.session_token,
                       origins=settings.allowed_origins, enable_websocket_events=supervisor is not None,
                       enable_frontend=settings.frontend_dir is not None)

    @app.exception_handler(HTTPException)
    async def http_error(request: Request, exc: HTTPException):
        try:
            message = HTTPStatus(exc.status_code).phrase
        except ValueError:
            message = "Request rejected"
        response = error_response(exc.status_code, f"HTTP_{exc.status_code}", message, request.state.request_id)
        if exc.status_code == 405 and exc.headers and "Allow" in exc.headers:
            response.headers["Allow"] = exc.headers["Allow"]
        return response

    @app.exception_handler(RequestValidationError)
    async def validation_error(request: Request, exc: RequestValidationError):
        details = [{"path": "/" + "/".join(map(str, error["loc"])), "code": error["type"],
                    "message": "Invalid value.", "related_paths": []} for error in exc.errors()]
        return error_response(422, "VALIDATION_ERROR", "Request validation failed.", request.state.request_id, details)

    @app.api_route("/api/v1/health", methods=["GET", "HEAD"])
    async def health():
        state = app.state.readiness
        if supervisor is not None and state is not Readiness.INITIALIZING:
            # A crashed actor cannot leave the web service reporting ready.
            if not supervisor.running:
                state = Readiness.RECONCILING
            else:
                try:
                    state = Readiness(supervisor.readiness)
                except ValueError:
                    state = Readiness.RECONCILING
        task_ready = supervisor is not None and state is Readiness.READY
        capabilities = {"protocol_schemas": True, "training_configuration": task_ready,
                        "task_management": task_ready, "worker_execution": False,
                        "database": task_ready, "websocket_events": task_ready}
        if supervisor is not None:
            capabilities.update(worker_protocol=task_ready,
                                training_execution=task_ready and bool(getattr(getattr(supervisor, "preflight", None), "execution_enabled", False)),
                                asset_preparation=task_ready, run_results=task_ready,
                                resume_runs=task_ready and bool(getattr(getattr(supervisor, "preflight", None), "execution_enabled", False)),
                                training_preflight=task_ready and getattr(supervisor, "preflight", None) is not None)
        return JSONResponse({"status": state.value, "stage": "P1-13" if supervisor is not None else "P1-01", "api_version": "v1",
                             "protocol_version": contracts.PROTOCOL_VERSION,
                             "capabilities": capabilities},
                            status_code=200 if state is Readiness.READY else 503)

    @app.get("/api/v1/protocols/schema")
    async def protocol_schema():
        # This describes management/file protocols, NOT training parameter rules.
        return {"schema_version": contracts.PROTOCOL_VERSION,
                "schemas": {**contracts.protocol_schemas(), "error": contracts.ErrorResponse.model_json_schema()}}

    if settings.frontend_dir is not None:
        from .frontend import install_frontend
        install_frontend(app, settings.frontend_dir)
    return app
