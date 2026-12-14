"""P1-04 app lifecycle integration with an inert Supervisor, never a server."""
from __future__ import annotations

import asyncio
from contextlib import redirect_stdout
import io
import os
from pathlib import Path
import tempfile
import threading
import unittest
from unittest.mock import patch

from fastapi.testclient import TestClient

from workbench.app import AppSettings, Readiness, create_app
from workbench.contracts import ErrorResponse
from workbench.tasks import SupervisorUnavailable, TaskServiceUnavailable


TOKEN = "task_app_session_" + "a" * 40
ORIGIN = "http://127.0.0.1:8765"


class InertSupervisor:
    def __init__(self, workspace):
        self.workspace = workspace
        self.running = False
        self.readiness = "initializing"
        self.error = None
        self.lifecycle = []
        self.calls = []
        self.start_error = None
        self.start_thread_has_loop = None

    def start(self):
        self.lifecycle.append(("start", threading.get_ident()))
        try:
            asyncio.get_running_loop()
        except RuntimeError:
            self.start_thread_has_loop = False
        else:
            self.start_thread_has_loop = True
        if self.start_error:
            raise self.start_error
        self.running, self.readiness = True, "ready"

    def close(self):
        self.lifecycle.append(("close", threading.get_ident()))
        self.running, self.readiness = False, "initializing"

    def call(self, action, **kwargs):
        if not self.running or self.readiness != "ready":
            raise SupervisorUnavailable()
        self.calls.append((action, kwargs, threading.get_ident()))
        if action == "list_tasks":
            return []
        if action == "submit":
            raise TaskServiceUnavailable("PREFLIGHT_UNAVAILABLE")
        raise AssertionError("Unexpected operation in lifecycle test: " + action)


class TaskApplicationTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(prefix="cellinsight task app ")
        self.addCleanup(self.temporary.cleanup)
        self.workspace = Path(self.temporary.name).resolve() / "uncreated 工作区"
        self.instances = []

    def factory(self, workspace):
        actor = InertSupervisor(workspace)
        self.instances.append(actor)
        return actor

    def client(self, app):
        return TestClient(app, base_url=ORIGIN, client=("127.0.0.1", 50100), raise_server_exceptions=False)

    def auth(self, **extra):
        return {"X-Workbench-Session": TOKEN, **extra}

    def enabled_app(self):
        settings = AppSettings(self.workspace, session_token=TOKEN, enable_task_management=True)
        return create_app(settings, supervisor_factory=self.factory)

    def test_default_app_stays_read_only_and_has_no_task_routes_or_actor(self):
        settings = AppSettings(self.workspace, session_token=TOKEN)
        app = create_app(settings, supervisor_factory=self.factory)
        self.assertEqual(self.instances, [])
        self.assertIsNone(app.state.supervisor)
        with self.client(app) as client:
            health = client.get("/api/v1/health")
            self.assertEqual(health.status_code, 200)
            self.assertEqual(health.json()["stage"], "P1-01")
            self.assertFalse(health.json()["capabilities"]["database"])
            self.assertEqual(client.get("/api/v1/tasks", headers=self.auth()).status_code, 404)
            self.assertFalse(self.workspace.exists())
        self.assertFalse(self.workspace.exists())

    def test_enabled_app_constructs_read_only_and_offloads_start_close(self):
        app = self.enabled_app()
        actor = self.instances[0]
        self.assertEqual(actor.lifecycle, [])
        self.assertFalse(self.workspace.exists())
        client = self.client(app)
        before = client.get("/api/v1/health")
        self.assertEqual(before.status_code, 503)
        self.assertEqual(before.json()["status"], "initializing")
        self.assertFalse(before.json()["capabilities"]["database"])
        before_tasks = client.get("/api/v1/tasks", headers=self.auth())
        self.assertEqual(before_tasks.status_code, 503)
        with client:
            self.assertFalse(actor.start_thread_has_loop, "Supervisor.start must not run on the ASGI event loop")
            health = client.get("/api/v1/health")
            self.assertEqual(health.status_code, 200)
            self.assertEqual(health.json()["stage"], "P1-13")
            capabilities = health.json()["capabilities"]
            self.assertTrue(capabilities["task_management"])
            self.assertTrue(capabilities["database"])
            self.assertTrue(capabilities["worker_protocol"])
            self.assertTrue(capabilities["websocket_events"])
            self.assertTrue(capabilities["training_configuration"])
            for capability in ("training_execution", "worker_execution", "training_preflight"):
                self.assertFalse(capabilities[capability])
            response = client.get("/api/v1/tasks", headers=self.auth())
            self.assertEqual(response.status_code, 200)
            self.assertEqual(response.json()["items"], [])
        self.assertEqual([name for name, _ in actor.lifecycle], ["start", "close"])
        self.assertEqual(app.state.readiness, Readiness.INITIALIZING)
        self.assertFalse(actor.running)
        self.assertEqual([action for action, _, _ in actor.calls], ["list_tasks"])
        self.assertFalse(self.workspace.exists(), "The inert test actor performs no initialization")

    def test_actor_crash_or_reconciliation_is_not_reported_ready(self):
        app = self.enabled_app()
        actor = self.instances[0]
        with self.client(app) as client:
            for running, readiness in ((True, "reconciling"), (False, "ready"), (True, "unexpected")):
                actor.running, actor.readiness = running, readiness
                with self.subTest(running=running, readiness=readiness):
                    response = client.get("/api/v1/health")
                    self.assertEqual(response.status_code, 503, response.text)
                    self.assertEqual(response.json()["status"], "reconciling")
                    self.assertFalse(response.json()["capabilities"]["task_management"])
                    self.assertFalse(response.json()["capabilities"]["database"])
                    self.assertNotIn("error", response.json())

    def test_start_failure_closes_supervisor_and_does_not_enter_ready(self):
        app = self.enabled_app()
        actor = self.instances[0]
        actor.start_error = RuntimeError("test startup failure")
        with self.assertRaisesRegex(RuntimeError, "test startup failure"):
            with self.client(app):
                self.fail("Lifespan must not enter a successful startup")
        self.assertEqual([name for name, _ in actor.lifecycle], ["start", "close"])
        self.assertEqual(app.state.readiness, Readiness.INITIALIZING)
        self.assertFalse(actor.running)

    def test_enabled_routes_keep_session_host_and_origin_boundary(self):
        app = self.enabled_app()
        with self.client(app) as client:
            rejected = [({}, 401, "SESSION_REQUIRED"),
                        (self.auth(Host="wrong.example:8765"), 400, "INVALID_HOST"),
                        (self.auth(Origin="https://wrong.example"), 403, "ORIGIN_REJECTED")]
            for headers, status, code in rejected:
                response = client.get("/api/v1/tasks", headers=headers)
                self.assertEqual(response.status_code, status)
                self.assertEqual(ErrorResponse.model_validate(response.json()).code, code)
            self.assertEqual(self.instances[0].calls, [])
            self.assertEqual(client.get("/api/v1/tasks", headers=self.auth()).status_code, 200)

    def test_task_management_setting_rejects_non_boolean_values(self):
        for value in (0, 1, "true", "false", None):
            with self.subTest(value=value), self.assertRaises(ValueError):
                AppSettings(self.workspace, enable_task_management=value)

    def test_cli_requires_explicit_enable_flag_and_keeps_fixed_server_options(self):
        from workbench.__main__ import main
        for enabled in (False, True):
            with self.subTest(enabled=enabled), patch("uvicorn.run") as serve, \
                    patch("workbench.app.create_app", return_value=object()) as factory, \
                    patch.dict(os.environ, {"CELL_INSIGHT_WORKBENCH_SESSION": TOKEN}), \
                    redirect_stdout(io.StringIO()) as output:
                arguments = ["--workspace", str(self.workspace)]
                if enabled:
                    arguments.append("--enable-task-management")
                self.assertEqual(main(arguments), 0)
                settings = factory.call_args.args[0]
                self.assertIs(settings.enable_task_management, enabled)
                self.assertEqual(serve.call_args.kwargs["host"], "127.0.0.1")
                self.assertEqual(serve.call_args.kwargs["workers"], 1)
                self.assertFalse(serve.call_args.kwargs["reload"])
                self.assertEqual(serve.call_args.kwargs["ws"], "websockets-sansio" if enabled else "none")
                self.assertNotIn(TOKEN, output.getvalue())
                self.assertFalse(self.workspace.exists())

    def test_enabled_websocket_engine_loads_without_binding_a_socket(self):
        from uvicorn import Config
        from uvicorn.protocols.websockets.websockets_sansio_impl import WebSocketsSansIOProtocol
        config = Config(self.enabled_app(), ws="websockets-sansio", ws_max_size=16384,
                        host="127.0.0.1", workers=1, reload=False, proxy_headers=False)
        config.load()  # Import/ASGI configuration only; no Server.run/socket.
        self.assertIs(config.ws_protocol_class, WebSocketsSansIOProtocol)
        self.assertEqual(config.ws_max_size, 16384)
        self.assertFalse(self.workspace.exists())


if __name__ == "__main__":
    unittest.main()
