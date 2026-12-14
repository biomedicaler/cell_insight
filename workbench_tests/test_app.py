"""P1-01 ASGI/CLI behavior; no listening socket, training or G0 process suite."""
from __future__ import annotations

import asyncio
from contextlib import redirect_stdout, redirect_stderr
import importlib.abc
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch
from uuid import UUID

from fastapi.testclient import TestClient
from pydantic import BaseModel, StrictInt

from workbench.app import AppSettings, Readiness, create_app
from workbench.contracts import ErrorResponse
from workbench.security import normalize_origin

TOKEN = "test_session_" + "a" * 40
PORT = 8765
ORIGIN = f"http://127.0.0.1:{PORT}"
ROOT = Path(__file__).resolve().parents[1]


class ValueBody(BaseModel):
    value: StrictInt


class AppTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="workbench app 中文 ")
        self.workspace = Path(self.temp.name).resolve() / "uncreated workspace"
        self.settings = AppSettings(self.workspace, session_token=TOKEN,
                                    development_origins=("http://localhost:5173",))
        self.app = create_app(self.settings)
        # Test-only routes exercise the generic boundary, not product task APIs.
        @self.app.post("/_probe")
        async def probe(body: ValueBody):
            return {"value": body.value}
        @self.app.get("/_error")
        async def error():
            raise RuntimeError("private-exception-sentinel " + TOKEN)

    def tearDown(self):
        self.assertFalse(self.workspace.exists(), "P1-01 must not create runtime storage implicitly")
        self.temp.cleanup()

    def client(self, *, peer="127.0.0.1"):
        return TestClient(self.app, base_url=ORIGIN, client=(peer, 50123), raise_server_exceptions=False)

    def auth(self, **extra):
        return {"X-Workbench-Session": TOKEN, **extra}

    def assert_error(self, response, status, code):
        self.assertEqual(response.status_code, status, response.text)
        body = response.json()
        ErrorResponse.model_validate(body)
        self.assertEqual(body["code"], code)
        self.assertEqual(response.headers["x-request-id"], body["request_id"])
        UUID(body["request_id"])
        self.assertNotIn(TOKEN, response.text)
        self.assertNotIn("traceback", response.text.lower())
        return body

    def test_health_initializing_ready_reconciling_and_shutdown(self):
        client = self.client()
        before = client.get("/api/v1/health")
        self.assertEqual(before.status_code, 503)
        self.assertEqual(before.json()["status"], "initializing")
        with client:
            ready = client.get("/api/v1/health")
            self.assertEqual(ready.status_code, 200)
            self.assertEqual(ready.json()["status"], "ready")
            self.assertEqual(ready.json()["stage"], "P1-01")
            self.assertFalse(ready.json()["capabilities"]["worker_execution"])
            self.assertFalse(ready.json()["capabilities"]["database"])
            head = client.head("/api/v1/health")
            self.assertEqual(head.status_code, 200)
            self.assertEqual(head.content, b"")
            self.app.state.readiness = Readiness.RECONCILING
            response = client.get("/api/v1/health")
            self.assertEqual(response.status_code, 503)
            self.assertEqual(response.json()["status"], "reconciling")
        self.assertEqual(self.app.state.readiness, Readiness.INITIALIZING)

    def test_protocol_catalog_requires_session_and_is_not_training_schema(self):
        with self.client() as client:
            self.assert_error(client.get("/api/v1/protocols/schema"), 401, "SESSION_REQUIRED")
            response = client.get("/api/v1/protocols/schema", headers=self.auth())
            self.assertEqual(response.status_code, 200)
            body = response.json()
            self.assertEqual(body["schema_version"], 1)
            self.assertEqual(set(body["schemas"]), {"task", "run", "event", "worker_event", "launch",
                             "identity", "heartbeat", "control", "control_ack", "result", "error"})
            self.assertEqual(body["schemas"]["task"]["$defs"]["TaskState"]["enum"][0], "CREATED")
            self.assertNotIn(str(self.workspace), response.text)
            self.assertNotIn(TOKEN, response.text)
            self.assert_error(client.get("/api/v1/configurations/schema", headers=self.auth()), 404, "HTTP_404")
            self.assert_error(client.get("/openapi.json", headers=self.auth()), 404, "HTTP_404")

    def test_host_exact_authority_and_duplicate_rejection(self):
        bad = ("evil.example:8765", "127.0.0.1:8766", "localhost.evil:8765", "localhost.:8765",
               "localhost", "user@localhost:8765", "localhost:8765/", "localhost:8765,evil")
        with self.client() as client:
            for host in bad:
                with self.subTest(host=host):
                    self.assert_error(client.get("/api/v1/health", headers={"Host": host}), 400, "INVALID_HOST")
            for values in ([('Host', 'localhost:8765'), ('Host', 'evil')], [('Host', 'localhost:8765')]*2):
                self.assert_error(client.get("/api/v1/health", headers=values), 400, "INVALID_HOST")
            self.assertEqual(client.get("/api/v1/health", headers={"Host": "LOCALHOST:8765"}).status_code, 200)

    def test_remote_peer_cannot_spoof_loopback_with_forwarded_headers(self):
        with self.client(peer="192.0.2.4") as client:
            response = client.get("/api/v1/health", headers={"X-Forwarded-For": "127.0.0.1", "Forwarded": "for=127.0.0.1"})
            self.assert_error(response, 403, "LOOPBACK_REQUIRED")

    def test_origin_is_enforced_even_with_valid_token(self):
        with self.client() as client:
            for origin in ("https://evil.example", "null", "http://localhost:5174", "http://localhost:5173/", "http://localhost:0", "http://localhost:5173#",
                           "\x00http://localhost:5173", "\x01http://localhost:5173", "http://localhost:5173\x7f"):
                with self.subTest(origin=origin):
                    response = client.post("/_probe", json={"value": 3}, headers=self.auth(Origin=origin))
                    self.assert_error(response, 403, "ORIGIN_REJECTED")
                    self.assertNotIn("access-control-allow-origin", response.headers)
            duplicate = [("X-Workbench-Session", TOKEN), ("Origin", ORIGIN), ("Origin", ORIGIN)]
            self.assert_error(client.post("/_probe", json={"value": 3}, headers=duplicate), 403, "ORIGIN_REJECTED")

    def test_session_missing_wrong_duplicate_and_non_ascii_fail(self):
        with self.client() as client:
            for headers in ({}, {"X-Workbench-Session": "wrong"},
                            [(b"X-Workbench-Session", b"\xff")], [("X-Workbench-Session", TOKEN)]*2):
                with self.subTest(headers_type=type(headers).__name__):
                    self.assert_error(client.post("/_probe", json={"value": 2}, headers=headers), 401, "SESSION_REQUIRED")
            # CLI calls may omit Origin; they still need the local token.
            self.assertEqual(client.post("/_probe", json={"value": 2}, headers=self.auth()).json(), {"value": 2})
            response = client.post("/_probe", json={"value": 2}, headers=self.auth(Origin="http://localhost:5173"))
            self.assertEqual(response.status_code, 200)
            self.assertEqual(response.headers["access-control-allow-origin"], "http://localhost:5173")
            self.assertNotIn("access-control-allow-credentials", response.headers)

    def test_preflight_is_narrow_and_does_not_authorize_the_actual_request(self):
        headers = {"Origin": "http://localhost:5173", "Access-Control-Request-Method": "POST",
                   "Access-Control-Request-Headers": "content-type,x-workbench-session"}
        with self.client() as client:
            response = client.options("/_probe", headers=headers)
            self.assertEqual(response.status_code, 204)
            self.assertNotIn("*", response.headers["access-control-allow-origin"])
            self.assert_error(client.post("/_probe", json={"value": 1}, headers={"Origin": headers["Origin"]}), 401, "SESSION_REQUIRED")
            for change in ({"Access-Control-Request-Method": "CONNECT"}, {"Access-Control-Request-Headers": "x-arbitrary"}, {"Origin": "null"}):
                response = client.options("/_probe", headers={**headers, **change})
                self.assertEqual(response.status_code, 403)

    def test_all_error_paths_have_safe_consistent_envelopes(self):
        with self.client() as client:
            self.assert_error(client.get("/missing", headers=self.auth()), 404, "HTTP_404")
            response = client.post("/api/v1/health", headers=self.auth())
            self.assert_error(response, 405, "HTTP_405")
            self.assertIn("GET", response.headers["allow"])
            response = client.post("/_probe", json={"value": "private-input-sentinel"}, headers=self.auth())
            body = self.assert_error(response, 422, "VALIDATION_ERROR")
            self.assertEqual(body["details"][0]["path"], "/body/value")
            self.assertNotIn("private-input-sentinel", response.text)
            self.assertNotIn("input", body["details"][0])
            response = client.get("/_error", headers=self.auth(Origin="http://localhost:5173", **{"X-Request-ID": "client-controlled"}))
            self.assert_error(response, 500, "INTERNAL_ERROR")
            self.assertNotIn("private-exception-sentinel", response.text)
            self.assertNotEqual(response.headers["x-request-id"], "client-controlled")
            self.assertEqual(response.headers["access-control-allow-origin"], "http://localhost:5173")

    def test_raw_missing_host_and_websocket_handshakes_fail_closed(self):
        async def call(scope):
            messages = []
            async def receive():
                return {"type": "websocket.connect"} if scope["type"] == "websocket" else {"type": "http.request", "body": b""}
            async def send(message):
                messages.append(message)
            await self.app(scope, receive, send)
            return messages
        http_scope = {"type": "http", "asgi": {"version": "3.0"}, "method": "GET", "path": "/api/v1/health",
                      "raw_path": b"/api/v1/health", "query_string": b"", "headers": [],
                      "client": ("127.0.0.1", 50000), "server": ("127.0.0.1", PORT), "scheme": "http", "http_version": "1.1"}
        messages = asyncio.run(call(http_scope))
        self.assertEqual(messages[0]["status"], 400)
        for origin in (ORIGIN, "https://evil.example"):
            scope = {**http_scope, "type": "websocket", "scheme": "ws", "path": "/api/v1/ws/events",
                     "headers": [(b"host", b"127.0.0.1:8765"), (b"origin", origin.encode())], "subprotocols": []}
            messages = asyncio.run(call(scope))
            self.assertEqual(messages[0]["type"], "websocket.close")
            self.assertEqual(messages[0]["code"], 1008)

    def test_settings_reject_unsafe_origins_ports_and_hide_token_repr(self):
        for port in (True, 0, 65536):
            with self.assertRaises(ValueError):
                AppSettings(self.workspace, port=port)
        for origin in ("*", "http://evil.example", "http://localhost:5173/", "http://user@localhost", "http://localhost:0"):
            with self.assertRaises(ValueError):
                normalize_origin(origin)
        self.assertNotIn(TOKEN, repr(self.settings))
        other = AppSettings(self.workspace)
        self.assertGreaterEqual(len(other.session_token), 32)
        self.assertNotEqual(other.session_token, AppSettings(self.workspace).session_token)


class EntryAndIsolationTests(unittest.TestCase):
    def test_cli_locks_single_loopback_process_without_launching_a_server(self):
        from workbench.__main__ import main
        with tempfile.TemporaryDirectory() as directory, patch("uvicorn.run") as serve, \
                patch.dict(os.environ, {"CELL_INSIGHT_WORKBENCH_SESSION": TOKEN, "WEB_CONCURRENCY": "8"}), \
                redirect_stdout(io.StringIO()) as output:
            result = main(["--workspace", str(Path(directory).resolve()), "--port", "8877"])
            self.assertEqual(result, 0)
            options = serve.call_args.kwargs
            self.assertEqual(options["host"], "127.0.0.1")
            self.assertEqual(options["workers"], 1)
            self.assertFalse(options["reload"])
            self.assertFalse(options["proxy_headers"])
            self.assertEqual(options["ws"], "none")
            self.assertNotIn(TOKEN, output.getvalue())

    def test_cli_rejects_remote_reload_and_multiworker_flags(self):
        from workbench.__main__ import main
        with patch("uvicorn.run") as serve, redirect_stderr(io.StringIO()):
            for options in (("--reload",), ("--workers", "2"), ("--host", "0.0.0.0")):
                with self.subTest(options=options), self.assertRaises(SystemExit) as exited:
                    main(["--workspace", str(ROOT), *options])
                self.assertEqual(exited.exception.code, 2)
            serve.assert_not_called()

    def test_package_and_help_work_without_web_or_model_dependencies(self):
        code = """
import importlib.abc,sys
class Block(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split('.')[0] in {'torch','src','numpy','fastapi','uvicorn','pydantic'}:
            raise ImportError('blocked dependency: '+fullname)
sys.meta_path.insert(0, Block())
import workbench
from workbench.__main__ import main
try: main(['--help'])
except SystemExit as exc: assert exc.code == 0
assert not any(k in sys.modules for k in ('torch','src','fastapi','uvicorn','pydantic'))
"""
        result = subprocess.run([sys.executable, "-B", "-c", code], cwd=ROOT, capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("--workspace", result.stdout)

    def test_app_health_and_schema_work_with_all_pipeline_imports_blocked(self):
        code = """
import importlib.abc,sys,tempfile
from pathlib import Path
blocked={'torch','src','numpy','pandas','cv2','wandb','matplotlib','scipy','timm','transformers'}
class Block(importlib.abc.MetaPathFinder):
    def find_spec(self,fullname,path=None,target=None):
        if fullname.split('.')[0] in blocked: raise ImportError('blocked model dependency: '+fullname)
sys.meta_path.insert(0,Block())
from fastapi.testclient import TestClient
from workbench.app import AppSettings,create_app
with tempfile.TemporaryDirectory() as directory:
    settings=AppSettings(Path(directory).resolve()/'absent workspace')
    with TestClient(create_app(settings),base_url='http://127.0.0.1:8765',client=('127.0.0.1',50000)) as client:
        assert client.get('/api/v1/health').status_code==200
        assert client.get('/api/v1/protocols/schema',headers={'X-Workbench-Session':settings.session_token}).status_code==200
    assert not settings.workspace.exists()
    from workbench.db import Database
    from workbench.repository import Repository, TrainSubmission
    database = Database(settings.workspace)
    database.initialize()
    created = Repository(database).create_train(
        TrainSubmission(model_name='metadata-only', pipeline_type='metadata-only'),
        idempotency_key='dependency-isolation')
    assert created.task.state.value == 'CREATED'
assert not blocked.intersection(sys.modules)
print('ISOLATED_IMPORT_OK')
"""
        result = subprocess.run([sys.executable, "-B", "-c", code], cwd=ROOT, capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("ISOLATED_IMPORT_OK", result.stdout)

    def test_packaging_only_adds_optional_extras_and_keeps_legacy_test_boundary(self):
        import runpy
        with patch("setuptools.setup") as setup:
            runpy.run_path(str(ROOT / "setup.py"), run_name="__packaging_test__")
        metadata = setup.call_args.kwargs
        self.assertIn("workbench", metadata["extras_require"])
        self.assertFalse(any("fastapi" in item or "uvicorn" in item for item in metadata["install_requires"]))
        self.assertIn("workbench", metadata["packages"])
        self.assertIn("migrations/*.sql", metadata["package_data"]["workbench"])
        legacy = (ROOT / "tests/run_tests.py").read_text(encoding="utf-8")
        self.assertNotIn("workbench_tests", legacy)
        self.assertTrue((ROOT / "train_models.py").exists())


if __name__ == "__main__":
    unittest.main()
