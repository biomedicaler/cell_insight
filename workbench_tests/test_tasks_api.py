"""P1-04 Task API tests via in-process ASGI and a non-executing actor double."""
from __future__ import annotations

from pathlib import Path
import tempfile
import unittest
from uuid import uuid4

from fastapi.testclient import TestClient

from workbench.api.tasks import router_factory
from workbench.app import AppSettings, create_app
from workbench.contracts import ErrorResponse, StopMode, TaskDTO, TaskState
from workbench.db import Database
from workbench.repository import Conflict, Repository, ResourceBusy, VersionConflict
from workbench.tasks import SupervisorUnavailable, TaskService, TaskServiceUnavailable


TOKEN = "task_api_session_" + "a" * 40
ORIGIN = "http://127.0.0.1:8765"


class RecordingActor:
    """Delegation/HTTP oracle only; no scheduler, processes or execution hooks."""
    def __init__(self, repository):
        self.repository = repository
        self.calls = []
        self.failures = {}
        self.responses = {}

    def call(self, action, **kwargs):
        self.calls.append((action, kwargs))
        if action in self.failures:
            raise self.failures[action]
        if action in self.responses:
            return self.responses[action]
        if action == "create_train":
            return self.repository.create_train(**kwargs)
        if action == "get_task":
            return self.repository.get_task(**kwargs)
        if action == "submit":
            raise TaskServiceUnavailable("PREFLIGHT_UNAVAILABLE")
        raise AssertionError("Unconfigured test actor operation: " + action)


class TaskApiTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(prefix="cellinsight task API ")
        self.addCleanup(self.temporary.cleanup)
        self.workspace = Path(self.temporary.name).resolve() / "工作区 with spaces"
        database = Database(self.workspace)
        database.initialize()
        self.repository = Repository(database)
        self.actor = RecordingActor(self.repository)
        self.service = TaskService(self.actor)
        self.app = create_app(AppSettings(self.workspace, session_token=TOKEN))
        self.app.include_router(router_factory(self.service))
        self.client = TestClient(self.app, base_url=ORIGIN, client=("127.0.0.1", 50000),
                                 raise_server_exceptions=False)
        self.client.__enter__()
        self.addCleanup(self.client.__exit__, None, None, None)

    def auth(self, **extra):
        return {"X-Workbench-Session": TOKEN, **extra}

    def body(self):
        return {"model_name": "metadata-only", "pipeline_type": "metadata-only",
                "input_config": {"train": {"epochs": 2}},
                "resolved_config": {"train": {"epochs": 2}}}

    def create(self, *, key=None, body=None):
        response = self.client.post("/api/v1/tasks", json=body or self.body(),
                                    headers=self.auth(**{"Idempotency-Key": key or str(uuid4())}))
        self.assertEqual(response.status_code, 201, response.text)
        return response.json()

    def assert_error(self, response, status, code):
        self.assertEqual(response.status_code, status, response.text)
        payload = ErrorResponse.model_validate(response.json())
        self.assertEqual(payload.code, code)
        self.assertEqual(response.headers["x-request-id"], payload.request_id)
        self.assertEqual(response.headers["cache-control"], "no-store")
        self.assertNotIn(TOKEN, response.text)
        self.assertNotIn("private-exception-sentinel", response.text)

    def test_create_and_idempotent_replay_use_actor_and_preserve_single_run(self):
        first = self.create(key="same-request")
        repeated = self.client.post("/api/v1/tasks", json=self.body(),
                                   headers=self.auth(**{"Idempotency-Key": "same-request"}))
        self.assertEqual(repeated.status_code, 200, repeated.text)
        self.assertTrue(repeated.json()["replayed"])
        self.assertEqual(repeated.json()["task"]["id"], first["task"]["id"])
        self.assertEqual(repeated.json()["run"]["id"], first["run"]["id"])
        self.assertEqual(first["task"]["state"], "CREATED")
        self.assertEqual([action for action, _ in self.actor.calls], ["create_train", "create_train"])
        with self.repository.database.read() as connection:
            self.assertEqual(connection.execute("SELECT count(*) FROM tasks").fetchone()[0], 1)
            self.assertEqual(connection.execute("SELECT count(*) FROM runs").fetchone()[0], 1)
        changed = self.body()
        changed["model_name"] = "other-metadata"
        response = self.client.post("/api/v1/tasks", json=changed,
                                    headers=self.auth(**{"Idempotency-Key": "same-request"}))
        self.assert_error(response, 409, "IDEMPOTENCY_CONFLICT")

    def test_creation_requires_one_bounded_idempotency_header(self):
        invalid_headers = [self.auth(), self.auth(**{"Idempotency-Key": ""}),
                           self.auth(**{"Idempotency-Key": "two words"}),
                           self.auth(**{"Idempotency-Key": "x" * 257}),
                           [("X-Workbench-Session", TOKEN), ("Idempotency-Key", "one"),
                            ("Idempotency-Key", "two")]]
        for headers in invalid_headers:
            with self.subTest(headers=headers):
                self.assert_error(self.client.post("/api/v1/tasks", json=self.body(), headers=headers),
                                  400, "INVALID_IDEMPOTENCY_KEY")
        self.assertEqual(self.actor.calls, [])

    def test_create_rejects_execution_override_and_preflight_claim_fields(self):
        for field in ("executor", "module", "argv", "shell", "executable", "cwd", "env", "fake", "preflight_passed", "state"):
            body = self.body()
            body[field] = "not-allowed"
            with self.subTest(field=field):
                response = self.client.post("/api/v1/tasks", json=body,
                                            headers=self.auth(**{"Idempotency-Key": str(uuid4())}))
                self.assert_error(response, 422, "VALIDATION_ERROR")
        self.assertEqual(self.actor.calls, [])

    def test_list_is_bounded_and_get_returns_only_task_dto(self):
        created = self.create()
        task = TaskDTO.model_validate(created["task"])
        self.actor.responses["list_tasks"] = [task]
        listing = self.client.get("/api/v1/tasks?state=CREATED&state=QUEUED&limit=25&offset=5", headers=self.auth())
        self.assertEqual(listing.status_code, 200, listing.text)
        self.assertEqual(listing.json(), {"items": [task.model_dump(mode="json")], "limit": 25, "offset": 5})
        self.assertEqual(self.actor.calls[-1], ("list_tasks", {"states": [TaskState.CREATED, TaskState.QUEUED], "limit": 25, "offset": 5}))
        response = self.client.get("/api/v1/tasks/" + task.id, headers=self.auth())
        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual(response.json(), task.model_dump(mode="json"))
        self.assertNotIn("payload_json", response.text)
        self.assertNotIn("worker_identity_json", response.text)

    def test_invalid_query_and_task_id_never_enter_actor(self):
        for suffix in ("?limit=0", "?limit=501", "?offset=-1", "?state=PAUSED", "/not-a-uuid"):
            with self.subTest(suffix=suffix):
                self.assert_error(self.client.get("/api/v1/tasks" + suffix, headers=self.auth()),
                                  422, "VALIDATION_ERROR")
        self.assertEqual(self.actor.calls, [])

    def test_default_submit_reports_unavailable_without_queuing_draft(self):
        created = self.create()
        task = created["task"]
        response = self.client.post(f"/api/v1/tasks/{task['id']}/submit", headers=self.auth(),
                                    json={"expected_version": task["version"]})
        self.assert_error(response, 503, "PREFLIGHT_UNAVAILABLE")
        self.assertEqual(self.actor.calls[-1], ("submit", {"task_id": task["id"], "expected_version": task["version"]}))
        persisted = self.repository.get_task(task["id"])
        self.assertEqual(persisted.state, TaskState.CREATED)
        self.assertEqual(persisted.version, task["version"])
        self.assertIsNone(persisted.attempt_nonce)

    def test_cancel_and_stop_forward_version_and_stable_request_identity(self):
        task = TaskDTO.model_validate(self.create()["task"])
        self.actor.responses.update(cancel=task, stop=task)
        cancel_id = str(uuid4())
        response = self.client.post(f"/api/v1/tasks/{task.id}/cancel", headers=self.auth(),
                                    json={"expected_version": task.version, "request_id": cancel_id})
        self.assertEqual(response.status_code, 202, response.text)
        self.assertEqual(self.actor.calls[-1], ("cancel", {"task_id": task.id, "expected_version": task.version,
                                                         "request_id": cancel_id}))
        stop_id = str(uuid4())
        response = self.client.post(f"/api/v1/tasks/{task.id}/stop", headers=self.auth(),
                                    json={"expected_version": task.version, "request_id": stop_id,
                                          "mode": "boundary", "save_checkpoint": False})
        self.assertEqual(response.status_code, 202, response.text)
        self.assertEqual(self.actor.calls[-1], ("stop", {"task_id": task.id, "expected_version": task.version,
                                                       "request_id": stop_id, "mode": StopMode.BOUNDARY,
                                                       "save_checkpoint": False}))
        # A 202 is the actor's observed Task DTO, not a fabricated stop acknowledgement.
        self.assertIsNone(response.json()["stop_ack_at"])

    def test_control_schema_rejects_fake_pause_and_invalid_stop_promises(self):
        task_id = str(uuid4())
        invalid = [({"expected_version": True}, "submit"),
                   ({"expected_version": 1, "preflight_passed": True}, "submit"),
                   ({"expected_version": 1}, "cancel"),
                   ({"expected_version": 1, "request_id": str(uuid4()), "mode": "force", "save_checkpoint": True}, "stop"),
                   ({"expected_version": 1, "request_id": str(uuid4()), "mode": "pause", "save_checkpoint": False}, "stop"),
                   ({"expected_version": 1, "request_id": str(uuid4()), "mode": "boundary", "save_checkpoint": "false"}, "stop")]
        for body, action in invalid:
            with self.subTest(body=body, action=action):
                self.assert_error(self.client.post(f"/api/v1/tasks/{task_id}/{action}", json=body, headers=self.auth()),
                                  422, "VALIDATION_ERROR")
        self.assert_error(self.client.post(f"/api/v1/tasks/{task_id}/pause", json={}, headers=self.auth()),
                          404, "HTTP_404")
        self.assertEqual(self.actor.calls, [])

    def test_actor_conflicts_and_unknown_errors_have_safe_envelopes(self):
        task_id = str(uuid4())
        for error, status, code in ((VersionConflict("private-exception-sentinel"), 409, "TASK_VERSION_CONFLICT"),
                                    (Conflict("private-exception-sentinel"), 409, "TASK_CONFLICT"),
                                    (ResourceBusy("private-exception-sentinel"), 409, "RESOURCE_BUSY"),
                                    (SupervisorUnavailable(), 503, "SUPERVISOR_UNAVAILABLE"),
                                    (TimeoutError("private-exception-sentinel"), 503, "SUPERVISOR_UNAVAILABLE"),
                                    (RuntimeError("private-exception-sentinel"), 500, "INTERNAL_ERROR")):
            self.actor.failures["get_task"] = error
            with self.subTest(code=code):
                self.assert_error(self.client.get(f"/api/v1/tasks/{task_id}", headers=self.auth()), status, code)
        self.actor.failures.clear()
        self.assert_error(self.client.get(f"/api/v1/tasks/{task_id}", headers=self.auth()), 404, "TASK_NOT_FOUND")

    def test_session_host_and_origin_protect_task_operations(self):
        route = "/api/v1/tasks"
        self.assert_error(self.client.post(route, json=self.body()), 401, "SESSION_REQUIRED")
        self.assert_error(self.client.get(route, headers=self.auth(Origin="https://outside.example")), 403, "ORIGIN_REJECTED")
        self.assert_error(self.client.get(route, headers=self.auth(Host="outside.example:8765")), 400, "INVALID_HOST")
        self.assertEqual(self.actor.calls, [])

    def test_preflight_unavailable_does_not_hide_actor_reconciliation_gate(self):
        self.actor.failures["submit"] = SupervisorUnavailable()
        response = self.client.post(f"/api/v1/tasks/{uuid4()}/submit", headers=self.auth(),
                                    json={"expected_version": 1})
        self.assert_error(response, 503, "SUPERVISOR_UNAVAILABLE")


if __name__ == "__main__":
    unittest.main()
