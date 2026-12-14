"""HTTP Run/Experiment contracts; bounded JSON evidence, no training."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from uuid import uuid4

from fastapi.testclient import TestClient
from workbench.app import AppSettings, create_app
from workbench.db import Database, DEFAULT_EXPERIMENT_ID
from workbench.repository import Repository, TrainSubmission
from workbench.tasks import SupervisorUnavailable


class Actor:
    def __init__(self, paths):
        self.database = Database(paths)
        self.repository = Repository(self.database)
        self.running, self.readiness = False, "initializing"
    def start(self):
        self.database.initialize()
        self.running, self.readiness = True, "ready"
    def close(self):
        self.running = False
    def call(self, action, **values):
        if not self.running:
            raise SupervisorUnavailable()
        return getattr(self.repository, action)(**values)


class RunResultsTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="ci run results ")
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.token = "run_results_" + "a" * 40
        self.app = create_app(AppSettings(self.root, session_token=self.token, enable_task_management=True), supervisor_factory=Actor)
        self.client = self.enterContext(TestClient(self.app, base_url="http://127.0.0.1:8765", client=("127.0.0.1", 51000)))
        self.headers = {"X-Workbench-Session": self.token}
        self.actor = self.app.state.supervisor
        self.created = self.actor.repository.create_train(TrainSubmission(model_name="unet", pipeline_type="unet",
            input_config={"example": 1}, input_snapshot={"environment": {"python": {"version": "test"}}}), idempotency_key="draft")
        self.prefix = "/api/v1/runs/" + self.created.run.id

    def bind(self, *, local_status="completed", management_status="FAILED"):
        nonce = str(uuid4())
        pipeline = "test_pipeline"
        directory = self.root / "tasks" / self.created.task.id / "attempts" / nonce / "pipeline_runs" / pipeline
        directory.mkdir(parents=True)
        (directory / "run.json").write_text(json.dumps({"run_id": pipeline, "status": local_status, "error": "fixture"}), encoding="utf-8")
        with self.actor.database.write() as connection:
            connection.execute("UPDATE runs SET run_dir=?,pipeline_run_id=?,status=? WHERE id=?",
                (str(directory), pipeline, management_status, self.created.run.id))
            connection.execute("UPDATE tasks SET attempt_nonce=?,state=?,error_json=? WHERE id=?",
                (nonce, management_status, '{"code":"FINAL_FLUSH_FAILED","message":"fixture"}', self.created.task.id))
        return directory

    def get(self, suffix=""):
        return self.client.get(self.prefix + suffix, headers=self.headers)

    def test_unbound_run_configuration_environment_and_bounded_lists(self):
        self.assertEqual(self.get().status_code, 200)
        self.assertEqual(self.get("/results").json()["training_results"]["status"], "UNBOUND")
        self.assertEqual(self.get("/configuration").json()["input_config"], {"example": 1})
        self.assertEqual(self.get("/environment").json()["preflight_observation"]["python"]["version"], "test")
        self.assertEqual(self.get("/artifacts").json()["items"], [])
        listed = self.client.get("/api/v1/runs?limit=1&status=CREATED", headers=self.headers).json()
        self.assertEqual(listed["items"][0]["id"], self.created.run.id)
        self.assertEqual(self.client.get("/api/v1/runs?limit=501", headers=self.headers).status_code, 422)
        self.assertEqual(self.client.get("/api/v1/runs/" + str(uuid4()), headers=self.headers).status_code, 404)

    def test_nonfinite_history_is_explicit_and_local_completion_does_not_override_failure(self):
        directory = self.bind()
        (directory / "training_results.json").write_text('{"results":{"loss":NaN,"best":Infinity,"x":[-Infinity,1]}}')
        response = self.get("/results")
        self.assertEqual(response.status_code, 200, response.text)
        result = response.json()
        self.assertEqual(result["status"], "FAILED")
        self.assertTrue(result["status_disagreement"])
        self.assertEqual(result["error"]["code"], "FINAL_FLUSH_FAILED")
        report = result["training_results"]
        self.assertIsNone(report["data"]["results"]["loss"])
        self.assertEqual({note["path"] for note in report["nonfinite"]}, {"/results/loss", "/results/best", "/results/x/0"})
        self.assertNotIn("NaN", response.text)

    def test_invalid_large_duplicate_missing_and_escaping_result_evidence(self):
        directory = self.bind()
        self.assertEqual(self.get("/results").json()["training_results"]["status"], "MISSING")
        for content, status in ((b'{"x":1,"x":2}', "INVALID_OR_UNREADABLE"), (b'{', "INVALID_OR_UNREADABLE"),
                                (b'x' * (4 * 1024 * 1024 + 1), "TOO_LARGE")):
            (directory / "training_results.json").write_bytes(content)
            self.assertEqual(self.get("/results").json()["training_results"]["status"], status)
        with self.actor.database.write() as connection:
            connection.execute("UPDATE runs SET run_dir=? WHERE id=?", (str(self.root.parent), self.created.run.id))
        self.assertEqual(self.get("/results").json()["pipeline_record"]["status"], "INVALID_OR_UNREADABLE")

    def test_experiment_grouping_archive_cas_and_deletion_protection(self):
        response = self.client.post("/api/v1/experiments", headers=self.headers, json={"name": "实验 A", "tags": ["cpu"]})
        self.assertEqual(response.status_code, 201, response.text)
        experiment = response.json()
        path = "/api/v1/experiments/" + experiment["id"]
        moved = self.client.patch(self.prefix, headers=self.headers, json={"experiment_id": experiment["id"]})
        self.assertEqual(moved.json()["experiment_id"], experiment["id"])
        self.assertEqual(self.client.patch(self.prefix, headers=self.headers, json={"archived": True}).status_code, 409)
        body = {"name": "archived", "expected_updated_at": experiment["updated_at"], "archived": True}
        self.assertEqual(self.client.patch(path, headers=self.headers, json=body).status_code, 200)
        self.assertEqual(self.client.get(path, headers=self.headers).json()["tags"], ["cpu"])
        self.assertEqual(self.client.patch(path, headers=self.headers, json=body).status_code, 409)
        self.assertEqual(self.client.patch(self.prefix, headers=self.headers, json={"experiment_id": experiment["id"]}).status_code, 409)
        default = self.client.get("/api/v1/experiments/" + DEFAULT_EXPERIMENT_ID, headers=self.headers).json()
        self.assertEqual(self.client.patch("/api/v1/experiments/" + DEFAULT_EXPERIMENT_ID, headers=self.headers,
            json={"name": "Default", "expected_updated_at": default["updated_at"], "archived": True}).status_code, 409)
        self.bind()
        self.assertEqual(self.client.patch(self.prefix, headers=self.headers, json={"archived": True}).status_code, 200)
        self.assertEqual(self.client.get("/api/v1/runs?archived=true", headers=self.headers).json()["items"][0]["id"], self.created.run.id)
        self.assertEqual(self.client.delete(self.prefix, headers=self.headers).status_code, 405)

    def test_session_readiness_resume_transport_and_no_api_torch_import(self):
        self.assertEqual(self.client.get(self.prefix).status_code, 401)
        response = self.client.post(self.prefix + "/resume", headers=self.headers,
            json={"checkpoint_artifact_id": str(uuid4()), "mode": "full"})
        self.assertEqual(response.status_code, 400)
        response = self.client.post(self.prefix + "/resume", headers={**self.headers, "Idempotency-Key": "r"},
            json={"checkpoint_artifact_id": str(uuid4()), "mode": "pause"})
        self.assertEqual(response.status_code, 422)
        self.actor.running = False
        self.assertEqual(self.get().status_code, 503)
        self.actor.running = True
        result = subprocess.run([sys.executable, "-B", "-c", "import workbench.app,workbench.resume,workbench.runs; import sys; assert 'torch' not in sys.modules"],
            capture_output=True, timeout=15, creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0)
        self.assertEqual(result.returncode, 0, result.stderr)
