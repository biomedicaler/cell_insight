"""G1: real hidden Windows fake Worker + in-process ASGI, never a TCP server."""
from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import unittest
from uuid import uuid4

import anyio
from fastapi.testclient import TestClient

from workbench.app import AppSettings, create_app
from workbench.contracts import ResultFile
from workbench.supervisor import Supervisor
from workbench.worker_io import AttemptFiles, config_digest

if os.name == "nt":
    from workbench.processes.identity import inspect, observe_spawn, terminate_verified
    from workbench.processes.windows import worker_creation_flags

ROOT = Path(__file__).resolve().parents[1]
TOKEN = "telemetry_session_" + "a" * 40
ORIGIN = "http://127.0.0.1:8765"
HEADERS = {"X-Workbench-Session": TOKEN}


@unittest.skipUnless(os.name == "nt", "G1 requires real Windows process evidence")
class EventIntegrationTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(prefix="cellinsight G1 ")
        self.workspace = Path(self.temporary.name).resolve() / "工作区"
        self.actors, self.processes = [], []
        self.mode = "normal"
        self.small_batches = False
        self.finalizing_observations = []

    def tearDown(self):
        for actor in reversed(self.actors):
            actor.close()
        for process, identity in self.processes:
            observation = inspect(identity)
            if observation.state == "matched":
                terminate_verified(identity, timeout=5)
            elif observation.state == "unknown":
                self.fail("Cannot verify fixture process for cleanup")
            process.wait(timeout=8)
        self.temporary.cleanup()

    def launch(self, launch, workspace):
        files = AttemptFiles(workspace, launch.task_id, launch.attempt_nonce)
        with files.path("stdout.log").open("ab", buffering=0) as out, files.path("stderr.log").open("ab", buffering=0) as err:
            process = subprocess.Popen([sys.executable, "-B", "-u",
                str(ROOT / "workbench_tests/fixtures/telemetry_worker.py"), str(workspace.root),
                launch.task_id, launch.attempt_nonce, self.mode], cwd=ROOT,
                env=dict(os.environ, PYTHONDONTWRITEBYTECODE="1", PYTHONIOENCODING="utf-8"),
                stdin=subprocess.DEVNULL, stdout=out, stderr=err, shell=False, close_fds=True,
                creationflags=worker_creation_flags())
        self.processes.append((process, observe_spawn(process, launch.executable)))
        return process

    def client(self):
        def factory(workspace):
            actor = Supervisor(workspace, launcher=self.launch, poll_interval=.03,
                preflight=lambda _: {"passed": True, "fingerprint": "a" * 64})
            if self.small_batches:
                original_import = actor.event_importer.import_task
                actor.event_importer.import_task = lambda task_id, **kwargs: original_import(task_id, max_events=8, **kwargs)
                def observe_finalizing(stage, task_id):
                    if stage == "after_finalizing":
                        row = actor.repository.task_record(task_id)
                        files = AttemptFiles(workspace, task_id, row["attempt_nonce"])
                        final = files.read_model("result.json", ResultFile)
                        self.finalizing_observations.append((row["state"], row["reserved_resource"],
                                                            row["last_source_seq"], final.final_source_seq))
                actor.fault_hook = observe_finalizing
            self.actors.append(actor)
            return actor
        app = create_app(AppSettings(self.workspace, session_token=TOKEN, enable_task_management=True),
                         supervisor_factory=factory)
        return TestClient(app, base_url=ORIGIN, client=("127.0.0.1", 51123))

    def wait(self, predicate, timeout=12):
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            result = predicate()
            if result:
                return result
            time.sleep(.025)
        diagnostics = [repr(actor._failure) for actor in self.actors]
        for path in self.workspace.glob("tasks/*/attempts/*/stderr.log"):
            diagnostics.append(path.read_text(encoding="utf-8", errors="replace")[-1000:])
        self.fail("G1 condition timed out: " + "\n".join(diagnostics))

    def create(self, client):
        config = {"fixture": "fixed telemetry"}
        response = client.post("/api/v1/tasks", headers={**HEADERS, "Idempotency-Key": str(uuid4())},
            json={"model_name": "fake", "pipeline_type": "fake", "input_config": config,
                  "resolved_config": config, "config_digest": config_digest(config),
                  "resource": {"requires_gpu": True, "gpu_uuid": str(uuid4())}})
        self.assertEqual(response.status_code, 201, response.text)
        task, run = response.json()["task"], response.json()["run"]
        response = client.post(f"/api/v1/tasks/{task['id']}/submit", headers=HEADERS,
                               json={"expected_version": task["version"]})
        self.assertEqual(response.status_code, 202, response.text)
        task = self.wait(lambda: self.get_task(client, task["id"]) if self.get_task(client, task["id"])["attempt_nonce"] else None)
        files = AttemptFiles(self.workspace, task["id"], task["attempt_nonce"])
        self.wait(lambda: files.path("fixture.wave0.ready").exists())
        return task, run, files

    def get_task(self, client, task_id):
        response = client.get(f"/api/v1/tasks/{task_id}", headers=HEADERS)
        self.assertEqual(response.status_code, 200, response.text)
        return response.json()

    def metrics(self, client, run_id):
        response = client.get(f"/api/v1/runs/{run_id}/metrics", headers=HEADERS)
        self.assertEqual(response.status_code, 200, response.text)
        return response.json()

    def socket(self, client):
        ticket = client.post("/api/v1/ws/tickets", headers=HEADERS)
        self.assertEqual(ticket.status_code, 201, ticket.text)
        return client.websocket_connect("ws://127.0.0.1:8765/api/v1/ws/events", headers={"Origin": ORIGIN},
            subprotocols=["cell-insight.v1", "ticket." + ticket.json()["ticket"]])

    def replay(self, socket, task_id, after=0):
        socket.send_json({"op": "subscribe", "task_ids": [task_id], "after_event_id": after})
        snapshot = self.receive(socket)
        self.assertEqual(snapshot["type"], "snapshot")
        events = []
        for _ in range(1000):
            event = self.receive(socket)
            if event["type"] == "replay_complete":
                return snapshot, events, event["after_event_id"]
            self.assertFalse(event.get("ephemeral", False), event)
            events.append(event)
        self.fail("Replay did not complete within bounded fixture event count")

    @staticmethod
    def receive(socket):
        # TestClient has no public receive timeout. Bound its pinned Starlette
        # transport here so a missing live event fails instead of hanging G1.
        async def bounded():
            with anyio.fail_after(12):
                return await socket._send_rx.receive()
        message = socket.portal.call(bounded)
        if message["type"] == "websocket.close":
            raise AssertionError("Unexpected socket close: " + str(message))
        return json.loads(message["text"])

    def test_restart_compensates_offline_events_metrics_logs_and_final_backlog(self):
        with self.client() as first:
            task, run, files = self.create(first)
            self.wait(lambda: self.metrics(first, run["id"])["raw_count"] == 6)
            with self.socket(first) as socket:
                _, before, cursor = self.replay(socket, task["id"])
            self.assertEqual(sum(event["type"] == "metric.batch" for event in before), 3)
        # No API/Supervisor is running while this second wave is written.
        self.assertEqual(inspect(self.processes[0][1]).state, "matched")
        files.path("fixture.wave0.continue").write_text("continue", encoding="utf-8")
        self.wait(lambda: files.path("fixture.wave1.ready").exists())
        with self.actors[0].database.read() as connection:
            self.assertEqual(connection.execute("SELECT count(*) FROM metrics").fetchone()[0], 6)
        with self.client() as second:
            self.wait(lambda: self.metrics(second, run["id"])["raw_count"] == 12)
            with self.socket(second) as socket:
                snapshot, recovered, _ = self.replay(socket, task["id"], cursor)
                self.assertEqual(snapshot["tasks"][0]["attempt_nonce"], task["attempt_nonce"])
                self.assertEqual(sum(event["type"] == "metric.batch" for event in recovered), 3)
                self.assertTrue(all(event["event_id"] > cursor for event in recovered))
                files.path("fixture.wave1.continue").write_text("continue", encoding="utf-8")
                live = []
                for _ in range(500):
                    event = self.receive(socket)
                    if event.get("ephemeral"):
                        self.fail("Unexpected gap in known intact sequence: " + str(event))
                    live.append(event)
                    if event["type"] == "task.resource_released":
                        break
                else:
                    self.fail("Live stream did not observe terminal resource release")
            final = self.get_task(second, task["id"])
            self.assertEqual(final["state"], "COMPLETED")
            self.assertIsNone(final["reserved_resource"])
            self.assertEqual(len(self.processes), 1, "Restart must not launch a duplicate Worker")
            all_seen = before + recovered + live
            ids = [event["event_id"] for event in all_seen]
            self.assertEqual(ids, sorted(set(ids)))
            metrics = self.metrics(second, run["id"])
            self.assertEqual(metrics["raw_count"], 18)
            for series in ("train/loss/step", "train/lr/step"):
                self.assertEqual([point["axis_value"] for point in metrics["points"] if point["series_key"] == series],
                                 list(range(4, 37, 4)))
            unavailable = [point for point in metrics["points"] if point["value_status"] == "UNAVAILABLE"]
            self.assertEqual(len(unavailable), 1)
            self.assertIsNone(unavailable[0]["value"])
            logs = second.get(f"/api/v1/tasks/{task['id']}/logs", headers=HEADERS).json()
            self.assertIn("中文指标 step=36", logs["text"])
            self.assertIn("FAKE_WORKER_COMPLETE", logs["text"])
            row = self.actors[-1].repository.task_record(task["id"])
            result = files.read_model("result.json", ResultFile)
            self.assertEqual(row["last_source_seq"], result.final_source_seq)
            self.assertEqual(row["ingest_byte_offset"], files.path("events.jsonl").stat().st_size)
            with self.actors[-1].database.read() as connection:
                count = connection.execute("SELECT count(*) FROM task_events WHERE producer_id=?",
                    (task["id"] + ":" + task["attempt_nonce"],)).fetchone()[0]
                self.assertEqual(count, result.final_source_seq)
                artifact = connection.execute("SELECT * FROM artifacts").fetchone()
                self.assertEqual(artifact["status"], "COMMITTED")
                self.assertEqual(artifact["pinned"], 0)

    def test_corrupt_event_stream_still_delivers_stop_and_reports_execution_outcome(self):
        with self.client() as client:
            task, _, files = self.create(client)
            with files.path("events.jsonl").open("ab") as stream:
                # The fixture owns a non-append file handle. Leave enough bad
                # tail that its subsequent two stop events cannot overwrite
                # all injected corruption at the original handle position.
                stream.write(b'{"broken":' + b'x' * 16384 + b'\n')
                stream.flush()
                os.fsync(stream.fileno())
            actor = self.actors[-1]
            self.wait(lambda: actor.repository.payload(task["id"]).get("ingest_gap"))
            self.wait(lambda: self.get_task(client, task["id"])["health"] == "blocked")
            request_id = str(uuid4())
            for _ in range(30):
                current = self.get_task(client, task["id"])
                stopped = client.post(f"/api/v1/tasks/{task['id']}/stop", headers=HEADERS,
                    json={"expected_version": current["version"],
                          "request_id": request_id, "mode": "boundary", "save_checkpoint": False})
                if stopped.status_code != 409:
                    break
            self.assertEqual(stopped.status_code, 202, stopped.text)
            self.wait(lambda: actor.repository.get_task(task["id"]).finished_at is not None)
            row = actor.repository.task_record(task["id"])
            self.assertEqual(row["state"], "FAILED")
            self.assertEqual(row["execution_outcome"], "cancelled")
            self.assertIsNotNone(row["stop_ack_at"])
            self.assertEqual(json.loads(row["error_json"])["code"], "EVENT_STREAM_GAP")
            self.wait(lambda: actor.repository.get_task(task["id"]).reserved_resource is None)
            snapshot = client.get("/api/v1/events/snapshot", params={"task_id": task["id"]}, headers=HEADERS).json()
            self.assertEqual(len(snapshot["ingest_gaps"]), 1)

    def test_final_cursor_and_result_binding_cannot_override_verified_event_projection(self):
        for mode in ("final_ahead", "final_behind", "wrong_binding", "missing_binding"):
            with self.subTest(mode=mode), self.client() as client:
                self.mode = mode
                task, run, files = self.create(client)
                actor = self.actors[-1]
                self.wait(lambda: actor.repository.get_task(task["id"]).finished_at is not None)
                self.wait(lambda: actor.repository.get_task(task["id"]).reserved_resource is None)
                row = actor.repository.task_record(task["id"])
                self.assertEqual(row["state"], "FAILED")
                self.assertEqual(row["execution_outcome"], "success")
                payload = json.loads(row["payload_json"])
                if mode.startswith("final_"):
                    self.assertEqual(json.loads(row["error_json"])["code"], "EVENT_STREAM_GAP")
                    self.assertEqual(payload["ingest_gap"]["code"], "final_sequence_mismatch")
                else:
                    self.assertEqual(json.loads(row["error_json"])["code"], "FINAL_RUN_BINDING_INVALID")
                    binding = actor.repository.get_run(run["id"]).pipeline_run_id
                    self.assertEqual(binding, None if mode == "missing_binding" else "telemetry-" + run["id"])
                    self.assertIsNotNone(payload["finalization"]["decision"]["result"])
                self.assertTrue(actor.running)

    def test_finalizing_keeps_reservation_until_bounded_event_backlog_commits(self):
        self.mode, self.small_batches = "quick", True
        with self.client() as client:
            task, _, files = self.create(client)
            actor = self.actors[-1]
            self.wait(lambda: actor.repository.get_task(task["id"]).finished_at is not None)
            self.wait(lambda: actor.repository.get_task(task["id"]).reserved_resource is None)
            self.assertEqual(len(self.finalizing_observations), 1)
            state, reservation, imported, final = self.finalizing_observations[0]
            self.assertEqual(state, "FINALIZING")
            self.assertIsNotNone(reservation)
            self.assertLess(imported, final)
            row = actor.repository.task_record(task["id"])
            self.assertEqual(row["state"], "COMPLETED")
            self.assertEqual(row["last_source_seq"], final)
            self.assertEqual(row["ingest_byte_offset"], files.path("events.jsonl").stat().st_size)


if __name__ == "__main__":
    unittest.main()
