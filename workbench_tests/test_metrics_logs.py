"""P1-05 raw Metric pages and byte-accurate logs using temporary files only.

SQL fixtures describe fictional Worker output; no process or training starts.
HTTP requests use an in-process ASGI client, not a listening web service.
"""
from __future__ import annotations

import os
from pathlib import Path
import stat
import subprocess
import tempfile
import unittest
from unittest.mock import patch
from uuid import uuid4

from fastapi.testclient import TestClient

from workbench.api.logs import router_factory as logs_router
from workbench.api.metrics import router_factory as metrics_router
from workbench.app import AppSettings, create_app
from workbench.contracts import ErrorResponse
from workbench.db import Database
from workbench.logs import LogsService
from workbench.metrics import MetricsService
from workbench.paths import PathPolicyError
from workbench.repository import MetricRecord, NotFound, Repository, TrainSubmission
from workbench.tasks import SupervisorUnavailable
from workbench.worker_io import AttemptFiles


NOW = "2026-12-11T00:00:00Z"
TOKEN = "metrics_logs_test_" + "a" * 40
ORIGIN = "http://127.0.0.1:8765"


class MetricsLogsTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(prefix="cellinsight metrics logs ")
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name).resolve() / "工作区 with spaces"
        self.database = Database(self.root)
        self.database.initialize()
        self.repository = Repository(self.database)
        self.metrics = MetricsService(self.database)
        self.logs = LogsService(self.database)
        self.first = self.create()

    def create(self):
        return self.repository.create_train(
            TrainSubmission(model_name="fictional", pipeline_type="fictional"),
            idempotency_key=str(uuid4()))

    def metric(self, created=None, **overrides):
        created = created or self.first
        with self.database.write() as connection:
            event_id = connection.execute(
                "INSERT INTO task_events(task_id,producer_id,source_seq,type,payload_json,created_at) "
                "VALUES (?,?,1,'metric.batch','{}',?)", (created.task.id, str(uuid4()), NOW)).lastrowid
            values = dict(run_id=created.run.id, event_id=event_id, series_key="loss/train/epoch",
                          name="loss", split="train", axis="epoch", aggregation="mean",
                          axis_value=1, epoch=1, value=0.25, value_status="VALID", observed_at=NOW)
            values.update(overrides)
            self.repository.insert_metric(connection, MetricRecord(**values))

    def log_file(self, content=b"", *, created=None, stream="stdout", state="RUNNING"):
        created = created or self.first
        nonce = str(uuid4())
        with self.database.write() as connection:
            # Fictional scope fixture, not a lifecycle service transition.
            connection.execute("UPDATE tasks SET attempt_nonce=?,state=? WHERE id=?",
                               (nonce, state, created.task.id))
        files = AttemptFiles(self.database.workspace, created.task.id, nonce)
        files.directory.mkdir(parents=True)
        path = files.path(stream + ".log")
        path.write_bytes(content)
        return path

    def client(self):
        app = create_app(AppSettings(self.root, session_token=TOKEN))
        app.include_router(metrics_router(self.metrics))
        app.include_router(logs_router(self.logs))
        client = TestClient(app, base_url=ORIGIN, client=("127.0.0.1", 50000),
                            raise_server_exceptions=False)
        client.__enter__()
        self.addCleanup(client.__exit__, None, None, None)
        return client

    def test_raw_metric_pages_preserve_coordinates_nulls_status_and_order(self):
        for axis_value, value, status in ((4, 0.2, "VALID"), (1, None, "UNAVAILABLE"),
                                          (4, None, "NONFINITE")):
            self.metric(axis_value=axis_value, epoch=None, value=value, value_status=status)
        first = self.metrics.query(self.first.run.id, max_points=2)
        self.assertFalse(first["sampled"])
        self.assertTrue(first["has_more"])
        self.assertEqual(first["raw_count"], 3)
        self.assertEqual(first["ordering"], "id")
        self.assertEqual([p["axis_value"] for p in first["points"]], [4, 1])
        self.assertIsNone(first["points"][1]["value"])
        self.assertIsNone(first["points"][1]["epoch"])
        self.assertIsNone(first["points"][1]["global_step"])
        second = self.metrics.query(self.first.run.id, after_id=first["next_cursor"], max_points=2)
        self.assertFalse(second["has_more"])
        self.assertEqual(second["raw_count"], 3)
        self.assertEqual(len(second["points"]), 1)
        self.assertEqual(second["points"][0]["value_status"], "NONFINITE")
        self.assertIsNone(second["points"][0]["value"])
        self.assertGreater(second["next_cursor"], first["next_cursor"])

    def test_metric_filters_isolate_run_series_axis_and_range(self):
        self.metric(axis_value=1)
        self.metric(axis_value=3)
        self.metric(series_key="loss/val/epoch", split="val", axis_value=2)
        self.metric(series_key="loss/train/step", axis="optimizer_step", axis_value=2, global_step=2)
        self.metric(series_key="summary", axis="summary", axis_value=0)
        other = self.create()
        self.metric(other, axis_value=2, value=999.0)
        result = self.metrics.query(self.first.run.id, series_key="loss/train/epoch",
                                    axis="epoch", from_value=2, to_value=4)
        self.assertEqual(result["raw_count"], 1)
        self.assertEqual(result["points"][0]["axis_value"], 3)
        self.assertEqual({p["run_id"] for p in self.metrics.query(self.first.run.id)["points"]},
                         {self.first.run.id})
        self.assertEqual(self.metrics.query(other.run.id)["points"][0]["value"], 999.0)

    def test_metric_cursor_accepts_later_insert_with_smaller_axis_value(self):
        self.metric(axis_value=8)
        first = self.metrics.query(self.first.run.id)
        self.metric(axis_value=0)
        second = self.metrics.query(self.first.run.id, after_id=first["next_cursor"])
        self.assertEqual([p["axis_value"] for p in second["points"]], [0])
        self.assertGreater(second["watermark"], first["watermark"])

    def test_empty_metrics_differ_from_missing_run(self):
        empty = self.metrics.query(self.first.run.id)
        self.assertEqual(empty["points"], [])
        self.assertEqual(empty["raw_count"], 0)
        self.assertFalse(empty["has_more"])
        with self.assertRaises(NotFound):
            self.metrics.query(str(uuid4()))

    def test_metric_bounds_and_ambiguous_coordinate_ranges_are_rejected(self):
        for kwargs in ({"max_points": 0}, {"max_points": 2001}, {"max_points": True},
                       {"after_id": -1}, {"after_id": 2**63}, {"axis": "invented"},
                       {"from_value": 1}, {"axis": "epoch", "from_value": 5, "to_value": 2}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                self.metrics.query(self.first.run.id, **kwargs)

    def test_logs_before_launch_or_before_file_do_not_create_directories(self):
        missing = self.logs.read(self.first.task.id)
        self.assertFalse(missing["available"])
        self.assertIsNone(missing["gap"])
        self.assertFalse((self.root / "tasks").exists())
        nonce = str(uuid4())
        with self.database.write() as connection:
            connection.execute("UPDATE tasks SET attempt_nonce=? WHERE id=?", (nonce, self.first.task.id))
        missing = self.logs.read(self.first.task.id)
        self.assertFalse(missing["available"])
        self.assertFalse((self.root / "tasks").exists())
        with self.assertRaises(NotFound):
            self.logs.read(str(uuid4()))

    def test_log_utf8_chunks_preserve_chinese_and_emoji_without_repetition(self):
        expected = "A中文🙂B\n日志\n"
        self.log_file(expected.encode("utf-8"))
        generation, offset, parts = None, 0, []
        for _ in range(30):
            page = self.logs.read(self.first.task.id, generation=generation, offset=offset, max_bytes=4)
            self.assertIsNone(page["gap"])
            self.assertEqual(page["replacement_characters"], 0)
            self.assertLessEqual(page["next_offset"] - offset, 4)
            if generation is not None:
                self.assertEqual(page["generation"], generation)
            generation, offset = page["generation"], page["next_offset"]
            parts.append(page["text"])
            if not page["has_more"]:
                break
        self.assertEqual("".join(parts), expected)
        self.assertEqual(offset, len(expected.encode("utf-8")))

    def test_incomplete_utf8_tail_waits_for_append_at_same_byte_offset(self):
        path = self.log_file(b"A\xe4\xb8")
        first = self.logs.read(self.first.task.id)
        self.assertEqual(first["text"], "A")
        self.assertEqual(first["next_offset"], 1)
        self.assertTrue(first["pending_utf8"])
        self.assertTrue(first["has_more"])
        waiting = self.logs.read(self.first.task.id, generation=first["generation"], offset=1)
        self.assertEqual(waiting["text"], "")
        self.assertEqual(waiting["next_offset"], 1)
        with path.open("ab") as source:
            source.write(b"\xadB")
        second = self.logs.read(self.first.task.id, generation=first["generation"], offset=1)
        self.assertEqual(second["text"], "中B")
        self.assertEqual(second["next_offset"], 5)
        self.assertEqual(second["generation"], first["generation"])
        self.assertFalse(second["pending_utf8"])

    def test_invalid_bytes_are_explicit_and_terminal_tail_can_be_consumed(self):
        self.log_file(b"A\xff" + "�".encode("utf-8") + b"\xe4\xb8", state="FAILED")
        page = self.logs.read(self.first.task.id)
        self.assertEqual(page["text"], "A���")
        self.assertEqual(page["replacement_characters"], 2)  # literal U+FFFD is not an error
        self.assertEqual(page["next_offset"], 7)
        self.assertFalse(page["pending_utf8"])
        self.assertFalse(page["has_more"])

    def test_log_cursor_misalignment_missing_generation_and_eof_are_explicit_gaps(self):
        self.log_file("中文".encode("utf-8"))
        first = self.logs.read(self.first.task.id)
        for offset, generation, reason in ((1, first["generation"], "invalid_utf8_boundary"),
                                          (3, None, "generation_required"),
                                          (7, first["generation"], "offset_past_end"),
                                          (0, "0" * 64, "generation_changed")):
            with self.subTest(reason=reason):
                result = self.logs.read(self.first.task.id, generation=generation, offset=offset)
                self.assertEqual(result["gap"]["reason"], reason)
                self.assertEqual(result["text"], "")
                self.assertEqual(result["next_offset"], 0)
                self.assertEqual(result["end_offset"], 6)
                self.assertFalse(result["has_more"])

    def test_file_rotation_and_observed_truncation_do_not_silently_restart(self):
        path = self.log_file(b"original")
        first = self.logs.read(self.first.task.id)
        replacement = path.with_suffix(".replacement")
        replacement.write_bytes(b"replacement")
        os.replace(replacement, path)
        rotated = self.logs.read(self.first.task.id, generation=first["generation"], offset=first["next_offset"])
        self.assertEqual(rotated["gap"]["reason"], "generation_changed")
        self.assertNotEqual(rotated["generation"], first["generation"])
        fresh = self.logs.read(self.first.task.id, generation=rotated["generation"], offset=0)
        self.assertEqual(fresh["text"], "replacement")
        path.write_bytes(b"x")
        truncated = self.logs.read(self.first.task.id, generation=fresh["generation"], offset=fresh["next_offset"])
        self.assertEqual(truncated["gap"]["reason"], "offset_past_end")
        self.assertEqual(truncated["end_offset"], 1)
        self.assertEqual(truncated["text"], "")

    def test_log_generation_is_scoped_to_attempt_task_and_stream(self):
        stdout = self.log_file(b"out")
        stdout.with_name("stderr.log").write_bytes(b"err")
        first = self.logs.read(self.first.task.id)
        stderr = self.logs.read(self.first.task.id, stream="stderr", generation=first["generation"])
        self.assertEqual(stderr["gap"]["reason"], "generation_changed")
        other = self.create()
        self.log_file(b"other", created=other)
        cross = self.logs.read(other.task.id, generation=first["generation"])
        self.assertEqual(cross["gap"]["reason"], "generation_changed")
        self.log_file(b"new attempt")
        replaced = self.logs.read(self.first.task.id, generation=first["generation"])
        self.assertEqual(replaced["gap"]["reason"], "generation_changed")
        self.assertNotEqual(replaced["generation"], first["generation"])

    def test_logs_are_bounded_and_arbitrary_paths_are_not_streams(self):
        self.log_file(b"a" * 100)
        first = self.logs.read(self.first.task.id, max_bytes=4)
        self.assertEqual(first["text"], "aaaa")
        self.assertEqual(first["next_offset"], 4)
        self.assertTrue(first["has_more"])
        for kwargs in ({"stream": "../../secret"}, {"stream": "C:\\secret"},
                       {"max_bytes": 3}, {"max_bytes": 262145}, {"offset": -1},
                       {"offset": 2**63}, {"generation": "bad"}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                self.logs.read(self.first.task.id, **kwargs)

    def test_junction_cannot_redirect_a_log_read_outside_workspace(self):
        external = Path(self.temporary.name).resolve() / "outside"
        external.mkdir()
        sentinel = external / "stdout.log"
        sentinel.write_text("private-external-sentinel", encoding="utf-8")
        nonce = str(uuid4())
        with self.database.write() as connection:
            connection.execute("UPDATE tasks SET attempt_nonce=? WHERE id=?", (nonce, self.first.task.id))
        link = self.root / "tasks" / self.first.task.id / "attempts" / nonce
        link.parent.mkdir(parents=True)
        if os.name == "nt":
            result = subprocess.run([str(Path(os.environ["SystemRoot"]) / "System32/cmd.exe"),
                                     "/d", "/c", "mklink", "/J", str(link), str(external)],
                                    capture_output=True, check=False)
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        else:
            link.symlink_to(external, target_is_directory=True)
        try:
            with self.assertRaises(PathPolicyError):
                self.logs.read(self.first.task.id)
            response = self.client().get(f"/api/v1/tasks/{self.first.task.id}/logs",
                                         headers={"X-Workbench-Session": TOKEN})
            self.assertEqual(response.status_code, 409, response.text)
            self.assertNotIn("private-external-sentinel", response.text)
        finally:
            # Remove only the verified link object; never recursively follow it.
            self.assertTrue(link.absolute().is_relative_to(Path(self.temporary.name).resolve()))
            metadata = link.lstat()
            self.assertTrue(stat.S_ISLNK(metadata.st_mode) or getattr(metadata, "st_file_attributes", 0) & 0x400)
            if os.name == "nt" and not link.is_symlink():
                os.rmdir(link)
            else:
                link.unlink()
        self.assertEqual(sentinel.read_text(encoding="utf-8"), "private-external-sentinel")

    def test_http_routes_auth_validate_query_and_preserve_safe_error_shape(self):
        self.metric(value=None, value_status="UNAVAILABLE")
        self.log_file("日志".encode("utf-8"))
        client = self.client()
        metrics_url = f"/api/v1/runs/{self.first.run.id}/metrics"
        logs_url = f"/api/v1/tasks/{self.first.task.id}/logs"
        headers = {"X-Workbench-Session": TOKEN}
        self.assertEqual(client.get(metrics_url).status_code, 401)
        response = client.get(metrics_url, headers=headers)
        self.assertEqual(response.status_code, 200, response.text)
        self.assertIsNone(response.json()["points"][0]["value"])
        response = client.get(logs_url, headers=headers)
        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual(response.json()["text"], "日志")
        cases = ((metrics_url + "?max_points=2001", 422), (metrics_url + "?from=2", 400),
                 (logs_url + "?stream=../../secret", 422), (logs_url + "?max_bytes=3", 422),
                 (f"/api/v1/runs/{uuid4()}/metrics", 404), (f"/api/v1/tasks/{uuid4()}/logs", 404))
        for url, status in cases:
            with self.subTest(url=url):
                response = client.get(url, headers=headers)
                self.assertEqual(response.status_code, status, response.text)
                error = ErrorResponse.model_validate(response.json())
                self.assertEqual(response.headers["x-request-id"], error.request_id)
                self.assertEqual(response.headers["cache-control"], "no-store")
                self.assertNotIn(TOKEN, response.text)
                self.assertNotIn("secret", response.text)

    def test_unready_gate_prevents_reads_and_returns_safe_503(self):
        def unavailable():
            raise SupervisorUnavailable()
        self.metrics.gate = unavailable
        self.logs.gate = unavailable
        with patch.object(self.database, "read", side_effect=AssertionError("gate must run first")):
            with self.assertRaises(SupervisorUnavailable):
                self.metrics.query(self.first.run.id)
            with self.assertRaises(SupervisorUnavailable):
                self.logs.read(self.first.task.id)
        client = self.client()
        for url in (f"/api/v1/runs/{self.first.run.id}/metrics", f"/api/v1/tasks/{self.first.task.id}/logs"):
            response = client.get(url, headers={"X-Workbench-Session": TOKEN})
            self.assertEqual(response.status_code, 503, response.text)
            self.assertEqual(response.json()["code"], "SUPERVISOR_UNAVAILABLE")


if __name__ == "__main__":
    unittest.main()
