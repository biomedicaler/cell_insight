"""P1-05 event import with local files/SQLite only, without running a Worker."""
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import sys
import tempfile
import threading
import unittest
from unittest.mock import patch
from uuid import uuid4

from workbench.contracts import LaunchFile, ResourceRequest
from workbench.db import Database
from workbench.events import EventImporter, MAX_JSON_BYTES, MAX_VERIFIED_ARTIFACT_BYTES
from workbench.repository import Conflict, Repository, TrainSubmission
from workbench.worker_io import AttemptFiles, canonical_json, config_digest, launch_digest


NOW = "2026-12-11T00:00:00Z"


class SimulatedCrash(BaseException):
    pass


class EventReplayTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(prefix="ci event ")
        self.addCleanup(self.temporary.cleanup)
        self.database = Database(Path(self.temporary.name).resolve() / "workspace")
        self.database.initialize()
        self.repo = Repository(self.database)
        self.submission = {"resolved_config": {"fixture": True}}
        created = self.repo.create_train(TrainSubmission(
            model_name="fixture", pipeline_type="fixture", resolved_config=self.submission["resolved_config"],
            config_digest=config_digest(self.submission["resolved_config"])), idempotency_key=str(uuid4()))
        task = created.task
        for target in ("PREFLIGHT", "QUEUED"):
            task = self.repo.transition(task.id, expected_state=task.state, expected_version=task.version,
                                        target=target, reason="fixture")
        self.nonce = str(uuid4())
        self.files = AttemptFiles(self.database.workspace, task.id, self.nonce)
        values = dict(schema_version=1, task_id=task.id, run_id=task.run_id, attempt_nonce=self.nonce,
                      kind="train", created_at=NOW, executable=str(Path(sys.executable).resolve()),
                      cwd=str(Path.cwd().resolve()), task_dir=str(self.files.directory),
                      submission_path=str(self.files.path("submission.json")),
                      resource=ResourceRequest().model_dump(mode="json"),
                      config_digest=config_digest(self.submission["resolved_config"]), launch_digest="0" * 64)
        values["launch_digest"] = launch_digest(values)
        self.launch = LaunchFile(**values)
        self.task = self.repo.reserve(task.id, expected_version=task.version, attempt_nonce=self.nonce,
                                      launch_digest=self.launch.launch_digest, launch=self.launch)
        self.files.prepare(self.launch, self.submission)
        self.importer = EventImporter(self.database)

    def event(self, sequence, event_type="task.progress", payload=None, **overrides):
        value = dict(schema_version=1, task_id=self.task.id, run_id=self.task.run_id,
                     attempt_nonce=self.nonce, source_seq=sequence, type=event_type,
                     timestamp=NOW, payload={} if payload is None else payload)
        value.update(overrides)
        return value

    def metric(self, sequence, **overrides):
        point = dict(series_key="loss/train/step", name="loss", split="train", axis="optimizer_step",
                     aggregation="batch", axis_value=sequence, value=0.25, value_status="VALID")
        point.update(overrides)
        return self.event(sequence, "metric.batch", {"metrics": [point]})

    def append(self, *events):
        with self.files.path("events.jsonl").open("ab") as stream:
            for event in events:
                stream.write(event if isinstance(event, bytes) else canonical_json(event) + b"\n")

    def import_(self, **options):
        return self.importer.import_task(self.task.id, **options)

    def counts(self):
        with self.database.read() as connection:
            return tuple(connection.execute("SELECT COUNT(*) FROM " + table).fetchone()[0]
                         for table in ("task_events", "metrics", "artifacts"))

    def cursor(self):
        task = self.repo.task_record(self.task.id)
        return task["ingest_byte_offset"], task["last_source_seq"]

    def test_metric_projection_and_cursor_commit_without_task_version_churn(self):
        self.append(self.metric(1), self.metric(2, value=None, value_status="NONFINITE"),
                    self.metric(3, value=None, value_status="UNAVAILABLE"))
        result = self.import_()
        self.assertEqual(len(result.events), 3)
        self.assertEqual(result.last_source_seq, 3)
        self.assertEqual(result.offset, self.files.path("events.jsonl").stat().st_size)
        self.assertIsNone(result.gap)
        self.assertEqual(self.repo.get_task(self.task.id).version, self.task.version)
        with self.database.read() as connection:
            points = connection.execute("SELECT value,value_status,observed_at FROM metrics ORDER BY id").fetchall()
        self.assertEqual([tuple(point) for point in points], [(0.25, "VALID", NOW), (None, "NONFINITE", NOW),
                                                              (None, "UNAVAILABLE", NOW)])
        self.assertEqual(self.import_().events, [])

    def test_incomplete_tail_waits_and_then_finishes(self):
        first, second = canonical_json(self.metric(1)), canonical_json(self.metric(2))
        self.append(first + b"\n", second[:20])
        result = self.import_()
        self.assertTrue(result.pending_tail)
        self.assertIsNone(result.gap)
        self.assertEqual(result.offset, len(first) + 1)
        self.append(second[20:] + b"\n")
        self.assertEqual(self.import_().last_source_seq, 2)
        self.assertEqual(self.counts()[1], 2)

    def test_bad_middle_line_commits_prefix_and_never_skips(self):
        first = canonical_json(self.metric(1)) + b"\n"
        self.append(first, b"{bad}\n", self.metric(2))
        result = self.import_()
        self.assertEqual((result.offset, result.last_source_seq), (len(first), 1))
        self.assertEqual(result.gap.code, "invalid_event")
        before = self.counts(), self.repo.task_record(self.task.id)
        again = self.import_()
        self.assertEqual(again.events, [])
        self.assertEqual((self.counts(), self.repo.task_record(self.task.id)), before)
        self.assertEqual(self.repo.payload(self.task.id)["ingest_gap"],
                         {"code": "invalid_event", "offset": len(first), "expected_source_seq": 2})

    def test_incomplete_final_line_is_a_gap(self):
        self.append(canonical_json(self.metric(1)))
        result = self.import_(final=True)
        self.assertEqual(result.gap.code, "incomplete_final_line")
        self.assertEqual(self.cursor(), (0, 0))

    def test_scope_version_sequence_duplicate_keys_and_limits_are_rejected(self):
        malformed = [self.event(1, attempt_nonce=str(uuid4())), self.event(1, run_id=str(uuid4())),
                     self.event(1, schema_version=2), self.event(1, schema_version=True), self.event(2),
                     b'{"schema_version":1,"schema_version":1}\n', b"x" * (MAX_JSON_BYTES + 1)]
        for value in malformed:
            with self.subTest(value=str(value)[:80]):
                self.files.path("events.jsonl").write_bytes(value if isinstance(value, bytes)
                                                            else canonical_json(value) + b"\n")
                result = self.import_()
                self.assertIsNotNone(result.gap)
                self.assertEqual(self.cursor(), (0, 0))

    def test_batches_are_bounded_and_report_backlog(self):
        self.append(*(self.metric(index) for index in range(1, 6)))
        first = self.import_(max_events=2)
        self.assertEqual(first.last_source_seq, 2)
        self.assertTrue(first.has_more)
        second = self.import_(max_events=2)
        self.assertTrue(second.has_more)
        third = self.import_(max_events=2)
        self.assertFalse(third.has_more)
        self.assertEqual(self.counts()[1], 5)

    def test_byte_budget_returns_backlog_without_skipping_a_line(self):
        self.append(self.event(1, payload={"text": "x" * 700000}), self.event(2, payload={"text": "y" * 700000}))
        first = self.import_(max_bytes=MAX_JSON_BYTES)
        self.assertEqual(first.last_source_seq, 1)
        self.assertTrue(first.has_more)
        self.assertEqual(self.import_(max_bytes=MAX_JSON_BYTES).last_source_seq, 2)

    def test_final_sequence_mismatch_larger_or_smaller_is_persisted(self):
        self.append(self.metric(1))
        for expected in (0, 2):
            with self.subTest(expected=expected):
                result = self.import_(final=True, expected_final_seq=expected)
                self.assertEqual(result.gap.code, "final_sequence_mismatch")
                self.assertEqual(result.last_source_seq, 1)
                self.assertEqual(self.repo.payload(self.task.id)["ingest_gap"]["code"], "final_sequence_mismatch")
                self.assertEqual(self.counts()[1], 1)
        self.assertIsNone(self.import_(final=True, expected_final_seq=1).gap)

    def test_final_sequence_is_checked_only_after_backlog_drains(self):
        self.append(self.metric(1), self.metric(2))
        first = self.import_(final=True, expected_final_seq=2, max_events=1)
        self.assertTrue(first.has_more)
        self.assertIsNone(first.gap)
        final = self.import_(final=True, expected_final_seq=2, max_events=1)
        self.assertFalse(final.has_more)
        self.assertIsNone(final.gap)

    def test_projection_gap_takes_precedence_over_backlog_and_final_sequence(self):
        self.append(self.metric(1), self.metric(2, aggregation="different"), self.metric(3))
        result = self.import_(final=True, expected_final_seq=3, max_events=2)
        self.assertEqual(result.gap.code, "metric_series_metadata_changed")
        self.assertFalse(result.has_more)
        self.assertEqual(result.last_source_seq, 1)

    def test_replayed_sequence_deduplicates_but_changed_payload_blocks(self):
        first = self.metric(1)
        self.append(first, first, self.metric(2))
        result = self.import_()
        self.assertEqual(len(result.events), 2)
        self.assertEqual(self.counts()[1], 2)
        self.append(self.metric(1, value=999.0))
        result = self.import_()
        self.assertEqual(result.gap.code, "source_sequence_conflict")
        self.assertEqual(result.last_source_seq, 2)
        self.assertEqual(self.counts()[1], 2)

    def test_cursor_rewind_replays_existing_rows_without_metric_duplication(self):
        self.append(self.metric(1), self.metric(2))
        first = self.import_()
        with self.database.write() as connection:
            connection.execute("UPDATE tasks SET ingest_byte_offset=0,last_source_seq=0 WHERE id=?", (self.task.id,))
        second = self.import_()
        self.assertEqual(second.events, [])
        self.assertEqual(second.offset, first.offset)
        self.assertEqual(second.last_source_seq, 2)
        self.assertEqual(self.counts()[1], 2)

    def test_crash_before_commit_rolls_back_every_projection(self):
        self.append(self.metric(1), self.metric(2))
        before = self.counts()
        def crash(stage, task_id):
            if stage == "before_commit":
                raise SimulatedCrash()
        with self.assertRaises(SimulatedCrash):
            EventImporter(self.database, fault_hook=crash).import_task(self.task.id)
        self.assertEqual(self.counts(), before)
        self.assertEqual(self.cursor(), (0, 0))
        self.assertEqual(len(self.import_().events), 2)

    def test_crash_after_commit_retries_without_duplicate_metrics(self):
        self.append(self.metric(1))
        def crash(stage, task_id):
            if stage == "after_commit":
                raise SimulatedCrash()
        with self.assertRaises(SimulatedCrash):
            EventImporter(self.database, fault_hook=crash).import_task(self.task.id)
        self.assertEqual(self.counts()[1], 1)
        self.assertEqual(self.import_().events, [])
        self.assertEqual(self.counts()[1], 1)

    def test_projection_failure_rolls_back_event_and_cursor(self):
        self.append(self.metric(1))
        before = self.counts()
        with patch.object(Repository, "insert_metric", side_effect=RuntimeError("injected SQL failure")):
            with self.assertRaises(RuntimeError):
                self.import_()
        self.assertEqual(self.counts(), before)
        self.assertEqual(self.cursor(), (0, 0))

    def test_same_series_cannot_change_metadata_between_batches(self):
        self.append(self.metric(1), self.metric(2, axis="epoch"))
        result = self.import_()
        self.assertEqual(result.last_source_seq, 1)
        self.assertEqual(result.gap.code, "metric_series_metadata_changed")
        self.assertEqual(self.counts()[1], 1)

    def test_duplicate_series_and_value_coercion_are_rejected(self):
        cases = [self.metric(1, value=None), self.metric(1, value_status="UNAVAILABLE"),
                 self.metric(1, value=True), self.metric(1, series_key="x" * 513)]
        duplicate = self.metric(1)
        duplicate["payload"]["metrics"] *= 2
        cases.append(duplicate)
        for value in cases:
            with self.subTest(value=value):
                self.files.path("events.jsonl").write_bytes(canonical_json(value) + b"\n")
                self.assertIsNotNone(self.import_().gap)
                self.assertEqual(self.cursor(), (0, 0))

    def test_source_truncation_and_replacement_are_detected(self):
        self.append(self.metric(1))
        self.import_()
        self.files.path("events.jsonl").write_bytes(b"")
        self.assertEqual(self.import_().gap.code, "source_truncated")
        self.files.path("events.jsonl").rename(self.files.path("old.jsonl"))
        self.append(self.metric(1))
        self.assertEqual(self.import_().gap.code, "source_replaced")

    def test_run_binding_requires_owned_existing_directory_and_is_immutable(self):
        directory = self.files.path("run")
        directory.mkdir()
        payload = {"pipeline_run_id": "fixture-run", "run_dir": str(directory)}
        self.append(self.event(1, "run.bound", payload))
        self.assertIsNone(self.import_().gap)
        self.assertEqual(self.repo.get_run(self.task.run_id).run_dir, str(directory))
        self.append(self.event(2, "run.bound", dict(payload, pipeline_run_id="replacement")))
        self.assertEqual(self.import_().gap.code, "run_binding_changed")

    def artifact(self, content=b"real checked bytes"):
        path = self.files.path("fixture.checkpoint")
        path.write_bytes(content)
        return {"artifact_id": str(uuid4()), "kind": "checkpoint", "logical_name": "last", "version": "1",
                "path": path.relative_to(self.database.workspace.root).as_posix(), "size_bytes": len(content),
                "sha256": hashlib.sha256(content).hexdigest(), "metadata": {"fixture": True}}

    def test_artifact_commit_checks_file_and_does_not_claim_bundle_pin(self):
        payload = self.artifact()
        self.append(self.event(1, "artifact.committed", payload))
        self.assertIsNone(self.import_().gap)
        with self.database.read() as connection:
            artifact = connection.execute("SELECT * FROM artifacts WHERE id=?", (payload["artifact_id"],)).fetchone()
        self.assertEqual((artifact["status"], artifact["pinned"]), ("COMMITTED", 0))
        self.assertEqual(artifact["sha256"], payload["sha256"])
        self.append(self.event(2, "artifact.unavailable", {"artifact_id": payload["artifact_id"],
                    "status": "MISSING", "reason": "fixture removal"}))
        self.assertIsNone(self.import_().gap)
        with self.database.read() as connection:
            self.assertEqual(connection.execute("SELECT status FROM artifacts WHERE id=?",
                                                (payload["artifact_id"],)).fetchone()[0], "MISSING")

    def test_bad_artifact_hash_preserves_valid_prefix_and_cannot_register(self):
        payload = self.artifact()
        payload["sha256"] = "0" * 64
        self.append(self.metric(1), self.event(2, "artifact.committed", payload))
        result = self.import_()
        self.assertEqual(result.last_source_seq, 1)
        self.assertEqual(result.gap.code, "artifact_hash_mismatch")
        self.assertEqual(self.counts()[1:], (1, 0))

    def test_large_artifact_is_rejected_before_hashing(self):
        payload = self.artifact()
        payload["size_bytes"] = MAX_VERIFIED_ARTIFACT_BYTES + 1
        self.append(self.event(1, "artifact.committed", payload))
        original = Path.open
        def guard(path, *arguments, **options):
            if path.name == "fixture.checkpoint":
                self.fail("Oversized artifact must not be opened for hashing")
            return original(path, *arguments, **options)
        with patch.object(Path, "open", guard):
            result = self.import_()
        self.assertEqual(result.gap.code, "artifact_verification_limit")
        self.assertEqual(self.counts()[2], 0)

    def test_committed_artifact_replay_does_not_revalidate_later_missing_file(self):
        payload = self.artifact()
        self.append(self.event(1, "artifact.committed", payload))
        first = self.import_()
        self.files.path("fixture.checkpoint").unlink()
        with self.database.write() as connection:
            connection.execute("UPDATE tasks SET ingest_byte_offset=0,last_source_seq=0 WHERE id=?", (self.task.id,))
        second = self.import_()
        self.assertIsNone(second.gap)
        self.assertEqual(second.offset, first.offset)
        self.assertEqual(second.events, [])
        self.assertEqual(self.counts()[2], 1)

    def test_artifact_hash_budget_applies_across_the_entire_batch(self):
        first = self.artifact(b"123456")
        self.files.path("fixture.checkpoint").rename(self.files.path("first.checkpoint"))
        first["path"] = self.files.path("first.checkpoint").relative_to(self.database.workspace.root).as_posix()
        second = self.artifact(b"abcdef")
        self.append(self.event(1, "artifact.committed", first), self.event(2, "artifact.committed", second))
        with patch("workbench.events.MAX_VERIFIED_ARTIFACT_BYTES", 8):
            result = self.import_()
            self.assertTrue(result.has_more)
            self.assertIsNone(result.gap)
            self.assertEqual(result.last_source_seq, 1)
            self.assertEqual(self.counts()[2], 1)
            self.assertEqual(self.import_().last_source_seq, 2)
        self.assertEqual(self.counts()[2], 2)

    def test_resolved_gap_is_cleared_with_cursor_transaction(self):
        line = canonical_json(self.metric(1))
        self.append(line)
        self.assertEqual(self.import_(final=True).gap.code, "incomplete_final_line")
        self.append(b"\n")
        self.assertIsNone(self.import_().gap)
        self.assertNotIn("ingest_gap", self.repo.payload(self.task.id))

    def test_metric_sql_integer_overflow_blocks_before_transaction_insertion(self):
        self.append(self.metric(1, axis_value=2**64))
        self.assertEqual(self.import_().gap.code, "invalid_event")
        self.assertEqual(self.counts()[1], 0)

    def test_import_preserves_control_payload_written_after_file_read(self):
        self.append(self.metric(1))
        original = self.importer._commit
        def concurrent_control(snapshot, *arguments):
            with self.database.write() as connection:
                row = connection.execute("SELECT payload_json FROM tasks WHERE id=?", (self.task.id,)).fetchone()
                payload = json.loads(row[0])
                payload["control_fixture"] = {"stop": "retained"}
                connection.execute("UPDATE tasks SET payload_json=? WHERE id=?",
                                   (canonical_json(payload).decode(), self.task.id))
            return original(snapshot, *arguments)
        self.importer._commit = concurrent_control
        self.import_()
        self.assertEqual(self.repo.payload(self.task.id)["control_fixture"], {"stop": "retained"})

    def test_unavailable_cannot_change_another_tasks_artifact(self):
        payload = self.artifact()
        self.append(self.event(1, "artifact.committed", payload))
        self.import_()
        with self.database.write() as connection:
            connection.execute("UPDATE artifacts SET task_id=NULL WHERE id=?", (payload["artifact_id"],))
        self.append(self.event(2, "artifact.unavailable", {"artifact_id": payload["artifact_id"],
                    "status": "CORRUPT", "reason": "not owned"}))
        self.assertEqual(self.import_().gap.code, "artifact_not_owned")

    def test_concurrent_importer_stale_cursor_cannot_advance_or_rewind(self):
        self.append(self.metric(1), self.metric(2))
        paused, release = threading.Event(), threading.Event()
        old = EventImporter(self.database)
        original = old._commit
        def pause(snapshot, *arguments):
            paused.set()
            self.assertTrue(release.wait(10))
            return original(snapshot, *arguments)
        old._commit = pause
        with ThreadPoolExecutor(max_workers=1) as pool:
            future = pool.submit(old.import_task, self.task.id, max_events=1)
            self.assertTrue(paused.wait(10))
            fresh = self.import_()
            release.set()
            with self.assertRaises(Conflict):
                future.result(timeout=10)
        self.assertEqual(self.cursor(), (fresh.offset, 2))
        self.assertEqual(self.counts()[1], 2)


if __name__ == "__main__":
    unittest.main()
