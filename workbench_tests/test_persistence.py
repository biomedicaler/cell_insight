"""P1-02 repository transactions with temporary SQLite and fictional identities.

No Worker, training, model imports, process inspection or artifact publication.
Identity and exit fixtures test consistency only; OS verification is later work.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import sqlite3
import sys
import tempfile
import threading
import unittest
from unittest.mock import patch
from uuid import uuid4

from pydantic import ValidationError

from workbench.contracts import IdentityFile, ResourceRequest, TaskState
from workbench.db import Database, DEFAULT_EXPERIMENT_ID
from workbench.paths import PathPolicyError
from workbench.repository import (
    ArtifactRecord, Conflict, IdempotencyConflict, MetricRecord, NotFound,
    ReleaseEvidence, Repository, RepositoryError, ResourceBusy,
    TrainSubmission, VersionConflict,
)


NOW = "2026-12-11T00:00:00Z"
DIGEST = "a" * 64
GPU = "00000000-0000-4000-8000-000000000002"


class PersistenceTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(prefix="cellinsight repository ")
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name).resolve() / "工作区 with spaces"
        self.database = Database(self.root)
        self.database.initialize()
        self.repo = Repository(self.database)

    def submission(self, **overrides):
        values = dict(model_name="fake_model", pipeline_type="fake_pipeline",
                      input_config={"train": {"epochs": 2, "batch_size": 1}},
                      resolved_config={"train": {"epochs": 2, "batch_size": 1}},
                      resource=ResourceRequest(requires_gpu=True, gpu_uuid=GPU))
        values.update(overrides)
        return TrainSubmission(**values)

    def create(self, **overrides):
        return self.repo.create_train(self.submission(**overrides), idempotency_key=str(uuid4()))

    def move(self, task, target, **extra):
        return self.repo.transition(task.id, expected_state=task.state,
                                    expected_version=task.version, expected_nonce=task.attempt_nonce,
                                    target=target, reason="test fixture transition", **extra)

    def queued(self):
        task = self.create().task
        task = self.move(task, TaskState.PREFLIGHT)
        return self.move(task, TaskState.QUEUED)

    def reserved(self):
        task = self.queued()
        return self.repo.reserve(task.id, expected_version=task.version,
                                 attempt_nonce=str(uuid4()), launch_digest=DIGEST)

    def identity(self, task, **overrides):
        values = dict(schema_version=1, task_id=task.id, run_id=task.run_id,
                      attempt_nonce=task.attempt_nonce, pid=424242,
                      process_create_time="134000000000000001", executable=str(Path(sys.executable).resolve()),
                      cwd=str(self.root), launch_digest=DIGEST, created_at=NOW)
        values.update(overrides)
        return IdentityFile(**values)

    def ready(self):
        task = self.reserved()
        identity = self.identity(task)
        return self.repo.record_identity(task.id, expected_version=task.version, identity=identity), identity

    def never_spawned(self, task):
        return ReleaseEvidence(attempt_nonce=task.attempt_nonce, kind="never_spawned",
                               checked_at=NOW, reason="fake launch rejected before process creation")

    def exited(self, identity, **overrides):
        values = dict(attempt_nonce=identity.attempt_nonce, kind="exited", checked_at=NOW,
                      reason="fictional root and owned tree exit fixture", pid=identity.pid,
                      process_create_time=identity.process_create_time, root_exited=True, children_exited=True)
        values.update(overrides)
        return ReleaseEvidence(**values)

    def counts(self):
        with self.database.read() as connection:
            return tuple(connection.execute("SELECT COUNT(*) FROM " + table).fetchone()[0]
                         for table in ("runs", "tasks", "task_events", "metrics", "artifacts"))

    def row(self, table, record_id):
        with self.database.read() as connection:
            return dict(connection.execute("SELECT * FROM " + table + " WHERE id=?", (record_id,)).fetchone())

    def artifact(self, source=None, **overrides):
        values = dict(run_id=source.run.id if source else None, task_id=source.task.id if source else None,
                      kind="checkpoint", logical_name="last", version="1", path=f"artifacts/{uuid4()}/last.pt",
                      sha256=DIGEST, status="COMMITTED", pinned=True, committed_at=NOW)
        values.update(overrides)
        artifact = ArtifactRecord(**values)
        self.repo.register_artifact(artifact)
        return artifact

    def metric_event(self, connection, task, *, event_type="metric.batch"):
        cursor = connection.execute(
            "INSERT INTO task_events(task_id,producer_id,source_seq,type,payload_json,created_at) VALUES (?,?,?,?,?,?)",
            (task.id, str(uuid4()), 1, event_type, "{}", NOW))
        return cursor.lastrowid

    def metric(self, run_id, event_id, **overrides):
        values = dict(run_id=run_id, event_id=event_id, series_key="loss/train/epoch",
                      name="loss", split="train", axis="epoch", aggregation="mean", axis_value=1,
                      epoch=1, value=0.25, value_status="VALID", observed_at=NOW)
        values.update(overrides)
        return MetricRecord(**values)

    def test_creation_persists_one_run_task_and_event_with_snapshot(self):
        submission = self.submission()
        created = self.repo.create_train(submission, idempotency_key="initial")
        submission.input_config["train"]["epochs"] = 99
        self.assertFalse(created.replayed)
        self.assertEqual(created.task.run_id, created.run.id)
        self.assertEqual(created.run.experiment_id, DEFAULT_EXPERIMENT_ID)
        self.assertEqual(self.repo.get_run(created.run.id).input_config["train"]["epochs"], 2)
        events = self.repo.list_events(created.task.id)
        self.assertEqual(len(events), 1)
        self.assertEqual(events[0].payload, {"from": None, "to": "CREATED"})
        self.assertEqual(self.counts(), (1, 1, 1, 0, 0))

    def test_idempotency_canonical_replay_and_changed_request_conflict(self):
        original = self.repo.create_train(self.submission(), idempotency_key="same-request")
        reordered = self.submission(input_config={"train": {"batch_size": 1, "epochs": 2}})
        replay = self.repo.create_train(reordered, idempotency_key="same-request")
        self.assertTrue(replay.replayed)
        self.assertEqual(replay.task, original.task)
        self.assertEqual(replay.run, original.run)
        with self.assertRaises(IdempotencyConflict):
            self.repo.create_train(self.submission(priority=1), idempotency_key="same-request")
        with self.assertRaises(IdempotencyConflict):
            self.repo.create_asset_prepare({}, resource=ResourceRequest(), idempotency_key="same-request")
        self.assertEqual(self.counts(), (1, 1, 1, 0, 0))

    def test_simultaneous_idempotent_creation_has_one_winner_and_no_orphan_run(self):
        barrier = threading.Barrier(4)

        def submit():
            repository = Repository(Database(self.root))
            barrier.wait(timeout=10)
            return repository.create_train(self.submission(), idempotency_key="concurrent")

        with ThreadPoolExecutor(max_workers=4) as pool:
            results = [future.result(timeout=20) for future in [pool.submit(submit) for _ in range(4)]]
        self.assertEqual(sum(not result.replayed for result in results), 1)
        self.assertEqual(len({result.task.id for result in results}), 1)
        self.assertEqual(len({result.run.id for result in results}), 1)
        self.assertEqual(self.counts(), (1, 1, 1, 0, 0))

    def test_simultaneous_changed_idempotent_requests_conflict_without_orphans(self):
        barrier = threading.Barrier(2)

        def submit(priority):
            repository = Repository(Database(self.root))
            barrier.wait(timeout=10)
            try:
                return repository.create_train(self.submission(priority=priority), idempotency_key="race")
            except IdempotencyConflict as error:
                return error

        with ThreadPoolExecutor(max_workers=2) as pool:
            results = [future.result(timeout=20) for future in [pool.submit(submit, value) for value in (0, 1)]]
        self.assertEqual(sum(isinstance(result, IdempotencyConflict) for result in results), 1)
        self.assertEqual(self.counts(), (1, 1, 1, 0, 0))

    def test_asset_prepare_has_no_run(self):
        created = self.repo.create_asset_prepare({"asset": "fake"}, resource=ResourceRequest(), idempotency_key="asset")
        self.assertIsNone(created.run)
        self.assertIsNone(created.task.run_id)
        self.assertEqual(self.counts(), (0, 1, 1, 0, 0))

    def test_late_creation_event_failure_rolls_back_run_task_and_event(self):
        original_event = self.repo._event

        def fail_after_insert(*args):
            original_event(*args)
            raise RuntimeError("injected failure after event insertion")

        with patch.object(self.repo, "_event", side_effect=fail_after_insert):
            with self.assertRaisesRegex(RuntimeError, "after event insertion"):
                self.repo.create_train(self.submission(), idempotency_key="rollback")
        self.assertEqual(self.counts(), (0, 0, 0, 0, 0))
        retry = self.repo.create_train(self.submission(), idempotency_key="rollback")
        self.assertFalse(retry.replayed)

    def test_late_transition_event_failure_rolls_back_task_run_and_event(self):
        created = self.create()
        task_before, run_before = self.row("tasks", created.task.id), self.row("runs", created.run.id)
        original_event = self.repo._event

        def fail_after_insert(*args):
            original_event(*args)
            raise RuntimeError("injected late transaction failure")

        with patch.object(self.repo, "_event", side_effect=fail_after_insert):
            with self.assertRaisesRegex(RuntimeError, "late transaction"):
                self.move(created.task, TaskState.PREFLIGHT)
        self.assertEqual(self.row("tasks", created.task.id), task_before)
        self.assertEqual(self.row("runs", created.run.id), run_before)
        self.assertEqual(len(self.repo.list_events(created.task.id)), 1)

    def test_same_version_concurrent_transition_has_exactly_one_winner(self):
        task = self.create().task
        barrier = threading.Barrier(2)

        def change(target):
            repository = Repository(Database(self.root))
            barrier.wait(timeout=10)
            try:
                return repository.transition(task.id, expected_state=task.state, expected_version=task.version,
                                             target=target, reason="concurrent state claim")
            except VersionConflict as error:
                return error

        with ThreadPoolExecutor(max_workers=2) as pool:
            results = [future.result(timeout=20) for future in
                       [pool.submit(change, target) for target in (TaskState.PREFLIGHT, TaskState.CANCELLED)]]
        self.assertEqual(sum(isinstance(result, VersionConflict) for result in results), 1)
        winner = next(result for result in results if not isinstance(result, VersionConflict))
        self.assertEqual(self.repo.get_task(task.id), winner)
        self.assertEqual(winner.version, task.version + 1)
        self.assertEqual(self.repo.get_run(task.run_id).status, winner.state)
        self.assertEqual(len(self.repo.list_events(task.id)), 2)

    def test_gpu_reservation_survives_terminal_state_until_explicit_release(self):
        owner, contender = self.reserved(), self.queued()
        evidence = self.never_spawned(owner)
        with self.assertRaises(Conflict):
            self.move(owner, TaskState.CANCELLED)
        owner = self.move(owner, TaskState.CANCELLED, exit_evidence=evidence)
        self.assertEqual(owner.reserved_resource, "gpu:" + GPU)
        self.assertEqual(self.repo.get_run(owner.run_id).status, TaskState.CANCELLED)
        with self.assertRaises(ResourceBusy):
            self.repo.reserve(contender.id, expected_version=contender.version,
                              attempt_nonce=str(uuid4()), launch_digest=DIGEST)
        owner = self.repo.release_resource(owner.id, expected_version=owner.version, evidence=evidence)
        self.assertIsNone(owner.reserved_resource)
        contender = self.repo.reserve(contender.id, expected_version=contender.version,
                                      attempt_nonce=str(uuid4()), launch_digest=DIGEST)
        self.assertEqual(contender.reserved_resource, "gpu:" + GPU)

    def test_concurrent_gpu_reservation_has_one_owner_and_cpu_resource_is_independent(self):
        candidates = [self.queued(), self.queued()]
        before_rows = {task.id: self.row("tasks", task.id) for task in candidates}
        before_events = {task.id: self.repo.list_events(task.id) for task in candidates}
        barrier = threading.Barrier(2)

        def reserve(task):
            repository = Repository(Database(self.root))
            barrier.wait(timeout=10)
            try:
                return task.id, repository.reserve(task.id, expected_version=task.version,
                                                   attempt_nonce=str(uuid4()), launch_digest=DIGEST)
            except ResourceBusy as error:
                return task.id, error

        with ThreadPoolExecutor(max_workers=2) as pool:
            futures = [pool.submit(reserve, task) for task in candidates]
            results = [future.result(timeout=20) for future in futures]
        self.assertEqual(sum(isinstance(result, ResourceBusy) for _, result in results), 1)
        owner_id, owner = next((task_id, result) for task_id, result in results
                               if not isinstance(result, ResourceBusy))
        loser_id = next(task_id for task_id, result in results if isinstance(result, ResourceBusy))
        self.assertEqual(owner.reserved_resource, "gpu:" + GPU)
        self.assertIsNotNone(owner.attempt_nonce)
        self.assertEqual(owner.version, before_rows[owner_id]["version"] + 1)
        self.assertEqual(len(self.repo.list_events(owner_id)), len(before_events[owner_id]) + 1)
        self.assertEqual(self.row("tasks", loser_id), before_rows[loser_id])
        self.assertIsNone(self.repo.get_task(loser_id).attempt_nonce)
        self.assertEqual(self.repo.list_events(loser_id), before_events[loser_id])

        cpu_candidates = []
        for _ in range(2):
            task = self.create(resource=ResourceRequest()).task
            cpu_candidates.append(self.move(self.move(task, TaskState.PREFLIGHT), TaskState.QUEUED))
        cpu_owner, cpu_loser = cpu_candidates
        cpu_owner = self.repo.reserve(cpu_owner.id, expected_version=cpu_owner.version,
                                      attempt_nonce=str(uuid4()), launch_digest=DIGEST)
        self.assertEqual(cpu_owner.reserved_resource, "cpu:heavy")
        self.assertEqual(self.repo.get_task(owner_id), owner)
        cpu_loser_before = self.row("tasks", cpu_loser.id)
        cpu_events_before = self.repo.list_events(cpu_loser.id)
        with self.assertRaises(ResourceBusy):
            self.repo.reserve(cpu_loser.id, expected_version=cpu_loser.version,
                              attempt_nonce=str(uuid4()), launch_digest=DIGEST)
        self.assertEqual(self.row("tasks", cpu_loser.id), cpu_loser_before)
        self.assertEqual(self.repo.list_events(cpu_loser.id), cpu_events_before)

    def test_running_requires_reserved_and_bound_identity(self):
        task = self.queued()
        with self.assertRaises(Conflict):
            self.move(task, TaskState.RUNNING)
        task = self.repo.reserve(task.id, expected_version=task.version, attempt_nonce=str(uuid4()), launch_digest=DIGEST)
        with self.assertRaises(Conflict):
            self.move(task, TaskState.RUNNING)
        self.assertEqual(self.repo.get_task(task.id), task)

    def test_identity_matches_task_run_nonce_digest_and_can_only_be_bound_once(self):
        task = self.reserved()
        for changes in ({"task_id": str(uuid4())}, {"run_id": str(uuid4())},
                        {"attempt_nonce": str(uuid4())}, {"launch_digest": "b" * 64}):
            with self.subTest(changes=changes), self.assertRaises(Conflict):
                self.repo.record_identity(task.id, expected_version=task.version, identity=self.identity(task, **changes))
        self.assertEqual(self.repo.get_task(task.id), task)
        identity = self.identity(task)
        task = self.repo.record_identity(task.id, expected_version=task.version, identity=identity)
        row = self.row("tasks", task.id)
        self.assertEqual(row["worker_pid"], identity.pid)
        self.assertEqual(row["process_create_time"], identity.process_create_time)
        self.assertEqual(json.loads(row["worker_identity_json"]), identity.model_dump(mode="json"))
        with self.assertRaises(Conflict):
            self.repo.record_identity(task.id, expected_version=task.version, identity=identity)

    def test_finalization_and_release_require_matching_process_and_attempt(self):
        task, identity = self.ready()
        task = self.move(task, TaskState.RUNNING)
        with self.assertRaises(Conflict):
            self.move(task, TaskState.FINALIZING)
        for changes in ({"attempt_nonce": str(uuid4())}, {"pid": identity.pid + 1},
                        {"process_create_time": "134000000000000002"}):
            evidence = self.exited(identity, **changes)
            with self.subTest(changes=changes):
                with self.assertRaises(Conflict):
                    self.move(task, TaskState.FINALIZING, exit_evidence=evidence)
                with self.assertRaises(Conflict):
                    self.repo.release_resource(task.id, expected_version=task.version, evidence=evidence)
        task = self.move(task, TaskState.FINALIZING, exit_evidence=self.exited(identity))
        task = self.move(task, TaskState.COMPLETED)
        self.assertIsNotNone(task.reserved_resource)
        task = self.repo.release_resource(task.id, expected_version=task.version, evidence=self.exited(identity))
        self.assertIsNone(task.reserved_resource)
        self.assertEqual(task.attempt_nonce, identity.attempt_nonce)
        self.assertEqual(self.repo.get_run(task.run_id).status, TaskState.COMPLETED)

    def test_ready_worker_can_cancel_before_running_only_after_matching_tree_exit(self):
        task, identity = self.ready()
        for evidence in (None, self.never_spawned(task), self.exited(identity, pid=identity.pid + 1)):
            with self.subTest(evidence=evidence), self.assertRaises(Conflict):
                self.move(task, TaskState.CANCELLED, exit_evidence=evidence)
        cancelled = self.move(task, TaskState.CANCELLED, exit_evidence=self.exited(identity))
        self.assertIsNone(cancelled.started_at)
        self.assertIsNotNone(cancelled.finished_at)
        self.assertIsNotNone(cancelled.reserved_resource)
        self.assertEqual(self.repo.get_run(task.run_id).status, TaskState.CANCELLED)

    def test_old_attempt_cannot_release_a_new_reservation(self):
        task = self.reserved()
        obsolete = self.never_spawned(task)
        task = self.repo.release_resource(task.id, expected_version=task.version, evidence=obsolete)
        self.assertIsNone(task.attempt_nonce)
        task = self.repo.reserve(task.id, expected_version=task.version, attempt_nonce=str(uuid4()), launch_digest=DIGEST)
        with self.assertRaises(Conflict):
            self.repo.release_resource(task.id, expected_version=task.version, evidence=obsolete)
        with self.assertRaises(Conflict):
            self.move(task, TaskState.FAILED, exit_evidence=obsolete)
        self.assertEqual(self.repo.get_task(task.id), task)

    def test_released_attempt_nonce_cannot_be_reused_for_same_or_another_task(self):
        task = self.reserved()
        old_nonce = task.attempt_nonce
        task = self.repo.release_resource(task.id, expected_version=task.version, evidence=self.never_spawned(task))
        other = self.queued()
        before = self.counts()
        for candidate in (task, other):
            with self.subTest(task_id=candidate.id), self.assertRaises(Conflict):
                self.repo.reserve(candidate.id, expected_version=candidate.version,
                                  attempt_nonce=old_nonce, launch_digest=DIGEST)
            self.assertEqual(self.repo.get_task(candidate.id), candidate)
        self.assertEqual(self.counts(), before)

    def test_never_spawned_cannot_override_identity_or_ingested_evidence(self):
        task, _ = self.ready()
        with self.assertRaises(Conflict):
            self.repo.release_resource(task.id, expected_version=task.version, evidence=self.never_spawned(task))
        # Use another resource to isolate cursor evidence without pretending a Worker ran.
        second = self.create(resource=ResourceRequest()).task
        second = self.move(self.move(second, TaskState.PREFLIGHT), TaskState.QUEUED)
        second = self.repo.reserve(second.id, expected_version=second.version, attempt_nonce=str(uuid4()), launch_digest=DIGEST)
        with self.database.write() as connection:
            connection.execute("UPDATE tasks SET last_source_seq=1,ingest_byte_offset=10 WHERE id=?", (second.id,))
        with self.assertRaises(Conflict):
            self.repo.release_resource(second.id, expected_version=second.version, evidence=self.never_spawned(second))
        with self.assertRaises(Conflict):
            self.move(second, TaskState.FAILED, exit_evidence=self.never_spawned(second))

    def test_exit_evidence_requires_root_and_children_confirmation(self):
        task = self.reserved()
        identity = self.identity(task)
        for changes in ({"root_exited": False}, {"children_exited": False}, {"pid": None}, {"process_create_time": None}):
            with self.subTest(changes=changes), self.assertRaises(ValidationError):
                self.exited(identity, **changes)

    def test_resume_creates_new_run_from_committed_pinned_checkpoint_and_protects_foreign_keys(self):
        source = self.create()
        artifact = self.artifact(source)
        resumed = self.create(parent_run_id=source.run.id, resume_artifact_id=artifact.id)
        self.assertNotEqual(resumed.run.id, source.run.id)
        self.assertNotEqual(resumed.task.id, source.task.id)
        self.assertEqual(resumed.run.parent_run_id, source.run.id)
        self.assertEqual(resumed.run.resume_artifact_id, artifact.id)
        self.assertEqual(self.repo.get_run(source.run.id), source.run)
        for table, record_id in (("artifacts", artifact.id), ("runs", source.run.id),
                                 ("tasks", source.task.id), ("experiments", DEFAULT_EXPERIMENT_ID)):
            with self.subTest(table=table), self.assertRaises(sqlite3.IntegrityError):
                with self.database.write() as connection:
                    connection.execute("DELETE FROM " + table + " WHERE id=?", (record_id,))
        with self.database.read() as connection:
            self.assertEqual(connection.execute("PRAGMA foreign_key_check").fetchall(), [])

    def test_invalid_resume_metadata_or_parent_cannot_create_orphan_records(self):
        source, other = self.create(), self.create()
        records = [
            (str(uuid4()), source.run.id),
            (self.artifact(source, pinned=False).id, source.run.id),
            (self.artifact(source, status="WRITING", committed_at=None, sha256=None).id, source.run.id),
            (self.artifact(source, kind="prediction").id, source.run.id),
            (self.artifact(source).id, other.run.id),
        ]
        before = self.counts()
        for artifact_id, parent_id in records:
            with self.subTest(artifact_id=artifact_id), self.assertRaises(Conflict):
                self.create(parent_run_id=parent_id, resume_artifact_id=artifact_id)
            self.assertEqual(self.counts(), before)

    def test_external_resume_requires_explicit_provenance(self):
        for metadata in ({}, {"source_kind": "external"}, {"source_kind": "external", "source_ref": "  "},
                         {"source_kind": "local", "source_ref": "fixture.pt"}):
            artifact = self.artifact(metadata=metadata)
            with self.subTest(metadata=metadata), self.assertRaises(Conflict):
                self.create(resume_artifact_id=artifact.id)
        artifact = self.artifact(metadata={"source_kind": "external", "source_ref": "test fixture checkpoint"})
        resumed = self.create(resume_artifact_id=artifact.id)
        self.assertIsNone(resumed.run.parent_run_id)
        self.assertEqual(resumed.run.resume_artifact_id, artifact.id)

    def test_artifact_rejects_mismatched_task_run(self):
        first, second = self.create(), self.create()
        with self.assertRaises(Conflict):
            self.artifact(first, run_id=second.run.id)
        self.assertEqual(self.counts()[-1], 0)

    def test_artifact_path_aliases_cannot_duplicate_same_version(self):
        source = self.create()
        artifact = self.artifact(source, path="artifacts/CaseName/last.pt")
        stored = self.row("artifacts", artifact.id)["path"]
        self.assertEqual(stored, os.path.normcase("artifacts/CaseName/last.pt").replace("\\", "/"))
        with self.assertRaises(PathPolicyError):
            self.artifact(source, path="artifacts/CaseName/./last.pt")
        aliases = ["artifacts/CaseName/last.pt"]
        if os.name == "nt":
            aliases.extend(["ARTIFACTS/CASENAME/LAST.PT", r"artifacts\CaseName\last.pt"])
        for alias in aliases:
            with self.subTest(alias=alias), self.assertRaises(sqlite3.IntegrityError):
                self.artifact(source, path=alias)
        self.assertEqual(self.counts()[-1], 1)

    def test_metric_event_metric_and_cursor_share_a_transaction(self):
        task = self.create().task
        with self.database.write() as connection:
            event_id = self.metric_event(connection, task)
            self.repo.insert_metric(connection, self.metric(task.run_id, event_id))
            connection.execute("UPDATE tasks SET last_source_seq=1,ingest_byte_offset=100 WHERE id=?", (task.id,))
        with self.database.read() as connection:
            metric = dict(connection.execute("SELECT * FROM metrics").fetchone())
        self.assertEqual((metric["run_id"], metric["event_id"], metric["value"]), (task.run_id, event_id, 0.25))
        self.assertEqual(self.row("tasks", task.id)["ingest_byte_offset"], 100)

    def test_cross_run_metric_rejection_rolls_back_event_and_cursor(self):
        first, second = self.create().task, self.create().task
        before = self.counts()
        with self.assertRaises(Conflict):
            with self.database.write() as connection:
                event_id = self.metric_event(connection, first)
                connection.execute("UPDATE tasks SET last_source_seq=1,ingest_byte_offset=100 WHERE id=?", (first.id,))
                self.repo.insert_metric(connection, self.metric(second.run_id, event_id))
        self.assertEqual(self.counts(), before)
        self.assertEqual(self.row("tasks", first.id)["ingest_byte_offset"], 0)

    def test_metric_requires_metric_event_same_run_and_active_transaction(self):
        task = self.create().task
        event_id = self.repo.list_events(task.id)[0].event_id
        for invalid_event in (event_id, event_id + 9999):
            with self.subTest(event_id=invalid_event), self.assertRaises(Conflict):
                with self.database.write() as connection:
                    self.repo.insert_metric(connection, self.metric(task.run_id, invalid_event))
        with self.database.read() as connection:
            with self.assertRaises(RepositoryError):
                self.repo.insert_metric(connection, self.metric(task.run_id, event_id))
        self.assertEqual(self.counts()[3], 0)

    def test_duplicate_metric_series_rolls_back_whole_import_batch(self):
        task = self.create().task
        before = self.counts()
        with self.assertRaises(sqlite3.IntegrityError):
            with self.database.write() as connection:
                event_id = self.metric_event(connection, task)
                metric = self.metric(task.run_id, event_id)
                self.repo.insert_metric(connection, metric)
                self.repo.insert_metric(connection, metric)
        self.assertEqual(self.counts(), before)

    def test_event_pagination_is_ordered_exclusive_task_scoped_and_bounded(self):
        first, second = self.create().task, self.create().task
        first = self.move(first, TaskState.PREFLIGHT)
        second = self.move(second, TaskState.PREFLIGHT)
        first = self.move(first, TaskState.QUEUED)
        first = self.move(first, TaskState.CANCELLED)
        events, cursor = [], 0
        while True:
            page = self.repo.list_events(first.id, after_id=cursor, limit=2)
            if not page:
                break
            self.assertLessEqual(len(page), 2)
            self.assertTrue(all(event.event_id > cursor for event in page))
            events.extend(page)
            cursor = page[-1].event_id
        self.assertEqual(events, self.repo.list_events(first.id))
        self.assertEqual(len(events), 4)
        self.assertEqual([event.event_id for event in events], sorted({event.event_id for event in events}))
        self.assertTrue(all(event.task_id == first.id and event.run_id == first.run_id for event in events))
        self.assertTrue(set(event.event_id for event in events).isdisjoint(
            event.event_id for event in self.repo.list_events(second.id)))
        for limit in (0, 1001, True, 1.5):
            with self.subTest(limit=limit), self.assertRaises(ValueError):
                self.repo.list_events(first.id, limit=limit)
        for after_id in (-1, True, 1.5):
            with self.subTest(after_id=after_id), self.assertRaises(ValueError):
                self.repo.list_events(first.id, after_id=after_id)
        with self.assertRaises(NotFound):
            self.repo.list_events(str(uuid4()))


if __name__ == "__main__":
    unittest.main()
