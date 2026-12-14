"""Worker file boundary tests only: no process launch, models or SQLite."""
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import sys
import tempfile
import threading
import unittest
from unittest.mock import patch
from uuid import uuid4

from workbench.contracts import (ControlAck, ControlFile, HeartbeatFile, IdentityFile,
                                LaunchFile, ResultFile, ResourceRequest, WorkerEvent)
from workbench.paths import PathPolicyError
from workbench.worker_io import (AttemptFiles, EventWriter, ProtocolIOError, canonical_json,
                                 config_digest, launch_digest, MAX_JSON_BYTES)

NOW = "2026-12-11T00:00:00Z"


class WorkerIOTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(prefix="cellinsight worker io ")
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name).resolve() / "工作区 with spaces"
        self.task_id, self.nonce, self.run_id = str(uuid4()), str(uuid4()), str(uuid4())
        self.files = AttemptFiles(self.root, self.task_id, self.nonce)
        self.submission = {"resolved_config": {"epochs": 2, "batch_size": 1}, "opaque": {"model": "fixture"}}
        self.launch = self.spec()
        self.files.prepare(self.launch, self.submission)

    def scope(self):
        return dict(schema_version=1, task_id=self.task_id, run_id=self.run_id, attempt_nonce=self.nonce)

    def spec(self, **changes):
        values = dict(self.scope(), kind="train", created_at=NOW,
                      executable=str(Path(sys.executable).resolve()), cwd=str(Path.cwd().resolve()),
                      task_dir=str(self.files.directory), submission_path=str(self.files.path("submission.json")),
                      resource=ResourceRequest().model_dump(mode="json"),
                      config_digest=config_digest(self.submission["resolved_config"]), launch_digest="0" * 64)
        values.update(changes)
        values["launch_digest"] = launch_digest(values)
        return LaunchFile(**values)

    def identity(self, **changes):
        values = dict(self.scope(), pid=424242, process_create_time="134000000000000001",
                      executable=self.launch.executable, cwd=self.launch.cwd,
                      launch_digest=self.launch.launch_digest, created_at=NOW)
        values.update(changes)
        return IdentityFile(**values)

    def control(self, **changes):
        values = dict(self.scope(), request_id=str(uuid4()), action="start", requested_at=NOW)
        values.update(changes)
        return ControlFile(**values)

    def heartbeat(self, sequence=1):
        return HeartbeatFile(**self.scope(), pid=424242, heartbeat_seq=sequence,
                             last_source_seq=0, timestamp=NOW, phase="initializing")

    def result(self, **changes):
        values = dict(self.scope(), outcome="failed", finished_at=NOW, cleanup_complete=True,
                      final_source_seq=0, completion_reason="test fixture")
        values.update(changes)
        return ResultFile(**values)

    def write_raw(self, relative, data):
        destination = self.files.path(relative)
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(data)

    def test_constructor_is_read_only_and_prepare_is_exclusive(self):
        absent = self.root / "absent"
        fresh = AttemptFiles(absent, str(uuid4()), str(uuid4()))
        self.assertFalse(absent.exists())
        self.assertIn("tasks", fresh.directory.parts)
        before = self.files.path("launch.json").read_bytes()
        with self.assertRaises(FileExistsError):
            self.files.prepare(self.launch, self.submission)
        self.assertEqual(self.files.path("launch.json").read_bytes(), before)

    @unittest.skipUnless(os.name == 'nt', 'Actual Windows long-path IO required')
    def test_long_control_ack_roundtrip_preserves_plain_paths_and_immutable_publication(self):
        import shutil
        parent = Path(self.temporary.name).resolve()
        deep = parent / ('深层工作区 ' + 'x' * max(1, 140 - len(str(parent)) - 9))
        self.assertTrue(deep.resolve().is_relative_to(parent))
        def cleanup():
            checked = deep.resolve()
            self.assertTrue(checked.is_relative_to(parent))
            if checked.exists():
                shutil.rmtree('\\\\?\\' + str(checked))
        self.addCleanup(cleanup)
        self.root = deep
        self.files = AttemptFiles(deep, self.task_id, self.nonce)
        self.launch = self.spec()
        self.files.prepare(self.launch, self.submission)
        request = self.control()
        destination = self.files.write_control(request)
        self.assertGreaterEqual(len(str(destination)), 260)
        self.assertFalse(str(destination).startswith('\\\\?\\'))
        self.assertEqual(self.files.read_controls(), [request])
        self.files.write_control(request)
        with self.assertRaises(FileExistsError):
            self.files.write_control(request.model_copy(update={'requested_at': '2026-12-11T00:00:01Z'}))
        ack = ControlAck(**self.scope(), request_id=request.request_id, action='start', stage='applied', timestamp=NOW)
        self.files.write_ack(ack)
        self.assertEqual(self.files.read_model(f'ack/{request.request_id}.applied.json', ControlAck), ack)
        self.assertEqual(self.files.load_launch(), self.launch)

    def test_launch_submission_roundtrip_and_canonical_digests(self):
        self.assertEqual(self.files.load_launch(), self.launch)
        self.assertEqual(self.files.read_submission(self.launch), self.submission)
        self.assertEqual(config_digest({"b": 1, "a": 2}), config_digest({"a": 2, "b": 1}))
        self.assertEqual(launch_digest(self.launch), self.launch.launch_digest)
        changed = dict(self.submission, opaque={"extra": "not configuration"})
        self.assertEqual(config_digest(changed["resolved_config"]), self.launch.config_digest)

    def test_config_digest_is_resolved_configuration_not_entire_submission(self):
        changed = dict(self.submission, resolved_config={"epochs": 999})
        self.write_raw("submission.json", canonical_json(changed))
        with self.assertRaises(ProtocolIOError):
            self.files.read_submission(self.launch)
        self.write_raw("submission.json", canonical_json({"config": {"epochs": 2}}))
        with self.assertRaises(ProtocolIOError):
            self.files.read_submission(self.launch)

    def test_launch_tampering_and_wrong_directory_are_rejected(self):
        value = self.launch.model_dump(mode="json")
        value["cwd"] = str(self.root)
        self.write_raw("launch.json", canonical_json(value))
        with self.assertRaises(ProtocolIOError):
            self.files.load_launch()
        value["launch_digest"] = launch_digest(value)
        value["task_dir"] = str(self.root)
        value["launch_digest"] = launch_digest(value)
        self.write_raw("launch.json", canonical_json(value))
        with self.assertRaises(ProtocolIOError):
            self.files.load_launch()

    def test_missing_is_distinct_from_malformed_and_unsupported_version(self):
        self.assertIsNone(self.files.read_model("heartbeat.json", HeartbeatFile, missing_ok=True))
        with self.assertRaises(ProtocolIOError):
            self.files.read_model("heartbeat.json", HeartbeatFile)
        for encoded in (b'{"schema_version":1,"schema_version":2}', b'{"x":NaN}', b'[]', b'{', b'\xff'):
            with self.subTest(encoded=encoded):
                self.write_raw("heartbeat.json", encoded)
                with self.assertRaises(ProtocolIOError):
                    self.files.read_model("heartbeat.json", HeartbeatFile, missing_ok=True)
        value = self.heartbeat().model_dump(mode="json")
        for version in (None, 2, True):
            changed = dict(value)
            if version is None:
                changed.pop("schema_version")
            else:
                changed["schema_version"] = version
            self.write_raw("heartbeat.json", canonical_json(changed))
            with self.assertRaises(ProtocolIOError):
                self.files.read_model("heartbeat.json", HeartbeatFile)

    def test_protocol_size_and_nonfinite_nested_values_are_rejected(self):
        self.write_raw("heartbeat.json", b" " * (MAX_JSON_BYTES + 1))
        with self.assertRaises(ProtocolIOError):
            self.files.read_model("heartbeat.json", HeartbeatFile)
        with self.assertRaises(ValueError):
            canonical_json({"nested": {"number": float("inf")}})

    def test_protocol_scope_rejects_wrong_task_run_and_nonce(self):
        for changes in ({"task_id": str(uuid4())}, {"run_id": str(uuid4())}, {"attempt_nonce": str(uuid4())}):
            with self.subTest(changes=changes):
                value = self.control(**changes)
                with self.assertRaises(ProtocolIOError):
                    self.files.write_control(value)
                self.write_raw("control/" + value.request_id + ".json", canonical_json(value.model_dump(mode="json")))
                with self.assertRaises(ProtocolIOError):
                    self.files.read_controls()
                self.files.path("control/" + value.request_id + ".json").unlink()

    def test_unsafe_child_paths_and_invalid_identifiers_are_rejected(self):
        for relative in ("../other.json", str(self.root / "other.json"), "control/x.json:stream", "CON.json"):
            with self.subTest(relative=relative), self.assertRaises(PathPolicyError):
                self.files.path(relative)
        with self.assertRaises(ValueError):
            AttemptFiles(self.root, "not-a-uuid", self.nonce)

    def test_worker_and_execution_claims_are_never_replayed(self):
        identity = self.identity()
        self.files.claim_worker(identity)
        with self.assertRaises(FileExistsError):
            self.files.claim_worker(identity)
        request_id = str(uuid4())
        self.files.claim_execution(request_id)
        with self.assertRaises(FileExistsError):
            self.files.claim_execution(request_id)
        with self.assertRaises(FileExistsError):
            self.files.claim_execution(str(uuid4()))

    def test_worker_claim_concurrent_no_replace_has_one_winner(self):
        barrier = threading.Barrier(2)
        identity = self.identity()

        def claim():
            files = AttemptFiles(self.root, self.task_id, self.nonce)
            barrier.wait(timeout=5)
            try:
                files.claim_worker(identity)
                return True
            except FileExistsError:
                return False

        with ThreadPoolExecutor(max_workers=2) as pool:
            results = [future.result(timeout=10) for future in [pool.submit(claim) for _ in range(2)]]
        self.assertEqual(results.count(True), 1)
        self.assertEqual(self.files.read_model("worker.claim", IdentityFile), identity)
        self.assertEqual(list(self.files.directory.rglob("*.tmp")), [])

    def test_identity_result_and_ack_are_immutable_but_exact_replay_is_idempotent(self):
        identity = self.identity()
        self.files.write_identity(identity)
        self.files.write_identity(identity)
        with self.assertRaises(FileExistsError):
            self.files.write_identity(self.identity(pid=identity.pid + 1))
        result = self.result()
        self.files.write_result(result)
        self.files.write_result(result)
        with self.assertRaises(FileExistsError):
            self.files.write_result(self.result(completion_reason="different"))
        request = self.control()
        seen = ControlAck(**self.scope(), request_id=request.request_id, action="start", stage="seen", timestamp=NOW)
        applied = seen.model_copy(update={"stage": "applied"})
        self.files.write_ack(seen)
        self.files.write_ack(applied)
        self.files.write_ack(seen)
        self.assertTrue(self.files.path(f"ack/{request.request_id}.seen.json").exists())
        self.assertTrue(self.files.path(f"ack/{request.request_id}.applied.json").exists())
        with self.assertRaises(FileExistsError):
            self.files.write_ack(seen.model_copy(update={"timestamp": "2026-12-11T00:00:01Z"}))

    def test_identity_must_match_launch_executable_cwd_and_digest(self):
        for changes in ({"executable": str(self.root / "other.exe")}, {"cwd": str(self.root)}, {"launch_digest": "b" * 64}):
            with self.subTest(changes=changes), self.assertRaises(ProtocolIOError):
                self.files.claim_worker(self.identity(**changes))
        self.assertFalse(self.files.path("worker.claim").exists())

    def test_heartbeat_atomic_replace_retries_and_keeps_old_value_on_failure(self):
        self.files.write_heartbeat(self.heartbeat(1))
        replace = os.replace
        calls = 0

        def transient(source, destination):
            nonlocal calls
            calls += 1
            if calls == 1:
                raise PermissionError("fixture sharing violation")
            return replace(source, destination)

        with patch("workbench.worker_io.os.replace", side_effect=transient), patch("workbench.worker_io.time.sleep"):
            self.files.write_heartbeat(self.heartbeat(2))
        self.assertEqual(calls, 2)
        self.assertEqual(self.files.read_model("heartbeat.json", HeartbeatFile).heartbeat_seq, 2)
        with patch("workbench.worker_io.os.replace", side_effect=PermissionError("fixture denial")), patch("workbench.worker_io.time.sleep"):
            with self.assertRaises(PermissionError):
                self.files.write_heartbeat(self.heartbeat(3))
        self.assertEqual(self.files.read_model("heartbeat.json", HeartbeatFile).heartbeat_seq, 2)
        self.assertEqual(list(self.files.directory.rglob("*.tmp")), [])

    def test_prepare_failure_retains_evidence_and_cannot_be_adopted(self):
        new_nonce = str(uuid4())
        fresh = AttemptFiles(self.root, self.task_id, new_nonce)
        values = self.launch.model_dump(mode="json")
        values.update(attempt_nonce=new_nonce, task_dir=str(fresh.directory), submission_path=str(fresh.path("submission.json")))
        values["launch_digest"] = launch_digest(values)
        spec = LaunchFile(**values)
        with patch("workbench.worker_io.os.link", side_effect=OSError("fixture full disk")):
            with self.assertRaises(OSError):
                fresh.prepare(spec, self.submission)
        self.assertTrue(fresh.directory.exists())
        self.assertFalse(fresh.path("launch.json").exists())
        with self.assertRaises(FileExistsError):
            fresh.prepare(spec, self.submission)

    def test_control_replay_filename_bound_and_limit(self):
        self.assertEqual(self.files.read_controls(), [])
        first, second = self.control(), self.control(requested_at="2026-12-11T00:00:01Z")
        self.files.write_control(second)
        self.files.write_control(first)
        self.files.write_control(first)
        self.write_raw("control/ignored.tmp", b"partial")
        self.assertEqual(self.files.read_controls(), [first, second])
        with patch("workbench.worker_io.MAX_CONTROLS", 1):
            with self.assertRaises(ProtocolIOError):
                self.files.read_controls()
        self.write_raw("control/" + str(uuid4()) + ".json", canonical_json(first.model_dump(mode="json")))
        with self.assertRaises(ProtocolIOError):
            self.files.read_controls()

    def test_event_writer_is_single_generation_with_serialized_sequence(self):
        writer = EventWriter(self.files, self.launch)
        self.addCleanup(writer.close)
        with self.assertRaises(FileExistsError):
            EventWriter(self.files, self.launch)
        with ThreadPoolExecutor(max_workers=4) as pool:
            events = list(pool.map(lambda number: writer.append("task.progress", {"n": number}), range(40)))
        self.assertEqual(sorted(event.source_seq for event in events), list(range(1, 41)))
        self.assertEqual(writer.last_source_seq, 40)
        writer.flush(durable=True)
        writer.close()
        rows = [WorkerEvent.model_validate(json.loads(line)) for line in self.files.path("events.jsonl").read_text(encoding="utf-8").splitlines()]
        self.assertEqual([row.source_seq for row in rows], list(range(1, 41)))
        self.assertTrue(all(row.attempt_nonce == self.nonce for row in rows))
        with self.assertRaises(ProtocolIOError):
            writer.append("task.progress", {})

    def test_event_validation_does_not_consume_a_sequence(self):
        with EventWriter(self.files, self.launch) as writer:
            with self.assertRaises(ValueError):
                writer.append("task.progress", {"bad": float("nan")})
            with self.assertRaises(ValueError):
                writer.append("task.state_changed", {})
            self.assertEqual(writer.last_source_seq, 0)
            self.assertEqual(writer.append("worker.ready", {}).source_seq, 1)

    def test_fsync_failure_is_not_reported_as_published_result(self):
        with patch("workbench.worker_io.os.fsync", side_effect=OSError("fixture flush failure")):
            with self.assertRaises(OSError):
                self.files.write_result(self.result())
        self.assertFalse(self.files.path("result.json").exists())
        self.assertEqual(list(self.files.directory.glob("*.tmp")), [])


if __name__ == "__main__":
    unittest.main()
