"""P1-10 files/SQLite and hidden CPU asset Worker, never a training process."""
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch
from uuid import uuid4

from fastapi.testclient import TestClient

from src.training.checkpoint_bundle import commit_manifest, file_info, verify_bundle
from workbench.adapters.asset_prepare import prepare
from workbench.app import AppSettings, create_app
from workbench.artifacts import ArtifactService, AssetInput
from workbench.contracts import LaunchFile, ResourceRequest
from workbench.db import Database
from workbench.events import EventImporter
from workbench.repository import Repository, ReleaseEvidence
from workbench.worker import ExecutionCancelled
from workbench.worker_io import AttemptFiles, EventWriter, launch_digest, utc_now


class ArtifactPinTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory(prefix="ci pin ")
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.database = Database(self.root / "workspace")
        self.database.initialize()
        self.repo = Repository(self.database)
        self.importer = EventImporter(self.database)
        self.addCleanup(self.importer.close)
        self.source = self.root / "trusted weights.bin"
        self.source.write_bytes(b"opaque trusted weights; never deserialized")

    def request(self, mode="weights", source=None):
        source = source or self.source
        return AssetInput(mode=mode, source=str(source), expected_sha256=file_info(source)["sha256"], trusted=True)

    def context(self, request=None):
        if hasattr(self, "last_context"):
            previous = self.last_context
            previous.writer.close()
            task = self.repo.get_task(previous.launch.task_id)
            self.repo.release_resource(task.id, expected_version=task.version,
                evidence=ReleaseEvidence(attempt_nonce=task.attempt_nonce, kind="never_spawned",
                                         checked_at=utc_now(), reason="Fixture never launches an OS Worker"))
        request = request or self.request()
        task = self.repo.create_asset_prepare(request.model_dump(mode="json"), resource=ResourceRequest(),
                                              idempotency_key=str(uuid4())).task
        for state in ("PREFLIGHT", "QUEUED"):
            task = self.repo.transition(task.id, expected_state=task.state, expected_version=task.version, target=state, reason="fixture")
        nonce = str(uuid4())
        files = AttemptFiles(self.database.workspace, task.id, nonce)
        values = dict(schema_version=1, task_id=task.id, run_id=None, attempt_nonce=nonce, kind="asset_prepare",
            created_at=utc_now(), executable=str(Path(sys.executable).resolve()), cwd=str(Path.cwd()),
            task_dir=str(files.directory), submission_path=str(files.path("submission.json")),
            resource=ResourceRequest().model_dump(mode="json"), config_digest=None, launch_digest="0" * 64)
        values["launch_digest"] = launch_digest(values)
        launch = LaunchFile(**values)
        self.repo.reserve(task.id, expected_version=task.version, attempt_nonce=nonce, launch_digest=launch.launch_digest, launch=launch)
        submission = self.repo.payload(task.id)
        files.prepare(launch, submission)
        writer = EventWriter(files, launch)
        self.addCleanup(writer.close)
        self.last_context = SimpleNamespace(files=files, launch=launch, submission=submission, emit=writer.append,
                               poll_controls=lambda: None, set_phase=lambda phase: None, writer=writer)
        return self.last_context

    def imported(self, context):
        context.writer.close()
        deadline = time.monotonic() + 8
        while True:
            result = self.importer.import_task(context.launch.task_id, final=True)
            if result.gap or not result.has_more or time.monotonic() > deadline:
                return result
            time.sleep(.01)

    def artifact(self, context):
        with self.database.read() as connection:
            return dict(connection.execute("SELECT * FROM artifacts WHERE task_id=?", (context.launch.task_id,)).fetchone())

    def bundle(self, *, lora=False, size=32):
        root = self.root / uuid4().hex
        root.mkdir()
        (root / "checkpoint.pth").write_bytes(b"x" * size)
        if lora:
            (root / "adapter").mkdir()
            (root / "adapter" / "adapter_config.json").write_text("{}")
            (root / "adapter" / "adapter_model.bin").write_bytes(b"adapter")
            (root / "base_state.pth").write_bytes(b"base")
            (root / "best").mkdir()
            (root / "best" / "best.pth").write_bytes(b"best")
        commit_manifest(root, version=uuid4().hex, entrypoint="checkpoint.pth", use_lora=lora,
                        runtime_compatibility="UNVERIFIED")
        return root / "manifest.json"

    def test_trusted_weight_registration_pins_and_replays_without_run(self):
        context = self.context()
        prepare(context)
        result = self.imported(context)
        self.assertIsNone(result.gap)
        artifact = self.artifact(context)
        self.assertEqual((artifact["status"], artifact["pinned"], artifact["run_id"]), ("COMMITTED", 1, None))
        path = self.database.workspace.resolve(artifact["path"])
        self.source.unlink()
        manifest = verify_bundle(path)
        self.assertEqual(manifest["kind"], "weights")
        self.assertEqual(manifest["runtime_compatibility"], "UNVERIFIED")
        self.assertEqual(self.imported(context).events, [])

    def test_bundle_pin_copies_base_adapter_best_and_survives_relocation(self):
        source = self.bundle(lora=True)
        context = self.context(self.request("bundle", source))
        prepare(context)
        self.assertIsNone(self.imported(context).gap)
        artifact = self.artifact(context)
        root = self.database.workspace.resolve(artifact["path"]).parent
        relocated = self.root / "moved pin"
        shutil.copytree(root, relocated)
        # Deleting original data must not affect the independent pin.
        source.parent.resolve().relative_to(self.root.resolve())
        shutil.rmtree(source.parent)
        verified = verify_bundle(relocated / "manifest.json")
        self.assertEqual(len(verified["files"]), 5)
        self.assertIn("best/best.pth", [item["path"] for item in verified["files"]])

    def test_missing_lora_adapter_or_base_never_emits_committed(self):
        for member in ("base_state.pth", "adapter/adapter_model.bin"):
            source = self.bundle(lora=True)
            request = self.request("bundle", source)
            source.parent.joinpath(member).unlink()
            context = self.context(request)
            with self.assertRaises(FileNotFoundError):
                prepare(context)
            self.assertEqual(context.writer.last_source_seq, 0)

    def test_manifest_traversal_and_device_members_are_rejected(self):
        for member in ("../outside", "C:/outside", "adapter/../outside", "CON", "a\\b"):
            source = self.bundle()
            manifest = json.loads(source.read_text())
            manifest["files"][0]["path"] = member
            source.write_text(json.dumps(manifest))
            context = self.context(self.request("bundle", source))
            with self.assertRaises((ValueError, FileNotFoundError, OSError)):
                prepare(context)
            self.assertEqual(context.writer.last_source_seq, 0)

    def test_source_version_change_and_disk_full_never_publish(self):
        request = self.request()
        self.source.write_bytes(b"different bytes")
        context = self.context(request)
        with self.assertRaisesRegex(ValueError, "version changed"):
            prepare(context)
        context = self.context()
        with patch("src.utils.atomic_files.os.replace", side_effect=OSError("disk full")):
            with self.assertRaises(OSError):
                prepare(context)
        self.assertEqual(context.writer.last_source_seq, 0)

    def test_manifest_duplicate_fields_and_compatibility_claim_are_rejected(self):
        source = self.bundle()
        original = source.read_bytes()
        source.write_bytes(b'{"complete":true,' + original[1:])
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            verify_bundle(source)
        manifest = json.loads(original)
        manifest["runtime_compatibility"] = "VERIFIED"
        source.write_text(json.dumps(manifest))
        with self.assertRaisesRegex(ValueError, "compatibility"):
            verify_bundle(source)
        manifest["runtime_compatibility"] = "UNVERIFIED"
        manifest["files"].append(manifest["files"][0].copy())
        source.write_text(json.dumps(manifest))
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            verify_bundle(source)

    def test_change_during_copy_is_rejected_after_copy(self):
        context = self.context()
        real = file_info
        def change(path, **options):
            result = real(path, **options)
            if options.get("copy_to") is not None:
                self.source.write_bytes(b"replacement version")
            return result
        with patch("workbench.adapters.asset_prepare.file_info", side_effect=change):
            with self.assertRaises(ValueError):
                prepare(context)
        self.assertEqual(context.writer.last_source_seq, 0)

    def test_cross_volume_source_is_copied_then_local_directory_is_published(self):
        context = self.context()
        rename = Path.rename
        calls = []
        def local_only(source, target):
            calls.append((source, target))
            self.assertEqual(source.parent, target.parent)
            self.assertNotEqual(source, self.source)
            return rename(source, target)
        with patch.object(Path, "rename", local_only):
            prepare(context)
        self.assertEqual(len(calls), 1)
        self.assertIsNone(self.imported(context).gap)

    def test_cancellation_before_publication_has_no_artifact(self):
        context = self.context()
        context.poll_controls = lambda: SimpleNamespace(save_checkpoint=False)
        def cancel(request):
            raise ExecutionCancelled()
        context.apply_stop = cancel
        with self.assertRaises(ExecutionCancelled):
            prepare(context)
        self.assertEqual(context.writer.last_source_seq, 0)

    def test_publish_then_event_failure_leaves_unregistered_evidence(self):
        context = self.context()
        context.emit = lambda *args: (_ for _ in ()).throw(OSError("event disk full"))
        with self.assertRaises(OSError):
            prepare(context)
        self.assertEqual(context.writer.last_source_seq, 0)
        self.assertIsNone(self.imported(context).gap)
        with self.database.read() as connection:
            self.assertEqual(connection.execute("SELECT count(*) FROM artifacts").fetchone()[0], 0)

    def test_large_bundle_verification_does_not_block_importer_actor(self):
        source = self.bundle(size=17 * 1024 * 1024)
        context = self.context(self.request("bundle", source))
        prepare(context)
        context.writer.close()
        entered, proceed = threading.Event(), threading.Event()
        def delayed(*args, **kwargs):
            entered.set()
            if not proceed.wait(5):
                raise TimeoutError()
            return verify_bundle(*args, **kwargs)
        with patch("workbench.artifacts.verify_bundle", side_effect=delayed):
            start = time.monotonic()
            result = self.importer.import_task(context.launch.task_id, final=True)
            self.assertLess(time.monotonic() - start, .5)
            self.assertTrue(result.has_more)
            self.assertEqual(result.events, [])
            self.assertTrue(entered.wait(2))
            proceed.set()
            self.assertIsNone(self.imported(context).gap)
        self.assertEqual(self.artifact(context)["status"], "COMMITTED")

    def test_corrupt_published_member_is_never_registered(self):
        context = self.context()
        prepare(context)
        published = self.database.workspace.resolve(f"artifacts/pins/{context.launch.task_id}/{context.launch.attempt_nonce}/weights.bin")
        published.write_bytes(b"corrupt")
        self.assertEqual(self.imported(context).gap.code, "bundle_verification_failed")
        with self.database.read() as connection:
            self.assertEqual(connection.execute("SELECT count(*) FROM artifacts").fetchone()[0], 0)

    def test_service_idempotency_cpu_only_and_no_torch_import(self):
        actor = SimpleNamespace(call=lambda action, **kwargs: getattr(self.repo, action)(**kwargs))
        service = ArtifactService(self.database, actor)
        first = service.register(self.request(), idempotency_key="same")
        second = service.register(self.request(), idempotency_key="same")
        self.assertEqual(first.task.id, second.task.id)
        self.assertTrue(second.replayed)
        self.assertEqual(first.task.resource.resource_key, "cpu:heavy")
        self.assertIsNone(first.run)
        completed = subprocess.run([sys.executable, "-B", "-c",
            "import sys; import workbench.artifacts, workbench.adapters.asset_prepare; assert 'torch' not in sys.modules"],
            capture_output=True, text=True, timeout=15,
            creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0)
        self.assertEqual(completed.returncode, 0, completed.stderr)

    @unittest.skipUnless(os.name == "nt", "Windows production Worker")
    def test_http_to_real_hidden_cpu_worker_and_pin_no_training(self):
        token = "asset_session_" + "a" * 40
        app = create_app(AppSettings(self.root / "app workspace", session_token=token, enable_task_management=True))
        with TestClient(app, base_url="http://127.0.0.1:8765", client=("127.0.0.1", 51000)) as client:
            headers = {"X-Workbench-Session": token, "Idempotency-Key": "asset-register"}
            self.assertTrue(client.get("/api/v1/health").json()["capabilities"]["training_execution"])
            body = self.request().model_dump(mode="json")
            rejected = client.post("/api/v1/artifacts/register", headers={**headers, "Origin": "https://outside.example"}, json=body)
            self.assertEqual(rejected.status_code, 403)
            self.assertEqual(client.post("/api/v1/artifacts/register", headers=headers, json={**body, "trusted": False}).status_code, 422)
            created = client.post("/api/v1/artifacts/register", headers=headers, json=body)
            self.assertEqual(created.status_code, 201, created.text)
            self.assertEqual(client.post("/api/v1/artifacts/register", headers=headers, json=body).status_code, 200)
            task = created.json()["task"]
            self.assertIsNone(task["run_id"])
            response = client.post(f"/api/v1/tasks/{task['id']}/submit", headers=headers, json={"expected_version": task["version"]})
            self.assertEqual(response.status_code, 202, response.text)
            deadline = time.monotonic() + 25
            while time.monotonic() < deadline:
                task = client.get(f"/api/v1/tasks/{task['id']}", headers=headers).json()
                if task["state"] in {"COMPLETED", "FAILED", "INTERRUPTED"}:
                    break
                time.sleep(.1)
            if task["state"] != "COMPLETED":
                evidence = app.state.supervisor.repository.task_record(task["id"])
                files = AttemptFiles(app.state.workspace, task["id"], task["attempt_nonce"])
                self.fail(evidence["error_json"] + "\n" + files.path("stderr.log").read_text(encoding="utf-8", errors="replace"))
            items = client.get("/api/v1/artifacts", headers=headers).json()["items"]
            self.assertEqual(len(items), 1)
            self.assertTrue(items[0]["pinned"])
            pin = client.post(f"/api/v1/artifacts/{items[0]['id']}/pin", headers={**headers, "Idempotency-Key": "pin-existing"})
            self.assertEqual(pin.status_code, 201, pin.text)
            self.assertEqual(pin.json()["task"]["kind"], "asset_prepare")
            pinned_task = pin.json()["task"]
            self.source.unlink()  # Pin uses the committed copy, not the old external source.
            submitted = client.post(f"/api/v1/tasks/{pinned_task['id']}/submit", headers=headers,
                                    json={"expected_version": pinned_task["version"]})
            self.assertEqual(submitted.status_code, 202, submitted.text)
            deadline = time.monotonic() + 25
            while time.monotonic() < deadline:
                pinned_task = client.get(f"/api/v1/tasks/{pinned_task['id']}", headers=headers).json()
                if pinned_task["state"] in {"COMPLETED", "FAILED", "INTERRUPTED"}:
                    break
                time.sleep(.1)
            self.assertEqual(pinned_task["state"], "COMPLETED", pinned_task)
            self.assertEqual(len(client.get("/api/v1/artifacts", headers=headers).json()["items"]), 2)
        self.assertFalse(app.state.supervisor.running)


if __name__ == "__main__":
    unittest.main()
