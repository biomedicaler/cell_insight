"""P1-13 synthetic CPU resume, immutable selected pins, and bounded results API."""
from copy import deepcopy
import json
import os
from pathlib import Path
import random
import shutil
import tempfile
import unittest
from unittest.mock import patch
from uuid import uuid4

from fastapi.testclient import TestClient
from workbench.app import AppSettings, create_app
from workbench.artifacts import ArtifactService
from workbench.contracts import ControlAck, ResultFile
from workbench.repository import Conflict, IdempotencyConflict
from workbench.resume import ResumeService, ResumeRejected
from workbench.runs import RunService
from workbench.worker_io import AttemptFiles
from src.utils.local_paths import io_path
from workbench_tests import test_training_adapter as fixtures


@unittest.skipUnless(os.name == "nt", "Windows real Worker integration")
class ResumeRunTests(unittest.TestCase):
    # Reuse process ownership/cleanup utilities without inheriting its tests.
    def setUp(self):
        fixtures.TrainingAdapterTests.setUp(self)
        self.authored["lr_scheduler"] = {"enabled": True, "type": "step", "config": {"step_size": 1, "gamma": .8}}
    tearDown = fixtures.TrainingAdapterTests.tearDown
    launch = fixtures.TrainingAdapterTests.launch
    start = fixtures.TrainingAdapterTests.start
    submit = fixtures.TrainingAdapterTests.submit
    wait = fixtures.TrainingAdapterTests.wait
    terminal = fixtures.TrainingAdapterTests.terminal
    diagnostics = fixtures.TrainingAdapterTests.diagnostics
    evidence = fixtures.TrainingAdapterTests.evidence
    stop = fixtures.TrainingAdapterTests.stop
    boundary_files = fixtures.TrainingAdapterTests.boundary_files

    def stopped(self, actor):
        self.mode = "stop"
        identifier, _ = self.submit(actor)
        files = self.wait(lambda: self.boundary_files(identifier))
        self.stop(actor, identifier)
        files.path("fixture.release").write_text("continue", encoding="utf-8")
        task = self.terminal(actor, identifier)
        self.assertEqual(task.state.value, "CANCELLED", self.diagnostics(actor, identifier))
        files, result, directory = self.evidence(actor, task)
        ack = files.read_model(f"ack/{result.stop_request_id}.applied.json", ControlAck)
        self.mode = "complete"
        return task, directory, ack.checkpoint_artifact_id

    def pinned(self, actor, source):
        service = ArtifactService(actor.database, actor)
        pin = service.pin(source, idempotency_key=str(uuid4()))
        actor.call("submit", task_id=pin.task.id, expected_version=pin.task.version)
        task = self.terminal(actor, pin.task.id)
        self.assertEqual(task.state.value, "COMPLETED", self.diagnostics(actor, task.id))
        with actor.database.read() as connection:
            return connection.execute("SELECT id FROM artifacts WHERE task_id=?", (task.id,)).fetchone()[0]

    def resume_service(self, actor):
        return ResumeService(actor.database, actor, self.preparation)

    def run_new(self, actor, created):
        self.assertEqual(created.task.state.value, "CREATED")
        self.assertIsNone(created.run.run_dir)
        actor.call("submit", task_id=created.task.id, expected_version=created.task.version)
        task = self.terminal(actor, created.task.id)
        self.assertEqual(task.state.value, "COMPLETED", self.diagnostics(actor, task.id))
        return self.evidence(actor, task)[2]

    def checkpoint(self, directory):
        import torch
        report = json.loads((directory / "training_results.json").read_text(encoding="utf-8"))
        from src.training.checkpoint_bundle import read_manifest
        versions = io_path(Path(report["config"]["checkpoint"]["save_dir"]) / "checkpoint_versions")
        checkpoints = []
        for version in versions.iterdir():
            manifest, _ = read_manifest(version / "manifest.json")
            checkpoints.append(torch.load(version / manifest["entrypoint"], map_location="cpu", weights_only=True))
        return max(checkpoints, key=lambda value: value["epoch"])

    def test_full_resume_matches_uninterrupted_and_preserves_old_run(self):
        import torch
        self.authored["training"]["epochs"] = 3
        actor = self.start()
        baseline_id, _ = self.submit(actor)
        baseline = self.terminal(actor, baseline_id)
        self.assertEqual(baseline.state.value, "COMPLETED", self.diagnostics(actor, baseline_id))
        baseline_dir = self.evidence(actor, baseline)[2]
        parent, old_dir, source = self.stopped(actor)
        old_report = (old_dir / "run.json").read_bytes()
        selected = self.pinned(actor, source)
        request = {"checkpoint_artifact_id": selected, "mode": "full"}
        service, key = self.resume_service(actor), str(uuid4())
        created = service.create(parent.run_id, request, idempotency_key=key)
        repeated = service.create(parent.run_id, request, idempotency_key=key)
        self.assertTrue(repeated.replayed)
        self.assertEqual(created.task.id, repeated.task.id)
        with self.assertRaises(IdempotencyConflict):
            service.create(parent.run_id, {**request, "mode": "weights_only"}, idempotency_key=key)
        resumed_dir = self.run_new(actor, created)
        self.assertEqual(created.run.parent_run_id, parent.run_id)
        self.assertEqual(created.run.resume_artifact_id, selected)
        self.assertNotEqual(resumed_dir, old_dir)
        self.assertEqual((old_dir / "run.json").read_bytes(), old_report)
        first, resumed = self.checkpoint(baseline_dir), self.checkpoint(resumed_dir)
        self.assertEqual(first["epoch"], resumed["epoch"])
        for name, tensor in first["model_state_dict"].items():
            torch.testing.assert_close(tensor, resumed["model_state_dict"][name], rtol=0, atol=0)
        for name in ("global_step", "train_loss_history", "val_loss_history", "patience_counter"):
            self.assertEqual(first["additional_info"]["training_state"][name], resumed["additional_info"]["training_state"][name])
        self.assertEqual(first["lr_scheduler_state_dict"], resumed["lr_scheduler_state_dict"])
        for key, state in first["optimizer_state_dict"]["state"].items():
            for name, value in state.items():
                torch.testing.assert_close(value, resumed["optimizer_state_dict"]["state"][key][name], rtol=0, atol=0)

    def test_weights_only_resets_steps_optimizer_and_uses_selected_older_checkpoint(self):
        actor = self.start()
        self.authored["training"]["epochs"] = 3
        self.authored["checkpoint"]["save_frequency"] = 1
        identifier, _ = self.submit(actor)
        parent = self.terminal(actor, identifier)
        self.assertEqual(parent.state.value, "COMPLETED", self.diagnostics(actor, identifier))
        with actor.database.read() as connection:
            rows = connection.execute("SELECT * FROM artifacts WHERE run_id=? ORDER BY created_at,id", (parent.run_id,)).fetchall()
        older = next(row for row in rows if "0000" in row["logical_name"])
        selected = self.pinned(actor, older["id"])
        service = self.resume_service(actor)
        created = service.create(parent.run_id, {"checkpoint_artifact_id": selected, "mode": "weights_only",
            "overrides": {"training.epochs": 1, "training.optimizer.lr": .02}}, idempotency_key=str(uuid4()))
        resumed_dir = self.run_new(actor, created)
        checkpoint = self.checkpoint(resumed_dir)
        self.assertEqual(checkpoint["epoch"], 0)
        self.assertEqual(checkpoint["additional_info"]["training_state"]["global_step"], 1)
        self.assertTrue(all(state["step"].item() == 1 for state in checkpoint["optimizer_state_dict"]["state"].values()))
        record = self.preparation.store.get(created.run.input_snapshot["preparation_id"])
        self.assertEqual(record["result"]["resume"]["saved_epoch"], 0)
        self.assertEqual(record["resume"]["source_artifact_id"], older["id"])
        with self.assertRaises(ResumeRejected):
            service.create(parent.run_id, {"checkpoint_artifact_id": selected, "mode": "full",
                "overrides": {"training.epochs": 4}}, idempotency_key=str(uuid4()))
        with self.assertRaises(ResumeRejected):
            service.create(parent.run_id, {"checkpoint_artifact_id": selected, "mode": "full",
                "overrides": {"training.optimizer.lr": .02}}, idempotency_key=str(uuid4()))

    def test_unpinned_wrong_parent_and_changed_pin_are_rejected(self):
        actor = self.start()
        parent, _, source = self.stopped(actor)
        service = self.resume_service(actor)
        with self.assertRaises(Conflict):
            service.create(parent.run_id, {"checkpoint_artifact_id": source, "mode": "full"}, idempotency_key=str(uuid4()))
        pin = self.pinned(actor, source)
        other, _ = self.submit(actor)
        other = self.terminal(actor, other)
        with self.assertRaises(Conflict):
            service.create(other.run_id, {"checkpoint_artifact_id": pin, "mode": "full"}, idempotency_key=str(uuid4()))
        artifact = ArtifactService(actor.database, actor).get(pin)
        created = service.create(parent.run_id, {"checkpoint_artifact_id": pin, "mode": "full"}, idempotency_key=str(uuid4()))
        path = actor.database.workspace.resolve(artifact["path"], for_write=True)
        path.write_bytes(path.read_bytes() + b" ")
        actor.call("submit", task_id=created.task.id, expected_version=created.task.version)
        rejected = self.terminal(actor, created.task.id)
        self.assertEqual(rejected.state.value, "FAILED")
        self.assertIsNone(rejected.attempt_nonce)
        self.assertFalse(actor.call("preflight_report", task_id=rejected.id)["report"]["passed"])
        with self.assertRaises(ResumeRejected):
            service.create(parent.run_id, {"checkpoint_artifact_id": pin, "mode": "full"}, idempotency_key=str(uuid4()))

    def test_http_g3_production_classic_unet_stop_pin_full_resume_results(self):
        from workbench.processes.windows import launch_worker
        from workbench.processes.identity import observe_spawn
        self.authored["training"].update(epochs=6, num_workers=1)
        self.authored["checkpoint"]["save_frequency"] = 1
        token = "g3_resume_" + "a" * 40
        app = create_app(AppSettings(self.workspace, session_token=token, enable_task_management=True))
        actor = app.state.supervisor
        self.actors.append(actor)
        def launcher(launch, workspace):
            child = launch_worker(launch, workspace)
            self.children.append((child, observe_spawn(child, launch.executable), AttemptFiles(workspace, launch.task_id, launch.attempt_nonce)))
            return child
        actor.launcher = launcher  # ownership tracking only; production Worker/model are unchanged
        with patch.dict(os.environ, {"OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"}), \
             TestClient(app, base_url="http://127.0.0.1:8765", client=("127.0.0.1", 51000)) as client:
            headers = {"X-Workbench-Session": token, "Idempotency-Key": "g3-parent"}
            schema = client.get("/api/v1/configurations/schema?model_name=unet&mode=train", headers=headers).json()
            prepared = client.post("/api/v1/training-inputs", headers=headers, json={"configuration": {
                "model_name": "unet", "schema_hash": schema["schema_hash"], "authored": self.authored}})
            self.assertEqual(prepared.status_code, 200, prepared.text)
            self.assertTrue(prepared.json()["report"]["passed"], prepared.text)
            response = client.post("/api/v1/training-inputs/" + prepared.json()["preparation_id"] + "/tasks", headers=headers, json={})
            self.assertEqual(response.status_code, 201, response.text)
            parent = response.json()
            identifier, parent_id = parent["task"]["id"], parent["run"]["id"]
            client.post(f"/api/v1/tasks/{identifier}/submit", headers=headers, json={"expected_version": parent["task"]["version"]})
            def checkpoint_visible():
                with actor.database.read() as connection:
                    return connection.execute("SELECT id FROM artifacts WHERE run_id=? AND status='COMMITTED'", (parent_id,)).fetchone()
            self.wait(checkpoint_visible)
            request_id = str(uuid4())
            for _ in range(50):
                current = client.get(f"/api/v1/tasks/{identifier}", headers=headers).json()
                response = client.post(f"/api/v1/tasks/{identifier}/stop", headers=headers, json={"expected_version": current["version"],
                    "request_id": request_id, "mode": "boundary", "save_checkpoint": True})
                if response.status_code != 409:
                    break
            self.assertEqual(response.status_code, 202, response.text)
            stopped = self.terminal(actor, identifier)
            self.assertEqual(stopped.state.value, "CANCELLED", self.diagnostics(actor, identifier))
            files, result, directory = self.evidence(actor, stopped)
            original = (directory / "run.json").read_bytes()
            ack = files.read_model(f"ack/{result.stop_request_id}.applied.json", ControlAck)
            response = client.post(f"/api/v1/artifacts/{ack.checkpoint_artifact_id}/pin",
                headers={**headers, "Idempotency-Key": "g3-pin"})
            self.assertEqual(response.status_code, 201, response.text)
            pin_task = response.json()["task"]
            client.post(f"/api/v1/tasks/{pin_task['id']}/submit", headers=headers, json={"expected_version": pin_task["version"]})
            self.assertEqual(self.terminal(actor, pin_task["id"]).state.value, "COMPLETED")
            pinned = next(item for item in client.get("/api/v1/artifacts", headers=headers).json()["items"] if item["task_id"] == pin_task["id"])
            response = client.post(f"/api/v1/runs/{parent_id}/resume", headers={**headers, "Idempotency-Key": "g3-resume"},
                json={"checkpoint_artifact_id": pinned["id"], "mode": "full"})
            self.assertEqual(response.status_code, 201, response.text)
            child = response.json()
            self.assertEqual(child["run"]["parent_run_id"], parent_id)
            self.assertEqual(child["task"]["state"], "CREATED")
            client.post(f"/api/v1/tasks/{child['task']['id']}/submit", headers=headers, json={"expected_version": child["task"]["version"]})
            final = self.terminal(actor, child["task"]["id"])
            self.assertEqual(final.state.value, "COMPLETED", self.diagnostics(actor, final.id))
            response = client.get(f"/api/v1/runs/{child['run']['id']}/results", headers=headers)
            self.assertEqual(response.status_code, 200, response.text)
            self.assertEqual(response.json()["training_results"]["data"]["results"]["epochs_trained"], 6)
            self.assertFalse(response.json()["status_disagreement"])
            self.assertEqual((directory / "run.json").read_bytes(), original)


class ResumeInspectionTests(unittest.TestCase):
    def setUp(self):
        import numpy as np
        import torch
        from src.utils.config import resolve_config
        self.temporary = tempfile.TemporaryDirectory(prefix="ci resume inspection ")
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.config = dict(resolve_config("unet", {"device": "cpu", "csv": {"csv_path": str(self.root / "data.csv")},
            "training": {"epochs": 2}, "lr_scheduler": {"enabled": True},
            "model": {"architecture": "unet", "pretrained_model": None}}, mode="train"))
        rng = np.random.get_state()
        self.data = {"epoch": 0, "use_lora": False, "model_state_dict": {"weight": torch.ones(1)},
            "optimizer_state_dict": {"state": {}, "param_groups": [{"params": [0]}]}, "lr_scheduler_state_dict": {},
            "additional_info": {"config": deepcopy(self.config), "training_state": {
                "global_step": 1, "best_metric": float("inf"), "patience_counter": 0, "checkpoint_best_metric": None,
                "best_checkpoint_path": None, "train_loss_history": [1.], "val_loss_history": [], "scaler": None,
                "python_rng": random.getstate(), "numpy_rng": {"bit_generator": rng[0], "keys": rng[1].tolist(),
                    "pos": rng[2], "has_gauss": rng[3], "cached_gaussian": rng[4]},
                "torch_rng": torch.get_rng_state(), "cuda_rng": None, "loader_rng": torch.Generator().get_state()}}}

    def bundle(self, data=None, mode="full"):
        import torch
        from src.training.checkpoint_bundle import commit_manifest, file_info
        version = uuid4().hex
        directory = self.root / version
        directory.mkdir()
        data = deepcopy(self.data if data is None else data)
        data["commit_version"] = version
        torch.save(data, directory / "checkpoint.pth")
        commit_manifest(directory, version=version, entrypoint="checkpoint.pth")
        config = deepcopy(self.config)
        config["checkpoint"]["load_checkpoint"] = {"enabled": True, "path": str(directory / "checkpoint.pth"),
            "load_weight": True, "load_optimizer": mode == "full", "load_lr_scheduler": mode == "full", "resume_epoch": mode == "full"}
        return config, {"manifest_path": version + "/manifest.json", "entrypoint": "checkpoint.pth", "version": version,
            "sha256": file_info(directory / "manifest.json")["sha256"], "mode": mode, "artifact_id": str(uuid4())}

    def test_full_requires_optimizer_scheduler_rng_and_remaining_epochs(self):
        from workbench.resume_validation import inspect_resume
        for missing in ("optimizer_state_dict", "lr_scheduler_state_dict", "torch_rng", "loader_rng", "python_rng", "numpy_rng"):
            with self.subTest(missing=missing):
                data = deepcopy(self.data)
                if missing in data:
                    del data[missing]
                else:
                    del data["additional_info"]["training_state"][missing]
                config, reference = self.bundle(data)
                with self.assertRaises(ValueError):
                    inspect_resume(config, self.root, reference)
        config, reference = self.bundle()
        self.assertEqual(inspect_resume(config, self.root, reference)["next_epoch"], 1)
        config["training"]["epochs"] = 1
        with self.assertRaises(ValueError):
            inspect_resume(config, self.root, reference)

    def test_weights_only_does_not_require_training_state_but_keeps_architecture_checks(self):
        from workbench.resume_validation import inspect_resume
        data = deepcopy(self.data)
        del data["optimizer_state_dict"], data["lr_scheduler_state_dict"], data["additional_info"]["training_state"]
        config, reference = self.bundle(data, "weights_only")
        self.assertEqual(inspect_resume(config, self.root, reference)["next_epoch"], 0)
        config["model"]["architecture"] = "different"
        with self.assertRaises(ValueError):
            inspect_resume(config, self.root, reference)

    def test_missing_lora_members_and_legacy_payload_are_not_full_resume(self):
        from workbench.resume_validation import inspect_resume
        config, reference = self.bundle()
        manifest_path = self.root / reference["manifest_path"]
        manifest = json.loads(manifest_path.read_text())
        manifest["use_lora"] = True
        manifest_path.write_text(json.dumps(manifest))
        with self.assertRaises(ValueError):
            inspect_resume(config, self.root, reference)
        data = deepcopy(self.data)
        data["additional_info"].pop("config")
        config, reference = self.bundle(data)
        with self.assertRaises(ValueError):
            inspect_resume(config, self.root, reference)

    def test_bundle_can_be_relocated_without_mutating_payload(self):
        from workbench.resume_validation import inspect_resume
        config, reference = self.bundle()
        source = self.root / reference["manifest_path"]
        target = self.root / "relocated"
        shutil.copytree(source.parent, target)
        reference["manifest_path"] = "relocated/manifest.json"
        config["checkpoint"]["load_checkpoint"]["path"] = str(target / "checkpoint.pth")
        self.assertEqual(inspect_resume(config, self.root, reference)["next_epoch"], 1)
