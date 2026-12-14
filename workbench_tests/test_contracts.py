"""P1-01 protocol behavior; no Pipeline, OS processes, GPU or network required."""
import json
from pathlib import Path
import subprocess
import sys
import unittest
from uuid import uuid4

from pydantic import ValidationError

from workbench.contracts import (
    ControlAck, ControlFile, EventEnvelope, HeartbeatFile, IdentityFile, LaunchFile,
    ResourceRequest, ResultFile, RunDTO, TaskDTO, TaskState, WorkerEvent, protocol_schemas,
)

TASK, RUN, EXPERIMENT, NONCE, REQUEST, GPU = (str(uuid4()) for _ in range(6))
NOW = "2026-12-11T08:00:00Z"
DIGEST = "a" * 64


def attempt():
    return {"schema_version": 1, "task_id": TASK, "run_id": RUN, "attempt_nonce": NONCE}


def task(**updates):
    value = {"id": TASK, "run_id": RUN, "kind": "train", "state": "CREATED",
             "created_at": NOW, "updated_at": NOW}
    value.update(updates)
    return value


def run(**updates):
    value = {"id": RUN, "experiment_id": EXPERIMENT, "status": "CREATED", "model_name": "unet",
             "pipeline_type": "unet", "created_at": NOW}
    value.update(updates)
    return value


def launch(**updates):
    value = {**attempt(), "kind": "train", "created_at": NOW,
             "executable": "C:/Python/python.exe", "cwd": "C:/项目 空格/repo",
             "task_dir": "C:/工作台/tasks/attempt", "submission_path": "C:/工作台/tasks/attempt/submission.json",
             "resource": {"requires_gpu": False}, "config_digest": DIGEST, "launch_digest": DIGEST}
    value.update(updates)
    return value


class ContractTests(unittest.TestCase):
    def rejects(self, model, value):
        with self.assertRaises(ValidationError):
            model.model_validate(value)

    def test_json_round_trip_and_python_dict_accept_same_values(self):
        original = TaskDTO.model_validate(task())
        decoded = TaskDTO.model_validate_json(original.model_dump_json())
        self.assertEqual(decoded, original)
        self.assertEqual(original.model_dump(mode="json")["state"], "CREATED")

    def test_unknown_version_extra_fields_and_bool_version_are_rejected(self):
        for version in (0, 2, True, "1", 1.0):
            with self.subTest(version=version):
                self.rejects(TaskDTO, task(schema_version=version))
        self.rejects(TaskDTO, task(shell="cmd /c arbitrary"))

    def test_state_set_has_nine_values_and_no_pause(self):
        self.assertEqual(len(TaskState), 9)
        for state in TaskState:
            self.assertEqual(TaskDTO.model_validate(task(state=state.value)).state, state)
        self.rejects(TaskDTO, task(state="PAUSED"))

    def test_task_run_ownership(self):
        self.rejects(TaskDTO, task(run_id=None))
        self.rejects(TaskDTO, task(kind="asset_prepare"))
        self.assertIsNone(TaskDTO.model_validate(task(kind="asset_prepare", run_id=None)).run_id)

    def test_cpu_gpu_resource_and_reservation_consistency(self):
        self.assertEqual(ResourceRequest().resource_key, "cpu:heavy")
        gpu = ResourceRequest(requires_gpu=True, gpu_uuid=GPU)
        self.assertEqual(gpu.resource_key, "gpu:" + GPU)
        self.rejects(ResourceRequest, {"requires_gpu": True})
        self.rejects(ResourceRequest, {"requires_gpu": False, "gpu_uuid": GPU})
        self.rejects(ResourceRequest, {"requires_gpu": "false"})
        self.rejects(TaskDTO, task(reserved_resource="gpu:" + GPU))
        value = TaskDTO.model_validate(task(resource=gpu, reserved_resource=gpu.resource_key))
        self.assertEqual(value.reserved_resource, gpu.resource_key)

    def test_terminal_state_does_not_implicitly_release_reservation(self):
        value = TaskDTO.model_validate(task(state="FAILED", reserved_resource="cpu:heavy"))
        self.assertEqual(value.reserved_resource, "cpu:heavy")

    def test_identifiers_and_counters_are_not_coerced(self):
        self.rejects(TaskDTO, task(id="../task"))
        self.rejects(TaskDTO, task(version=True))
        self.rejects(TaskDTO, task(version="2"))
        self.rejects(TaskDTO, task(version=0))

    def test_times_require_timezone_and_normalize_to_utc(self):
        self.rejects(TaskDTO, task(created_at="2026-12-11T16:00:00"))
        value = TaskDTO.model_validate(task(created_at="2026-12-11T16:00:00+08:00"))
        self.assertEqual(value.created_at, NOW)

    def test_run_lineage_and_pipeline_binding(self):
        self.rejects(RunDTO, run(parent_run_id=RUN))
        self.rejects(RunDTO, run(pipeline_run_id="pipeline-20261211"))
        value = RunDTO.model_validate(run(pipeline_run_id="pipeline-20261211", run_dir="C:/输出/run"))
        self.assertEqual(value.run_dir, "C:/输出/run")

    def test_nested_payload_rejects_nan_infinity_objects_and_nonstring_keys(self):
        for value in (float("nan"), float("inf"), float("-inf"), object(), (1, 2), {1: "value"}):
            with self.subTest(value=type(value)):
                self.rejects(RunDTO, run(input_config={"nested": [value]}))
        value = RunDTO.model_validate(run(input_config={"null": None, "flag": False, "values": [1, 0.1, "中文"]}))
        self.assertEqual(json.loads(value.model_dump_json())["input_config"]["values"], [1, 0.1, "中文"])

    def test_worker_sequence_is_not_database_event_id(self):
        payload = {**attempt(), "source_seq": 1, "type": "metric.batch", "timestamp": NOW, "payload": {"loss": 0.1}}
        self.assertEqual(WorkerEvent.model_validate(payload).source_seq, 1)
        self.rejects(WorkerEvent, dict(payload, event_id=123))
        self.rejects(WorkerEvent, dict(payload, source_seq=0))
        self.rejects(WorkerEvent, dict(payload, type="task.state_changed"))
        self.rejects(WorkerEvent, dict(payload, run_id=None))

    def test_persistent_and_ephemeral_cursor_boundaries(self):
        durable = {"event_id": 7, "type": "task.progress", "task_id": TASK, "run_id": RUN, "timestamp": NOW}
        self.assertFalse(EventEnvelope.model_validate(durable).ephemeral)
        self.rejects(EventEnvelope, dict(durable, event_id=None))
        self.rejects(EventEnvelope, dict(durable, source_seq=3))
        self.rejects(EventEnvelope, dict(durable, type="run.bound", run_id=None))
        ephemeral = {"event_id": None, "type": "resource.sample", "timestamp": NOW, "ephemeral": True}
        self.assertIsNone(EventEnvelope.model_validate(ephemeral).event_id)
        self.rejects(EventEnvelope, dict(ephemeral, event_id=9))
        self.rejects(EventEnvelope, dict(ephemeral, ephemeral=False))

    def test_launch_accepts_space_paths_but_not_arbitrary_execution_fields(self):
        value = LaunchFile.model_validate(launch())
        self.assertIn("项目 空格", value.cwd)
        for key, forbidden in (("argv", ["-c", "arbitrary"]), ("shell", True), ("module", "os"), ("env", {"PYTHONPATH": "outside"})):
            self.rejects(LaunchFile, launch(**{key: forbidden}))
        self.rejects(LaunchFile, launch(cwd="relative/path"))
        self.rejects(LaunchFile, launch(cwd="C:/safe/../outside"))
        self.rejects(LaunchFile, launch(config_digest=None))
        self.rejects(LaunchFile, launch(kind="asset_prepare"))

    def test_identity_preserves_exact_process_create_time(self):
        payload = {**attempt(), "pid": 123, "process_create_time": "134414467421937191", "executable": "C:/Python/python.exe",
                   "cwd": "C:/repo", "launch_digest": DIGEST, "created_at": NOW}
        self.assertEqual(IdentityFile.model_validate(payload).process_create_time, payload["process_create_time"])
        for value in (134414467421937191, "1.3441446742193719e17", "0", str(2**64)):
            self.rejects(IdentityFile, dict(payload, process_create_time=value))
        self.rejects(IdentityFile, dict(payload, pid=True))

    def test_heartbeat_sequence_is_independent_from_event_sequence(self):
        payload = {**attempt(), "pid": 123, "heartbeat_seq": 8, "last_source_seq": 0, "timestamp": NOW}
        value = HeartbeatFile.model_validate(payload)
        self.assertEqual((value.heartbeat_seq, value.last_source_seq), (8, 0))
        self.rejects(HeartbeatFile, dict(payload, heartbeat_seq=0))

    def test_control_start_boundary_force_and_no_pause(self):
        payload = {**attempt(), "request_id": REQUEST, "action": "start", "requested_at": NOW}
        self.assertEqual(ControlFile.model_validate(payload).action, "start")
        self.rejects(ControlFile, dict(payload, mode="boundary", save_checkpoint=False))
        self.rejects(ControlFile, dict(payload, action="pause"))
        self.rejects(ControlFile, dict(payload, action="stop"))
        boundary = dict(payload, action="stop", mode="boundary", save_checkpoint=True)
        self.assertTrue(ControlFile.model_validate(boundary).save_checkpoint)
        self.rejects(ControlFile, dict(boundary, mode="force"))
        self.assertFalse(ControlFile.model_validate(dict(boundary, mode="force", save_checkpoint=False)).save_checkpoint)

    def test_seen_ack_is_not_applied_ack_or_a_terminal_state(self):
        payload = {**attempt(), "request_id": REQUEST, "action": "stop", "stage": "seen", "mode": "boundary", "timestamp": NOW}
        self.assertEqual(ControlAck.model_validate(payload).stage, "seen")
        self.rejects(ControlAck, dict(payload, checkpoint_artifact_id=str(uuid4())))
        self.rejects(ControlAck, dict(payload, mode="force", stage="applied"))
        self.rejects(TaskDTO, task(stop_seen_at=NOW))
        self.rejects(TaskDTO, task(stop_request_id=REQUEST, stop_mode="force", stop_requested_at=NOW, stop_ack_at=NOW))

    def test_success_requires_cleanup_and_no_error(self):
        payload = {**attempt(), "outcome": "success", "finished_at": NOW, "cleanup_complete": True, "final_source_seq": 12,
                   "pipeline_run_id": "pipeline-20261211", "run_dir": "C:/输出/run"}
        self.assertTrue(ResultFile.model_validate(payload).cleanup_complete)
        self.rejects(ResultFile, dict(payload, cleanup_complete=False))
        self.rejects(ResultFile, dict(payload, error={"code": "WRITE_FAILED", "message": "Unable to commit"}))
        self.assertFalse(ResultFile.model_validate(dict(payload, outcome="failed", cleanup_complete=False)).cleanup_complete)

    def test_successful_train_binds_pipeline_run_but_asset_prepare_never_does(self):
        payload = {**attempt(), "outcome": "success", "finished_at": NOW, "cleanup_complete": True, "final_source_seq": 0}
        self.rejects(ResultFile, payload)
        self.assertIsNone(ResultFile.model_validate(dict(payload, outcome="failed")).pipeline_run_id)
        asset = dict(payload, run_id=None)
        self.assertIsNone(ResultFile.model_validate(asset).pipeline_run_id)
        self.rejects(ResultFile, dict(asset, pipeline_run_id="unowned", run_dir="C:/输出/unowned"))

    def test_worker_files_require_explicit_version_but_api_dto_can_default(self):
        self.assertEqual(TaskDTO.model_validate(task()).schema_version, 1)
        payload = launch()
        del payload["schema_version"]
        self.rejects(LaunchFile, payload)
        for name, schema in protocol_schemas().items():
            if name not in {"task", "run", "event"}:
                self.assertIn("schema_version", schema["required"], name)
        with self.assertRaises(ValidationError):
            WorkerEvent.model_validate_json(json.dumps({"task_id": TASK, "run_id": RUN,
                "attempt_nonce": NONCE, "source_seq": 1, "type": "worker.ready", "timestamp": NOW}))

    def test_cancelled_result_requires_applied_request_and_cleanup(self):
        payload = {**attempt(), "outcome": "cancelled", "finished_at": NOW, "cleanup_complete": True, "final_source_seq": 5}
        self.rejects(ResultFile, payload)
        acknowledged = dict(payload, stop_request_id=REQUEST, stop_ack_at=NOW)
        self.assertEqual(ResultFile.model_validate(acknowledged).stop_request_id, REQUEST)
        self.rejects(ResultFile, dict(acknowledged, cleanup_complete=False))

    def test_schema_catalog_and_import_do_not_load_training_modules(self):
        schemas = protocol_schemas()
        self.assertEqual(set(schemas), {"task", "run", "event", "worker_event", "launch", "identity", "heartbeat", "control", "control_ack", "result"})
        self.assertEqual(schemas["launch"]["additionalProperties"], False)
        self.assertEqual(schemas["launch"]["properties"]["schema_version"]["const"], 1)
        root = Path(__file__).resolve().parents[1]
        script = "import sys; from workbench.contracts import protocol_schemas; protocol_schemas(); assert not any(n == 'torch' or n.startswith('torch.') or n == 'src' or n.startswith('src.') for n in sys.modules)"
        result = subprocess.run([sys.executable, "-B", "-c", script], cwd=root, text=True, capture_output=True, timeout=15)
        self.assertEqual(result.returncode, 0, result.stderr)


if __name__ == "__main__":
    unittest.main()
