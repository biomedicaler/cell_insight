"""Fixed training adapter. Imported only inside the resource-owning Worker.

No alternate training loop, arbitrary executable, network weight resolver or
SQLite writer is exposed here. All managed mutations are recorded separately
from the original configuration and explicit overrides.
"""
from copy import deepcopy
import json
from pathlib import Path
from uuid import UUID
import yaml

from ..input_files import digest
from ..input_snapshots import SnapshotStore


def prepare_config(context):
    from ..preflight import PreflightService
    from ..preflight_helper import revision
    from ..configuration.resolution import resolve_document
    from src.utils.config import ResolvedConfig, get_path, set_path, validate_config
    from src.training.checkpoint_bundle import file_info
    from src.utils.atomic_files import atomic_write

    payload = context.submission
    identifier = payload["input_snapshot"]["preparation_id"]
    record = SnapshotStore(context.files.workspace).get(identifier)
    expected = PreflightService(context.files.workspace).submission(identifier,
        experiment_id=payload["experiment_id"], priority=payload["priority"]).model_dump(mode="json")
    if any(payload.get(key) != value for key, value in expected.items()):
        raise ValueError("Frozen training submission differs from its preparation")
    if record["result"]["report"]["preflight_revision"] != revision():
        raise ValueError("Training code changed since preflight")
    resolved = resolve_document(record["configuration"])
    if (not resolved["valid"] or resolved["config_digest"] != context.launch.config_digest or
            resolved["resolved_config"] != payload["resolved_config"]):
        raise ValueError("Authoritative configuration changed since preflight")
    if payload["resolved_config"]["checkpoint"]["load_checkpoint"]["enabled"] and not record.get("resume"):
        raise ValueError("Managed resume requires verified frozen resume input")
    config = ResolvedConfig(deepcopy(resolved["resolved_config"]), supplied=resolved["authored"],
        overrides=resolved["canonical_overrides"], source="workbench:" + identifier,
        input_bytes=(record["configuration"]["yaml_text"].encode("utf-8") if record["configuration"].get("yaml_text") is not None else
                     yaml.safe_dump(resolved["authored"], allow_unicode=True, sort_keys=False).encode("utf-8")))
    if payload["resource"] != context.launch.resource.model_dump(mode="json"):
        raise ValueError("Training resource differs from launch")
    import torch
    if config["device"] == "cpu":
        if context.launch.resource.requires_gpu:
            raise ValueError("CPU training cannot take a GPU resource")
    elif config["device"].startswith("cuda"):
        index = int(config["device"].split(":")[1]) if ":" in config["device"] else 0
        actual = str(UUID(str(torch.cuda.get_device_properties(index).uuid).removeprefix("GPU-")))
        if not context.launch.resource.requires_gpu or context.launch.resource.gpu_uuid != actual:
            raise ValueError("CUDA device no longer matches the reserved GPU identity")
    else:
        raise ValueError("Unsupported Worker training device")

    before = deepcopy(dict(config))
    managed = {"experiment.output_dir": str(context.files.path("pipeline_runs"))}
    if record.get("resume"):
        from ..resume_validation import inspect_resume
        from src.training.checkpoint_bundle import read_manifest, safe_path, verify_bundle
        from src.utils.atomic_files import atomic_bytes
        from src.utils.local_paths import io_path
        resume = record["resume"]
        inspect_resume(config, context.files.workspace.root, resume)
        source = context.files.workspace.resolve(resume["manifest_path"], for_write=True)
        manifest, raw = read_manifest(source)
        destination = context.files.path("resume_input")
        io_path(destination).mkdir(exist_ok=False)
        for item in manifest["files"]:
            target = safe_path(destination, item["path"])
            target.parent.mkdir(parents=True, exist_ok=True)
            def copy_resume(stream, item=item):
                observed = file_info(safe_path(source.parent, item["path"]), copy_to=stream, tick=context.poll_controls)
                if observed != {key: item[key] for key in ("size_bytes", "sha256")}:
                    raise ValueError("Pinned resume member changed during copy")
            atomic_write(target, copy_resume)
        atomic_bytes(destination / "manifest.json", raw)
        verify_bundle(destination / "manifest.json", expected_sha256=resume["sha256"])
        verify_bundle(source, expected_sha256=resume["sha256"])
        managed["checkpoint.load_checkpoint.path"] = str(destination / manifest["entrypoint"])
    for section, key in (("checkpoint", "save_dir"), ("logging", "log_dir"), ("inference", "output_dir"),
                         ("evaluation", "output_dir"), ("export", "output_dir")):
        managed[f"{section}.{key}"] = None  # create_run allocates each inside its unique directory
    for manifest in record["result"]["datasets"]["manifests"]:
        field = "csv.csv_path" if manifest["role"] == "primary" else "csv.secondary_csv"
        managed[field] = str(context.files.workspace.resolve(manifest["snapshot_path"], must_exist=True, for_write=True))
    # Original data_root is retained. A snapshot CSV must not reinterpret its
    # relative sample paths against the inputs/ or attempt/ directory.
    for index, weight in enumerate(payload["input_snapshot"]["weights"]):
        if get_path(config, weight["field"]) != weight["path"]:
            raise ValueError("Weight evidence differs from its configured path")
        destination = context.files.path(f"weights/{index}{Path(weight['path']).suffix}")
        destination.parent.mkdir(parents=True, exist_ok=True)
        expected_file = {key: weight[key] for key in ("size_bytes", "sha256")}
        def copy(stream):
            observed = file_info(Path(weight["path"]), copy_to=stream, tick=context.poll_controls)
            if observed != expected_file:
                raise ValueError("Trusted weight changed since preflight")
        atomic_write(destination, copy)
        managed[weight["field"]] = str(destination)
    for field, value in managed.items():
        set_path(config, field, value)
    validate_config(config, payload["model_name"], "train")
    metadata = {"schema_version": 1, "submission_config_digest": context.launch.config_digest,
        "input_config": deepcopy(payload["input_config"]), "provenance": deepcopy(payload["provenance"]),
        "input_snapshot": deepcopy(payload["input_snapshot"]), "submitted_resolved_config": before,
        "managed_diff": [], "task_id": context.launch.task_id, "run_id": context.launch.run_id,
        "attempt_nonce": context.launch.attempt_nonce}
    # Called after create_run fills the previously null output paths and W&B name.
    def bound(directory, effective):
        metadata["managed_diff"] = [{"path": field, "before": get_path(before, field), "after": get_path(effective, field)}
            for field in (*managed, "wandb.name") if get_path(before, field) != get_path(effective, field)]
        metadata["effective_config_digest"] = digest(dict(effective))
        context.bind_run(directory)
    return config, metadata, bound


def train(context):
    from src.training.execution_hooks import ExecutionControl, StopRequest
    from src.training.runner import run_training
    from src.training.checkpoint_bundle import verify_bundle
    from src.utils.local_paths import io_path

    context.set_phase("initializing")
    config, metadata, bound = prepare_config(context)
    commits = {}
    def source():
        request = context.poll_controls()
        return StopRequest(request.request_id, request.requested_at, request.save_checkpoint) if request else None
    def sink(kind, payload):
        if kind == "task.progress" and payload.get("phase") in {"training", "validating", "predicting", "stopping", "finalizing"}:
            context.set_phase(payload["phase"])
        event = context.emit(kind, payload)
        if kind == "artifact.committed":
            commits[payload["artifact_id"]] = dict(payload)
        return event
    control = ExecutionControl(source, sink)
    report = run_training(config, control=control, sink=sink, on_run_created=bound, run_metadata=metadata)
    result = report["results"]
    directory = Path(report["run_dir"])
    if result.get("outcome") == "cancelled":
        receipt = result["stop"]
        persisted = json.loads(io_path(directory / "stop_receipt.json").read_text(encoding="utf-8"))
        if persisted != receipt or control.applied is None or control.applied.to_dict() != receipt:
            raise ValueError("Pipeline stop receipt differs from its durable evidence")
        if receipt["checkpoint_status"] == "saved":
            commit = commits.get(receipt["checkpoint_artifact_id"])
            if commit is None:
                raise ValueError("Stop checkpoint has no committed event")
            manifest_path = Path(commit["path"])
            manifest_path.relative_to(directory)
            manifest = verify_bundle(manifest_path, expected_sha256=commit["sha256"])
            if (receipt["checkpoint_artifact_id"] != str(UUID(hex=manifest["version"])) or
                    Path(receipt["checkpoint_path"]) != manifest_path.parent / manifest["entrypoint"]):
                raise ValueError("Stop checkpoint identity differs from its committed bundle")
        elif receipt["checkpoint_path"] is not None or receipt["checkpoint_artifact_id"] is not None:
            raise ValueError("A stop without saving cannot claim a new checkpoint")
        # This raises only after report persistence and runner cleanup. It is
        # never called from the epoch callback or inside the training loop.
        context.apply_pipeline_stop(receipt, checkpoint_enabled=config["checkpoint"]["enabled"],
                                    epochs_trained=result["epochs_trained"])
        raise RuntimeError("Worker cancellation acknowledgement unexpectedly returned")
    return {**context.binding, "completion_reason": "completed"}
