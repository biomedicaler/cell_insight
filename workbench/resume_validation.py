"""Checkpoint inspection inside bounded preflight helper / resource-owning Worker.

Never import torch in the API process. Restricted weights-only loading is used
for inspection; legacy pickle-only records are rejected, not silently resumed.
"""
from pathlib import Path

from src.training.checkpoint_bundle import safe_path, verify_bundle


def inspect_resume(config, workspace, resume):
    from .paths import WorkspacePaths
    from src.utils.config import validate_resume_config
    import torch
    manifest_path = WorkspacePaths(workspace).resolve(resume["manifest_path"], for_write=True)
    manifest = verify_bundle(manifest_path, expected_sha256=resume["sha256"])
    if manifest["kind"] != "checkpoint" or manifest["version"] != resume["version"] or manifest["entrypoint"] != resume["entrypoint"]:
        raise ValueError("Selected checkpoint bundle identity changed")
    entry = safe_path(manifest_path.parent, manifest["entrypoint"])
    load = config["checkpoint"]["load_checkpoint"]
    full = resume["mode"] == "full"
    expected = {"enabled": True, "load_weight": True, "load_optimizer": full, "load_lr_scheduler": full, "resume_epoch": full}
    if any(load.get(key) != value for key, value in expected.items()) or Path(load["path"]) != manifest_path.parent / manifest["entrypoint"]:
        raise ValueError("Resume mode/path differs from its selected artifact")
    checkpoint = torch.load(entry, map_location="cpu", weights_only=True)
    if not isinstance(checkpoint, dict):
        raise ValueError("Checkpoint payload must be a mapping")
    if checkpoint.get("commit_version") != manifest["version"]:
        raise ValueError("Legacy/uncommitted checkpoint cannot claim a managed bundle")
    saved = checkpoint.get("additional_info", {}).get("config")
    if not isinstance(saved, dict) or not saved:
        raise ValueError("Managed resume requires saved model/configuration identity")
    # Architecture and adapter identity must agree even for a new optimizer.
    for key in ("model", "pipeline"):
        old, new = dict(saved[key]), dict(config[key])
        for weight_path in ("pretrained_model", "hiera_checkpoint"):
            old.pop(weight_path, None)
            new.pop(weight_path, None)
        if old != new:
            raise ValueError("Resume architecture conflicts at " + key)
    if saved["training"]["lora"] != config["training"]["lora"] or bool(checkpoint.get("use_lora")) != manifest["use_lora"]:
        raise ValueError("Resume LoRA configuration conflicts")
    members = {item["path"] for item in manifest["files"]}
    if manifest["use_lora"]:
        if checkpoint.get("lora_dir") != "adapter" or checkpoint.get("base_state") != "base_state.pth":
            raise ValueError("LoRA checkpoint references unsupported bundle members")
    elif not isinstance(checkpoint.get("model_state_dict"), dict) or not checkpoint["model_state_dict"]:
        raise ValueError("Checkpoint has no model state")
    epoch = checkpoint.get("epoch")
    if type(epoch) is not int or epoch < 0:
        raise ValueError("Invalid checkpoint epoch")
    if full:
        validate_resume_config(config, saved, True, True)
        if config["training"]["epochs"] <= epoch + 1:
            raise ValueError("Target epochs must exceed the next resumed epoch index")
        optimizer = checkpoint.get("optimizer_state_dict")
        if not isinstance(optimizer, dict) or not isinstance(optimizer.get("state"), dict) or not optimizer.get("param_groups"):
            raise ValueError("Full resume requires optimizer state")
        if config["lr_scheduler"]["enabled"] and not isinstance(checkpoint.get("lr_scheduler_state_dict"), dict):
            raise ValueError("Full resume requires scheduler state")
        state = checkpoint.get("additional_info", {}).get("training_state")
        required = {"global_step", "best_metric", "patience_counter", "checkpoint_best_metric", "best_checkpoint_path",
                    "train_loss_history", "val_loss_history", "scaler", "python_rng", "numpy_rng", "torch_rng", "cuda_rng", "loader_rng"}
        if not isinstance(state, dict) or not required <= state.keys():
            raise ValueError("Full resume requires complete training/RNG state")
        if any(type(state[key]) is not int or state[key] < 0 for key in ("global_step", "patience_counter")):
            raise ValueError("Invalid full resume training counters")
        import random
        import numpy as np
        random.Random().setstate(state["python_rng"])
        rng = state["numpy_rng"]
        np.random.RandomState().set_state((rng["bit_generator"], np.asarray(rng["keys"], dtype=np.uint32), rng["pos"], rng["has_gauss"], rng["cached_gaussian"]))
        for key in ("torch_rng", "loader_rng"):
            torch.Generator().set_state(state[key])
        if config["device"].startswith("cuda") and not state["cuda_rng"]:
            raise ValueError("CUDA full resume requires saved CUDA RNG state")
        if (config["device"].startswith("cuda") and config["training"].get("use_amp") and
                not config["training"].get("use_bfloat16") and not isinstance(state["scaler"], dict)):
            raise ValueError("AMP full resume requires scaler state")
        best = state["best_checkpoint_path"]
        if best and (best not in members or not safe_path(manifest_path.parent, best).is_file()):
            raise ValueError("Full resume best checkpoint is outside the verified bundle")
    verify_bundle(manifest_path, expected_sha256=resume["sha256"])
    return {"mode": resume["mode"], "saved_epoch": epoch, "next_epoch": epoch + 1 if full else 0,
            "saved_global_step": checkpoint.get("additional_info", {}).get("training_state", {}).get("global_step"),
            "artifact_id": resume["artifact_id"], "sha256": resume["sha256"], "version": resume["version"],
            "state_checked": True, "model_shape_runtime": "UNVERIFIED_UNTIL_STRICT_LOAD"}
