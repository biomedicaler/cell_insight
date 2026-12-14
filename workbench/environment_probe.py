"""Short-helper environment observations, without weight loading or inference."""
import ctypes
import importlib.metadata
import importlib.util
import os
from pathlib import Path
import shutil
import sys
import tempfile
from uuid import UUID

from .input_files import local_path, read_file


def memory_available():
    if os.name != "nt":
        return None
    class Memory(ctypes.Structure):
        _fields_ = [("length", ctypes.c_ulong), ("load", ctypes.c_ulong)] + [
            (name, ctypes.c_ulonglong) for name in ("total", "available", "page_total", "page_available", "virtual_total", "virtual_available", "extended")]
    value = Memory()
    value.length = ctypes.sizeof(value)
    if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(value)):
        return None
    return value.available


def output_probe(value, *, exclusive=False, minimum_free=64 * 1024 * 1024):
    target = local_path(value)
    if target.exists() and (not target.is_dir() or (exclusive and next(target.iterdir(), None) is not None)):
        raise ValueError("Output target conflicts with existing content")
    existing = target
    while not existing.exists():
        existing = existing.parent
    if not existing.is_dir():
        raise ValueError("Output ancestor is not a directory")
    free = shutil.disk_usage(existing).free
    if free < minimum_free:
        raise ValueError("Output disk is below the minimum free space budget")
    # A bounded, uniquely named file verifies real write permission. It is not
    # a training output or a reservation and never overwrites an existing file.
    with tempfile.TemporaryFile(prefix=".cellinsight-preflight-", dir=existing) as handle:
        handle.write(b"preflight")
        handle.flush()
        os.fsync(handle.fileno())
    return {"path": str(target), "checked_ancestor": str(existing), "free_bytes": free,
            "write_probe": True, "minimum_free_bytes": minimum_free}


def probe_environment(config, workspace, trusted_weight_paths=(), *, managed_resume=False):
    errors, warnings, unverified = [], [], []
    packages = {}
    modules = {"torch": "torch", "numpy": "numpy", "pandas": "pandas", "scipy": "scipy",
               "cv2": "opencv-python-headless", "PIL": "Pillow", "tifffile": "tifffile", "yaml": "PyYAML", "tqdm": "tqdm"}
    if config["model"]["name"] == "cellpose":
        modules.update(fastremap="fastremap", fill_voids="fill-voids")
        net = str(config["model"]["net_type"]).lower()
        if net == "hiera_sam":
            modules["sam2"] = "SAM-2"
        elif net in {"dino", "dino_v3", "cpdino", "cellpose_dino"}:
            modules["dinov3"] = "dinov3"
        else:
            modules["segment_anything"] = "segment-anything"
    if config["training"]["lora"]["enabled"]:
        modules["peft"] = "peft"
    if config["wandb"]["enabled"]:
        modules["wandb"] = "wandb"
    for module, distribution in modules.items():
        try:
            present = importlib.util.find_spec(module) is not None
            try:
                version = importlib.metadata.version(distribution)
            except importlib.metadata.PackageNotFoundError:
                version = None
            packages[module] = {"present": present, "version": version}
            if not present:
                errors.append({"code": "DEPENDENCY_MISSING", "module": module})
            elif version is None:
                unverified.append({"code": "PACKAGE_VERSION_UNKNOWN", "module": module})
        except (ImportError, ValueError, OSError):
            errors.append({"code": "DEPENDENCY_QUERY_FAILED", "module": module})
    resource = {"requires_gpu": False, "gpu_uuid": None}
    device = {"requested": config["device"], "visible": False}
    wait_reasons = []
    try:
        import torch
        selected = config["device"]
        if selected == "cpu":
            device["visible"] = True
        elif selected.startswith("cuda"):
            index = int(selected.split(":")[1]) if ":" in selected else 0
            if not torch.cuda.is_available() or index >= torch.cuda.device_count():
                errors.append({"code": "DEVICE_UNAVAILABLE"})
            else:
                properties = torch.cuda.get_device_properties(index)
                gpu_uuid = str(UUID(str(properties.uuid).removeprefix("GPU-")))
                resource = {"requires_gpu": True, "gpu_uuid": gpu_uuid}
                free, total = torch.cuda.mem_get_info(index)
                device.update(visible=True, gpu_uuid=gpu_uuid, name=properties.name, free_bytes=free, total_bytes=total)
                if free < total * .9:
                    warnings.append({"code": "GPU_MEMORY_IN_USE", "message": "Current memory use is an observation, not a peak training memory estimate."})
                from .processes.locks import ResourceLock
                lock = ResourceLock("gpu:" + gpu_uuid)
                if lock.acquire():
                    abandoned = lock.abandoned
                    lock.release()
                    if abandoned:
                        wait_reasons.append("GPU_RECONCILIATION_REQUIRED")
                        unverified.append({"code": "ABANDONED_GPU_LOCK_REQUIRES_RECONCILIATION"})
                else:
                    wait_reasons.append("GPU_BUSY")
        else:
            errors.append({"code": "DEVICE_UNSUPPORTED_ON_WINDOWS"})
    except Exception:
        errors.append({"code": "DEVICE_QUERY_FAILED"})
    outputs = []
    for value, exclusive in [(workspace, False), (config["experiment"]["output_dir"], False),
        (config["checkpoint"]["save_dir"], True), (config["logging"]["log_dir"], True),
        (config["inference"]["output_dir"] if config["inference"]["run_after_train"] else None, True)]:
        if value:
            try:
                outputs.append(output_probe(value, exclusive=exclusive))
            except (ValueError, OSError):
                errors.append({"code": "OUTPUT_UNAVAILABLE_OR_CONFLICT", "path": str(value)})
    trusted = {os.path.normcase(str(local_path(path))) for path in trusted_weight_paths}
    weights = []
    candidates = [("model.pretrained_model", config["model"].get("pretrained_model")),
                  ("model.hiera_checkpoint", config["model"].get("hiera_checkpoint"))]
    resume = config["checkpoint"]["load_checkpoint"]
    if resume["enabled"] and not managed_resume:
        candidates.append(("checkpoint.load_checkpoint.path", resume["path"]))
        errors.append({"code": "RESUME_REQUIRES_PIN", "message": "Use the selected checkpoint pin and managed Run resume endpoint."})
    if config["inference"]["ensemble"]["enabled"]:
        candidates.append(("inference.ensemble.model1_path", config["inference"]["ensemble"]["model1_path"]))
    if config["inference"]["run_after_train"]:
        candidates.append(("inference.checkpoint_path", config["inference"]["checkpoint_path"]))
    for field, value in candidates:
        if not value:
            continue
        try:
            path = Path(value)
            if not path.is_absolute():
                # A relative builtin name is not resolved by downloading or
                # guessing a model cache. Select its existing local file.
                errors.append({"code": "LOCAL_WEIGHT_PATH_REQUIRED", "field": field})
                continue
            path = local_path(path)
            if os.path.normcase(str(path)) not in trusted:
                errors.append({"code": "WEIGHT_TRUST_REQUIRED", "field": field, "path": str(path)})
                continue
            evidence, _ = read_file(path, limit=8 * 1024 ** 3)
            weights.append({**evidence, "field": field, "trust": "explicit_local_path", "deserialized": False})
        except (ValueError, OSError):
            errors.append({"code": "WEIGHT_UNREADABLE", "field": field})
    try:
        ram = memory_available()
    except (OSError, AttributeError):
        ram = None
    if ram is None:
        unverified.append({"code": "RAM_QUERY_UNAVAILABLE"})
    unverified += [{"code": code} for code in ("MODEL_CONSTRUCTION_AND_WEIGHT_SHAPES", "IMAGE_FLOW_DECODING_AND_DIMENSIONS", "PEAK_TRAINING_MEMORY", "OPTIONAL_PACKAGE_RUNTIME_IMPORTS")]
    return {"errors": errors, "warnings": warnings, "unverified": unverified, "wait_reasons": wait_reasons,
            "python": {"executable": str(Path(sys.executable).resolve()), "version": sys.version.split()[0]},
            "packages": packages, "device": device, "resource": resource, "ram_available_bytes": ram,
            "outputs": outputs, "weights": weights}
