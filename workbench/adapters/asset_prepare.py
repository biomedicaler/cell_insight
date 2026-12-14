"""CPU-only, no deserialization: copy, verify, publish, then emit evidence."""
import hashlib
import os
from pathlib import Path
from uuid import uuid4

from src.training.checkpoint_bundle import (FORMAT, commit_manifest, file_info,
                                           read_manifest, safe_path, verify_bundle)
from src.utils.atomic_files import atomic_write, atomic_bytes
from ..artifacts import AssetInput
from ..input_files import local_path


def prepare(context):
    request = AssetInput.model_validate(context.submission["input"])
    if context.launch.kind != "asset_prepare" or context.launch.resource.resource_key != "cpu:heavy":
        raise ValueError("Asset preparation requires a CPU task")
    def tick():
        stop = context.poll_controls()
        if stop is not None:
            if stop.save_checkpoint:
                raise ValueError("An asset task cannot save a training checkpoint")
            context.apply_stop(stop)
    tick()
    source = local_path(request.source)
    context.set_phase("initializing")
    workspace = context.files.workspace
    relative = f"artifacts/pins/{context.launch.task_id}/{context.launch.attempt_nonce}"
    final = workspace.resolve(relative, for_write=True)
    if final.exists():
        raise ValueError("A published pin cannot be overwritten")
    final.parent.mkdir(parents=True, exist_ok=True)
    pending = final.with_name(".pending-" + context.launch.attempt_nonce)
    pending.mkdir()  # No restart overwrite; an ambiguous attempt is not retried.
    if request.mode == "bundle":
        manifest = verify_bundle(source, expected_sha256=request.expected_sha256, tick=tick)
        _, original = read_manifest(source)
        for item in manifest["files"]:
            target = safe_path(pending, item["path"])
            target.parent.mkdir(parents=True, exist_ok=True)
            def copy(stream, item=item):
                observed = file_info(safe_path(source.parent, item["path"]), copy_to=stream, tick=tick)
                if observed != {key: item[key] for key in ("size_bytes", "sha256")}:
                    raise ValueError("Source changed during pin")
            atomic_write(target, copy)
        atomic_bytes(pending / "manifest.json", original)
        verify_bundle(source, expected_sha256=request.expected_sha256, tick=tick)
        verify_bundle(pending / "manifest.json", expected_sha256=request.expected_sha256, tick=tick)
    else:
        before = file_info(source, tick=tick)
        if before["sha256"] != request.expected_sha256:
            raise ValueError("Selected weight version changed")
        def copy(stream):
            if file_info(source, copy_to=stream, tick=tick) != before:
                raise ValueError("Weight changed during copy")
        atomic_write(pending / "weights.bin", copy)
        if file_info(source, tick=tick) != before or file_info(pending / "weights.bin", tick=tick) != before:
            raise ValueError("Weight version changed")
        manifest = commit_manifest(pending, version=uuid4().hex, entrypoint="weights.bin", kind="weights",
                                   runtime_compatibility="UNVERIFIED")
    tick()  # Last cancellable boundary; publication itself is not interrupted.
    pending.rename(final)
    path = final / "manifest.json"
    info = file_info(path)
    context.emit("artifact.committed", {"artifact_id": str(uuid4()), "kind": manifest["kind"],
        "logical_name": manifest["entrypoint"], "version": manifest["version"], "path": relative + "/manifest.json",
        **info, "media_type": "application/json", "bundle_manifest": {"format": FORMAT},
        "metadata": {"source_kind": "external" if request.source_artifact_id is None else "artifact",
                     "source_ref": request.source, "source_sha256": request.expected_sha256,
                     "source_artifact_id": request.source_artifact_id}})
    # The caller owns ExecutionResult, including when worker.py runs as
    # __main__; importing a second copy would create a different Python class.
    return {"completion_reason": "asset_bundle_pinned"}
