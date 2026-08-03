"""Cached TTA mask inference for stability scoring."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

import pandas as pd
from tqdm import tqdm

from .inference import AsyncMaskSaver, CellposeInferenceEngine, iter_batches, iter_prefetched
from .mask_cache import mask_suffix, tta_mask_path
from .stability import TTA_REGISTRY
from .utils import read_image_grayscale, save_table

logger = logging.getLogger(__name__)


def run_tta_inference(
    metadata_df: pd.DataFrame,
    masks_dir: Union[str, Path],
    output_parquet: Union[str, Path],
    cfg: Dict[str, Any],
    force: bool = False,
    engine: Optional[CellposeInferenceEngine] = None,
) -> pd.DataFrame:
    """Run and cache each configured TTA mask exactly once."""
    output_parquet = Path(output_parquet)
    masks_dir = Path(masks_dir)
    stab_cfg = cfg.get("stability", {})
    inf_cfg = cfg.get("inference", {})
    suffix = mask_suffix(cfg)
    cache_version = stab_cfg.get("cache_version")

    if not stab_cfg.get("enabled", False):
        logger.info("TTA inference disabled because stability.enabled is false")
        result = pd.DataFrame(columns=[
            "image_id", "transform_name", "stability_cache_version",
            "mask_path", "inference_status", "error_message",
        ])
        save_table(result, output_parquet)
        return result

    transforms = stab_cfg.get("tta_transforms", list(TTA_REGISTRY.keys()))
    read_workers = inf_cfg.get("read_workers", 4)
    read_prefetch = inf_cfg.get("read_prefetch", 16)
    save_workers = inf_cfg.get("save_workers", 2)
    save_queue_size = inf_cfg.get("save_queue_size", 32)
    image_batch_size = inf_cfg.get("image_batch_size", 4)
    skip_existing = inf_cfg.get("skip_existing", True)
    infer_engine = engine or CellposeInferenceEngine(cfg)
    saver: Optional[AsyncMaskSaver] = None
    records: List[Dict[str, Any]] = []

    for transform_name in transforms:
        transform = TTA_REGISTRY.get(transform_name)
        if transform is None:
            logger.warning("Unknown TTA transform, skipping: %s", transform_name)
            continue

        pending_rows: List[Dict[str, Any]] = []
        for _, row in metadata_df.iterrows():
            out_path = tta_mask_path(
                masks_dir,
                transform_name,
                row,
                suffix=suffix,
                cache_version=cache_version,
            )
            record = {
                "image_id": row["image_id"],
                "transform_name": transform_name,
                "stability_cache_version": cache_version or "legacy",
                "mask_path": str(out_path),
                "inference_status": "pending",
                "error_message": "",
            }
            if skip_existing and out_path.exists() and not force:
                record["inference_status"] = "skipped_existing"
                records.append(record)
            else:
                pending_rows.append({"row": row.to_dict(), "record": record, "mask_path": out_path})

        def _load_transform(task: Dict[str, Any]) -> Dict[str, Any]:
            loaded = dict(task)
            try:
                image = read_image_grayscale(loaded["row"]["file_path"])
                loaded["image"] = transform(infer_engine.preprocess_array(image))
            except Exception as exc:
                loaded["load_error"] = str(exc)
            return loaded

        progress = tqdm(
            total=len(pending_rows),
            desc=f"TTA inference: {transform_name}",
            mininterval=stab_cfg.get("progress_mininterval", 30),
            miniters=stab_cfg.get("progress_miniters", 20),
        )
        prefetched = iter_prefetched(pending_rows, _load_transform, read_workers, read_prefetch)
        for task_batch in iter_batches(prefetched, image_batch_size):
            if saver is None:
                saver = AsyncMaskSaver(infer_engine, save_workers, save_queue_size)

            valid_tasks = [task for task in task_batch if not task.get("load_error")]
            for task in task_batch:
                if task.get("load_error"):
                    task["record"]["inference_status"] = "failed"
                    task["record"]["error_message"] = task["load_error"]

            grouped: Dict[tuple, List[Dict[str, Any]]] = {}
            for task in valid_tasks:
                grouped.setdefault(task["image"].shape, []).append(task)

            for same_shape_tasks in grouped.values():
                try:
                    masks = infer_engine.predict_preprocessed_arrays(
                        [task["image"] for task in same_shape_tasks]
                    )
                    for task, mask in zip(same_shape_tasks, masks):
                        saver.submit(task["mask_path"], mask)
                        task["record"]["inference_status"] = "success"
                except Exception as batch_exc:
                    logger.debug("TTA batch inference failed, retrying individually: %s", batch_exc)
                    for task in same_shape_tasks:
                        try:
                            mask = infer_engine.predict_preprocessed_array(task["image"])
                            saver.submit(task["mask_path"], mask)
                            task["record"]["inference_status"] = "success"
                        except Exception as exc:
                            task["record"]["inference_status"] = "failed"
                            task["record"]["error_message"] = str(exc)

            records.extend(task["record"] for task in task_batch)
            for task in task_batch:
                task.pop("image", None)
            progress.update(len(task_batch))
        progress.close()

    if saver is not None:
        saver.close()

    result = pd.DataFrame(records)
    save_table(result, output_parquet)
    logger.info(
        "TTA inference complete: cached=%d failed=%d",
        result["inference_status"].isin(["success", "skipped_existing"]).sum(),
        (result["inference_status"] == "failed").sum(),
    )
    return result
