"""Cellpose-SAM inference interface for data_engine_workflow."""

from __future__ import annotations

import logging
import copy
from collections import deque
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, Iterator, List, Optional, Union

import numpy as np
import pandas as pd
import tifffile
from tqdm import tqdm

from .mask_cache import base_mask_path, mask_suffix, resolve_base_mask_path
from .utils import ensure_dir, save_table

logger = logging.getLogger(__name__)


def iter_prefetched(
    items: Iterable[Any],
    load_fn: Callable[[Any], Any],
    max_workers: int,
    prefetch: int,
) -> Iterator[Any]:
    """Load a bounded number of upcoming items on CPU while GPU inference runs."""
    if max_workers <= 0:
        for item in items:
            yield load_fn(item)
        return

    iterator = iter(items)
    pending: deque[Future] = deque()
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        for _ in range(max(prefetch, max_workers)):
            try:
                pending.append(executor.submit(load_fn, next(iterator)))
            except StopIteration:
                break
        while pending:
            yield pending.popleft().result()
            try:
                pending.append(executor.submit(load_fn, next(iterator)))
            except StopIteration:
                pass


def iter_batches(items: Iterable[Any], batch_size: int) -> Iterator[List[Any]]:
    """Yield bounded batches from an iterator."""
    batch: List[Any] = []
    for item in items:
        batch.append(item)
        if len(batch) >= max(batch_size, 1):
            yield batch
            batch = []
    if batch:
        yield batch


class AsyncMaskSaver:
    """Bounded asynchronous mask writer so GPU work is not blocked by disk I/O."""

    def __init__(self, engine: "CellposeInferenceEngine", max_workers: int, max_pending: int):
        self.engine = engine
        self.executor = ThreadPoolExecutor(max_workers=max(max_workers, 1))
        self.max_pending = max(max_pending, 1)
        self.pending: deque[Future] = deque()

    def submit(self, mask_path: Path, mask: np.ndarray) -> None:
        self.pending.append(self.executor.submit(self.engine.save_mask, mask, mask_path))
        if len(self.pending) >= self.max_pending:
            self.pending.popleft().result()

    def close(self) -> None:
        while self.pending:
            self.pending.popleft().result()
        self.executor.shutdown(wait=True)


class CellposeInferenceEngine:
    """Wrapper around Cellpose-SAM inference, with optional lazy model loading."""

    def __init__(self, cfg: Dict[str, Any], project_root: Optional[Path] = None):
        self.cfg = cfg.get("inference", cfg)
        self.project_root = project_root or Path(__file__).resolve().parent.parent
        self.pipeline = None
        self.model = None
        self._loaded = False

    def _load_pipeline(self) -> None:
        if self._loaded:
            return
        try:
            import torch
            import yaml

            from src.models.registry import ModelRegistry
            # Trigger decorator registration
            import src.models.cellpose.model  # noqa: F401
            import src.pipeline.cellpose.new_cellpose_pipeline  # noqa: F401
            import src.pipeline.cellpose.cellpose_pipeline_v2  # noqa: F401

            config_path = self.project_root / self.cfg.get(
                "cellpose_config", "configs/cellpose_sam2.yaml"
            )
            with open(config_path, "r", encoding="utf-8") as f:
                full_cfg = yaml.safe_load(f)

            runtime_cfg = copy.deepcopy(full_cfg)
            runtime_cfg["data"] = {}
            pipeline_type = self.cfg.get("pipeline_type") or runtime_cfg.get("pipeline", {}).get(
                "type", "cellpose_v2"
            )
            self.pipeline = ModelRegistry.create_pipeline(pipeline_type, runtime_cfg)
            if not hasattr(self.pipeline, "_compute_masks"):
                logger.warning(
                    "Pipeline %s has no _compute_masks; falling back to cellpose_v2",
                    pipeline_type,
                )
                pipeline_type = "cellpose_v2"
                runtime_cfg.setdefault("pipeline", {})["type"] = pipeline_type
                self.pipeline = ModelRegistry.create_pipeline(pipeline_type, runtime_cfg)

            model_name = full_cfg.get("model", {}).get("name", "CellposeModel")
            model_key = "cellpose" if "cellpose" in model_name.lower() else model_name
            model_cfg = copy.deepcopy(full_cfg.get("model", full_cfg))
            requested_device = str(model_cfg.get("device", "cuda"))
            if requested_device == "cuda" and not torch.cuda.is_available():
                requested_device = "cpu"
            model_cfg["device"] = requested_device
            try:
                self.model = ModelRegistry.create_model(model_key, model_cfg)
            except ValueError:
                self.model = ModelRegistry.create_model("cellpose", model_cfg)

            self.pipeline.model = self.model

            ckpt = self.cfg.get("checkpoint_path")
            if not ckpt:
                load_cfg = full_cfg.get("checkpoint", {}).get("load_checkpoint", {})
                if load_cfg.get("enabled", False):
                    ckpt = load_cfg.get("path")
            if ckpt:
                ckpt_path = Path(ckpt)
                if not ckpt_path.is_absolute():
                    ckpt_path = self.project_root / ckpt_path
            else:
                ckpt_path = None
            if ckpt_path and ckpt_path.exists():
                state = torch.load(ckpt_path, map_location="cpu", weights_only=False)
                if isinstance(state, dict) and "model_state_dict" in state:
                    self.model.load_state_dict(state["model_state_dict"], strict=False)
                else:
                    self.model.load_state_dict(state, strict=False)
                logger.info("Loaded checkpoint: %s", ckpt_path)

            device = requested_device
            self.pipeline.device = torch.device(device)
            self.model.to(self.pipeline.device)

            self.model.eval()
            self._loaded = True
        except ImportError as exc:
            logger.warning("Cellpose dependencies unavailable: %s", exc)
            raise
        except Exception as exc:
            logger.error("Failed to load Cellpose pipeline: %s", exc)
            raise

    def _preprocess_array(self, img: np.ndarray) -> np.ndarray:
        """Normalize one grayscale image with clipped percentile scaling."""
        if img.ndim == 3:
            img = img[..., 0] if img.shape[-1] <= 4 else img[0]
        img = img.astype(np.float32)
        norm_cfg = self.cfg.get("normalization", {})
        lo_q = norm_cfg.get("low_percentile", 1)
        hi_q = norm_cfg.get("high_percentile", 99)
        eps = norm_cfg.get("eps", 1e-6)
        do_clip = norm_cfg.get("clip", True)
        lo, hi = np.percentile(img, [lo_q, hi_q])
        if hi - lo < 1e-6:
            hi = lo + 1.0
        img = (img - lo) / (hi - lo + eps)
        if do_clip:
            img = np.clip(img, 0, 1)
        return img

    def preprocess_array(self, image: np.ndarray) -> np.ndarray:
        """Normalize an in-memory grayscale image without running inference."""
        return self._preprocess_array(image)

    def _read_and_preprocess(self, image_path: Path) -> np.ndarray:
        """Read grayscale image and apply the configured 1-99 normalization."""
        return self._preprocess_array(tifffile.imread(str(image_path)))

    def _predict_preprocessed_batch(self, images: np.ndarray) -> List[np.ndarray]:
        """Run inference on a same-shape normalized grayscale image batch."""
        self._load_pipeline()
        if images.ndim == 3 and len(images) > 1 and self.pipeline.stitch_threshold > 0:
            return [self._predict_preprocessed(image) for image in images]

        from src.utils import net_utils

        if images.ndim == 2:
            images = images[np.newaxis, ...]
        inp = images[:, np.newaxis, :, :].astype(np.float32)
        zeros = np.zeros_like(inp)
        model_input = np.concatenate([inp, zeros, zeros], axis=1)

        pipeline_cfg = self.pipeline
        predictions = net_utils.run_net_tiled(
            self.model,
            model_input,
            batch_size=self.cfg.get("tile_batch_size", self.cfg.get("batch_size", 8)),
            augment=False,
            tile_overlap=0.1,
            bsize=256,
        )

        cell_prob = predictions[:, :, :, 2:3].squeeze(axis=3)
        dP = predictions[:, :, :, 0:2].transpose((3, 0, 1, 2))

        masks = pipeline_cfg._compute_masks(
            cell_prob.shape,
            dP,
            cell_prob,
            flow_threshold=pipeline_cfg.flow_threshold,
            cellprob_threshold=pipeline_cfg.cellprob_threshold,
            min_size=pipeline_cfg.min_size,
            max_size_fraction=pipeline_cfg.max_size_fraction,
            niter=pipeline_cfg.niter,
            stitch_threshold=pipeline_cfg.stitch_threshold,
            do_3D=pipeline_cfg.do_3D,
            method="Euler",
        )
        if masks.ndim == 2:
            masks = masks[np.newaxis, ...]
        return [mask.astype(np.int32) for mask in masks]

    def _predict_preprocessed(self, img: np.ndarray) -> np.ndarray:
        """Run inference on one normalized 2D image."""
        return self._predict_preprocessed_batch(img)[0]

    def predict_array(self, image: np.ndarray) -> np.ndarray:
        """Run inference on an in-memory grayscale image, return instance mask."""
        return self._predict_preprocessed(self._preprocess_array(image))

    def predict_preprocessed_array(self, image: np.ndarray) -> np.ndarray:
        """Run inference on an already normalized grayscale image."""
        return self._predict_preprocessed(image)

    def predict_preprocessed_arrays(self, images: List[np.ndarray]) -> List[np.ndarray]:
        """Run a same-shape batch of already normalized grayscale images."""
        shapes = {image.shape for image in images}
        if len(shapes) != 1:
            raise ValueError("predict_preprocessed_arrays requires same-shape images")
        return self._predict_preprocessed_batch(np.stack(images, axis=0))

    def predict_arrays(self, images: List[np.ndarray]) -> List[np.ndarray]:
        """Run a same-shape raw grayscale image batch."""
        normalized = [self._preprocess_array(image) for image in images]
        shapes = {image.shape for image in normalized}
        if len(shapes) != 1:
            raise ValueError("predict_arrays requires same-shape images")
        return self._predict_preprocessed_batch(np.stack(normalized, axis=0))

    def predict_single(self, image_path: Union[str, Path]) -> np.ndarray:
        """Run inference on one image path, return instance mask."""
        image_path = Path(image_path)
        return self._predict_preprocessed(self._read_and_preprocess(image_path))

    def save_mask(self, mask: np.ndarray, mask_path: Path) -> None:
        ensure_dir(mask_path.parent)
        fmt = self.cfg.get("save_format", "tif")
        if fmt == "npy":
            np.save(str(mask_path.with_suffix(".npy")), mask)
        else:
            tifffile.imwrite(str(mask_path), mask.astype(np.int32))


def run_inference(
    metadata_df: pd.DataFrame,
    masks_dir: Union[str, Path],
    output_parquet: Union[str, Path],
    cfg: Dict[str, Any],
    force: bool = False,
    engine: Optional[CellposeInferenceEngine] = None,
) -> pd.DataFrame:
    """Run or load Cellpose-SAM inference for all images in metadata."""
    output_parquet = Path(output_parquet)
    masks_dir = ensure_dir(masks_dir)
    inf_cfg = cfg.get("inference", {})
    skip_existing = inf_cfg.get("skip_existing", True)
    use_engine = inf_cfg.get("enabled", True)
    suffix = mask_suffix(cfg)
    materialize_legacy = inf_cfg.get("materialize_legacy_base_masks", True)
    read_workers = inf_cfg.get("read_workers", 4)
    read_prefetch = inf_cfg.get("read_prefetch", 16)
    save_workers = inf_cfg.get("save_workers", 2)
    save_queue_size = inf_cfg.get("save_queue_size", 32)
    image_batch_size = inf_cfg.get("image_batch_size", 4)

    records: List[Dict[str, Any]] = []
    infer_engine = engine
    pending_rows: List[Dict[str, Any]] = []

    for _, row in tqdm(
        metadata_df.iterrows(),
        total=len(metadata_df),
        desc="Index base masks",
        mininterval=inf_cfg.get("progress_mininterval", 30),
        miniters=inf_cfg.get("progress_miniters", 20),
    ):
        image_id = row["image_id"]
        file_path = Path(row["file_path"])
        preferred_path = base_mask_path(masks_dir, row, suffix)
        existing_path = resolve_base_mask_path(
            masks_dir,
            row,
            suffix=suffix,
            materialize_legacy=materialize_legacy,
        )
        record = {
            "image_id": image_id,
            "file_path": str(file_path),
            "mask_path": str(existing_path or preferred_path),
            "inference_status": "pending",
            "error_message": "",
        }

        if skip_existing and existing_path is not None and not force:
            record["inference_status"] = "skipped_existing"
            records.append(record)
            continue

        if not use_engine:
            record["inference_status"] = "disabled"
            record["error_message"] = "inference disabled in config"
            records.append(record)
            continue

        pending_rows.append({
            "row": row.to_dict(),
            "record": record,
            "mask_path": preferred_path,
        })

    def _load_base(task: Dict[str, Any]) -> Dict[str, Any]:
        loaded = dict(task)
        try:
            loaded["image"] = tifffile.imread(str(loaded["row"]["file_path"]))
        except Exception as exc:
            loaded["load_error"] = str(exc)
        return loaded

    saver: Optional[AsyncMaskSaver] = None
    progress = tqdm(
        total=len(pending_rows),
        desc="Inference",
        mininterval=inf_cfg.get("progress_mininterval", 30),
        miniters=inf_cfg.get("progress_miniters", 20),
    )
    prefetched = iter_prefetched(pending_rows, _load_base, read_workers, read_prefetch)
    for task_batch in iter_batches(prefetched, image_batch_size):
        if infer_engine is None:
            infer_engine = CellposeInferenceEngine(cfg)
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
            if infer_engine is None:
                infer_engine = CellposeInferenceEngine(cfg)
            try:
                masks = infer_engine.predict_arrays([task["image"] for task in same_shape_tasks])
                for task, mask in zip(same_shape_tasks, masks):
                    saver.submit(task["mask_path"], mask)
                    task["record"]["mask_path"] = str(task["mask_path"])
                    task["record"]["inference_status"] = "success"
            except Exception as batch_exc:
                logger.debug("Batch inference failed, retrying individually: %s", batch_exc)
                for task in same_shape_tasks:
                    try:
                        mask = infer_engine.predict_array(task["image"])
                        saver.submit(task["mask_path"], mask)
                        task["record"]["mask_path"] = str(task["mask_path"])
                        task["record"]["inference_status"] = "success"
                    except Exception as exc:
                        task["record"]["inference_status"] = "failed"
                        task["record"]["error_message"] = str(exc)

        records.extend(task["record"] for task in task_batch)
        for task in task_batch:
            task.pop("image", None)
        progress.update(len(task_batch))

    if saver is not None:
        saver.close()
    progress.close()

    df = pd.DataFrame(records)
    save_table(df, output_parquet)
    logger.info(
        "Inference complete: success=%d, failed=%d",
        (df["inference_status"] == "success").sum(),
        (df["inference_status"] == "failed").sum(),
    )
    return df


def load_existing_masks(
    inference_df: pd.DataFrame,
    metadata_df: pd.DataFrame,
) -> pd.DataFrame:
    """Merge inference results with metadata, validating mask paths."""
    merged = metadata_df.merge(
        inference_df[["image_id", "mask_path", "inference_status", "error_message"]],
        on="image_id",
        how="left",
    )
    return merged
