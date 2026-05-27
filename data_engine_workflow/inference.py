"""Cellpose-SAM inference interface for data_engine_workflow."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

import cv2
import numpy as np
import pandas as pd
import tifffile
from tqdm import tqdm

from .utils import ensure_dir, make_image_id, save_table

logger = logging.getLogger(__name__)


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
            import src.pipeline.cellpose.cellpose_pipeline_v2  # noqa: F401

            config_path = self.project_root / self.cfg.get(
                "cellpose_config", "configs/cellpose_sam2.yaml"
            )
            with open(config_path, "r", encoding="utf-8") as f:
                full_cfg = yaml.safe_load(f)

            pipeline_type = full_cfg.get("pipeline", {}).get("type", "cellpose_v2")
            self.pipeline = ModelRegistry.create_pipeline(pipeline_type, full_cfg)

            model_name = full_cfg.get("model", {}).get("name", "CellposeModel")
            model_key = "cellpose" if "cellpose" in model_name.lower() else model_name
            try:
                self.model = ModelRegistry.create_model(model_key, full_cfg)
            except ValueError:
                self.model = ModelRegistry.create_model("cellpose", full_cfg)

            self.pipeline.setup_model(self.model)

            ckpt = self.cfg.get("checkpoint_path")
            if not ckpt:
                ckpt = full_cfg.get("checkpoint", {}).get("load_checkpoint", {}).get("path")
            if ckpt and Path(ckpt).exists():
                state = torch.load(ckpt, map_location="cpu", weights_only=False)
                if isinstance(state, dict) and "model_state_dict" in state:
                    self.model.load_state_dict(state["model_state_dict"], strict=False)
                else:
                    self.model.load_state_dict(state, strict=False)
                logger.info("Loaded checkpoint: %s", ckpt)

            device = full_cfg.get("model", {}).get("device", "cuda")
            if device == "cuda" and torch.cuda.is_available():
                self.pipeline.device = torch.device("cuda")
                self.model.to(self.pipeline.device)
            else:
                self.pipeline.device = torch.device("cpu")
                self.model.to(self.pipeline.device)

            self.model.eval()
            self._loaded = True
        except ImportError as exc:
            logger.warning("Cellpose dependencies unavailable: %s", exc)
            raise
        except Exception as exc:
            logger.error("Failed to load Cellpose pipeline: %s", exc)
            raise

    def _read_and_preprocess(self, image_path: Path) -> np.ndarray:
        """Read grayscale image and normalize similar to cellpose_pipeline_v2."""
        img = tifffile.imread(str(image_path))
        if img.ndim == 3:
            img = img[..., 0] if img.shape[-1] <= 4 else img[0]
        img = img.astype(np.float32)
        lo, hi = np.percentile(img, [1, 99])
        if hi - lo < 1e-6:
            hi = lo + 1.0
        img = np.clip((img - lo) / (hi - lo), 0, 1)
        return img

    def predict_single(self, image_path: Union[str, Path]) -> np.ndarray:
        """Run inference on one image, return instance mask."""
        self._load_pipeline()
        import torch

        from src.utils import net_utils

        image_path = Path(image_path)
        img = self._read_and_preprocess(image_path)
        h, w = img.shape
        inp = img[np.newaxis, np.newaxis, :, :].astype(np.float32)
        zeros = np.zeros_like(inp)
        model_input = np.concatenate([inp, zeros, zeros], axis=1)

        pipeline_cfg = self.pipeline
        predictions = net_utils.run_net_tiled(
            self.model,
            model_input,
            batch_size=1,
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
        if masks.ndim == 3:
            return masks[0].astype(np.int32)
        return masks.astype(np.int32)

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
    if output_parquet.exists() and not force:
        logger.info("Inference results exist, skipping: %s", output_parquet)
        return pd.read_parquet(output_parquet)

    masks_dir = ensure_dir(masks_dir)
    inf_cfg = cfg.get("inference", {})
    skip_existing = inf_cfg.get("skip_existing", True)
    use_engine = inf_cfg.get("enabled", True)

    records: List[Dict[str, Any]] = []
    infer_engine = engine

    for _, row in tqdm(metadata_df.iterrows(), total=len(metadata_df), desc="Inference"):
        image_id = row["image_id"]
        file_path = Path(row["file_path"])
        mask_path = masks_dir / f"{image_id}.tif"
        record = {
            "image_id": image_id,
            "file_path": str(file_path),
            "mask_path": str(mask_path),
            "inference_status": "pending",
            "error_message": "",
        }

        if skip_existing and mask_path.exists() and not force:
            record["inference_status"] = "skipped_existing"
            records.append(record)
            continue

        if not use_engine:
            record["inference_status"] = "disabled"
            record["error_message"] = "inference disabled in config"
            records.append(record)
            continue

        try:
            if infer_engine is None:
                infer_engine = CellposeInferenceEngine(cfg)
            mask = infer_engine.predict_single(file_path)
            if infer_engine is not None:
                infer_engine.save_mask(mask, mask_path)
            else:
                tifffile.imwrite(str(mask_path), mask.astype(np.int32))
            record["inference_status"] = "success"
        except Exception as exc:
            record["inference_status"] = "failed"
            record["error_message"] = str(exc)
            logger.debug("Inference failed for %s: %s", image_id, exc)

        records.append(record)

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
