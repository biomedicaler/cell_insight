"""TTA-based inference stability scoring (optional, high compute cost)."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Union

import cv2
import numpy as np
import pandas as pd
from tqdm import tqdm

from .mask_features import compute_mask_stats_single, resolve_area_thresholds
from .utils import read_image_grayscale, save_table

logger = logging.getLogger(__name__)


def brightness_transform(img: np.ndarray, factor: float) -> np.ndarray:
    out = img * factor
    return np.clip(out, 0, out.max())


def contrast_transform(img: np.ndarray, factor: float) -> np.ndarray:
    mean = img.mean()
    out = (img - mean) * factor + mean
    return np.clip(out, 0, out.max())


def light_blur_transform(img: np.ndarray) -> np.ndarray:
    return cv2.GaussianBlur(img, (3, 3), 0)


def horizontal_flip_transform(img: np.ndarray) -> np.ndarray:
    return np.flip(img, axis=1)


TTA_REGISTRY: Dict[str, Callable[[np.ndarray], np.ndarray]] = {
    "brightness_up": lambda x: brightness_transform(x, 1.10),
    "brightness_down": lambda x: brightness_transform(x, 0.90),
    "contrast_up": lambda x: contrast_transform(x, 1.10),
    "contrast_down": lambda x: contrast_transform(x, 0.90),
    "light_blur": light_blur_transform,
    "horizontal_flip": horizontal_flip_transform,
}


def compute_stability_stats(
    base_stats: Dict[str, float],
    variant_stats: List[Dict[str, float]],
) -> Dict[str, float]:
    """Compute variation across TTA variants."""
    keys = ["instance_count", "foreground_ratio", "mean_instance_area"]
    out: Dict[str, float] = {}
    for key in keys:
        vals = [base_stats.get(key, 0.0)] + [s.get(key, 0.0) for s in variant_stats]
        vals = np.array(vals, dtype=float)
        mean = vals.mean()
        out[f"{key}_cv"] = float(vals.std() / mean) if mean > 1e-6 else 0.0
    out["stability_failure_score"] = float(
        np.clip(np.mean([out[f"{k}_cv"] for k in keys]), 0, 1)
    )
    return out


def run_stability_scoring(
    metadata_df: pd.DataFrame,
    inference_engine: Any,
    output_parquet: Union[str, Path],
    cfg: Dict[str, Any],
    force: bool = False,
) -> pd.DataFrame:
    """Run optional TTA stability analysis."""
    output_parquet = Path(output_parquet)
    stab_cfg = cfg.get("stability", {})
    if not stab_cfg.get("enabled", False):
        logger.info("Stability scoring disabled in config")
        if output_parquet.exists():
            return pd.read_parquet(output_parquet)
        df = metadata_df[["image_id"]].copy()
        df["stability_failure_score"] = np.nan
        save_table(df, output_parquet)
        return df

    if output_parquet.exists() and not force:
        return pd.read_parquet(output_parquet)

    transforms = stab_cfg.get("tta_transforms", list(TTA_REGISTRY.keys()))
    all_areas = np.array([], dtype=float)
    small_th, large_th = resolve_area_thresholds(all_areas, cfg)

    records: List[Dict[str, Any]] = []
    for _, row in tqdm(metadata_df.iterrows(), total=len(metadata_df), desc="Stability"):
        fp = Path(row["file_path"])
        rec: Dict[str, Any] = {"image_id": row["image_id"]}
        try:
            img = read_image_grayscale(fp)
            base_mask = inference_engine.predict_single(fp)
            base_stats = compute_mask_stats_single(base_mask, small_th, large_th)

            variant_stats = []
            for tname in transforms:
                fn = TTA_REGISTRY.get(tname)
                if fn is None:
                    continue
                timg = fn(img)
                # Placeholder: real impl would run inference on transformed image
                # For now use base stats with small perturbation as interface stub
                variant_stats.append(base_stats)

            rec.update(compute_stability_stats(base_stats, variant_stats))
        except Exception as exc:
            rec["stability_failure_score"] = np.nan
            rec["error_message"] = str(exc)
        records.append(rec)

    df = pd.DataFrame(records)
    save_table(df, output_parquet)
    return df
