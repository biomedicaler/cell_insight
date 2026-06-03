"""Mask statistics feature extraction."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

import numpy as np
import pandas as pd
import tifffile
from tqdm import tqdm

from .utils import save_table

logger = logging.getLogger(__name__)


def _load_mask(mask_path: Path) -> np.ndarray:
    if mask_path.suffix == ".npy":
        return np.load(str(mask_path))
    return tifffile.imread(str(mask_path))


def compute_instance_areas(mask: np.ndarray) -> np.ndarray:
    """Return pixel area for each instance (label > 0)."""
    labels = np.unique(mask)
    labels = labels[labels > 0]
    if len(labels) == 0:
        return np.array([], dtype=float)
    counts = np.bincount(mask.ravel().astype(np.int64))
    return counts[labels].astype(float)


def compute_bbox_features(mask: np.ndarray) -> Dict[str, float]:
    """Compute mean bbox area and aspect ratio stats across instances."""
    labels = np.unique(mask)
    labels = labels[labels > 0]
    if len(labels) == 0:
        return {
            "bbox_area_mean": 0.0,
            "bbox_aspect_ratio_mean": 0.0,
            "bbox_aspect_ratio_std": 0.0,
        }

    areas, aspects = [], []
    for lab in labels:
        ys, xs = np.where(mask == lab)
        h = ys.max() - ys.min() + 1
        w = xs.max() - xs.min() + 1
        areas.append(h * w)
        aspects.append(max(h, w) / max(min(h, w), 1))

    return {
        "bbox_area_mean": float(np.mean(areas)),
        "bbox_aspect_ratio_mean": float(np.mean(aspects)),
        "bbox_aspect_ratio_std": float(np.std(aspects)),
    }


def compute_mask_stats_single(
    mask: np.ndarray,
    small_threshold: float,
    large_threshold: float,
) -> Dict[str, float]:
    """Compute mask statistics for a single image."""
    total_pixels = mask.size
    foreground = (mask > 0).sum()
    areas = compute_instance_areas(mask)
    instance_count = len(areas)

    if instance_count == 0:
        return {
            "instance_count": 0,
            "foreground_area": float(foreground),
            "foreground_ratio": float(foreground / max(total_pixels, 1)),
            "mean_instance_area": 0.0,
            "median_instance_area": 0.0,
            "std_instance_area": 0.0,
            "max_instance_area": 0.0,
            "min_instance_area": 0.0,
            "small_instance_count": 0,
            "large_instance_count": 0,
            "small_instance_ratio": 0.0,
            "large_instance_ratio": 0.0,
            "area_cv": 0.0,
            **compute_bbox_features(mask),
        }

    small_count = int((areas < small_threshold).sum())
    large_count = int((areas > large_threshold).sum())
    mean_area = float(areas.mean())
    std_area = float(areas.std())

    return {
        "instance_count": instance_count,
        "foreground_area": float(foreground),
        "foreground_ratio": float(foreground / max(total_pixels, 1)),
        "mean_instance_area": mean_area,
        "median_instance_area": float(np.median(areas)),
        "std_instance_area": std_area,
        "max_instance_area": float(areas.max()),
        "min_instance_area": float(areas.min()),
        "small_instance_count": small_count,
        "large_instance_count": large_count,
        "small_instance_ratio": float(small_count / instance_count),
        "large_instance_ratio": float(large_count / instance_count),
        "area_cv": float(std_area / mean_area) if mean_area > 0 else 0.0,
        **compute_bbox_features(mask),
    }


def resolve_area_thresholds(
    all_areas: np.ndarray,
    cfg: Dict[str, Any],
) -> tuple[float, float]:
    mf_cfg = cfg.get("mask_features", {})
    small_t = mf_cfg.get("small_instance_area_threshold")
    large_t = mf_cfg.get("large_instance_area_threshold")
    if small_t is not None and large_t is not None:
        return float(small_t), float(large_t)
    if len(all_areas) == 0:
        return 1.0, 1e6
    sp = mf_cfg.get("small_instance_percentile", 5)
    lp = mf_cfg.get("large_instance_percentile", 95)
    return float(np.percentile(all_areas, sp)), float(np.percentile(all_areas, lp))


def run_mask_features(
    inference_df: pd.DataFrame,
    output_parquet: Union[str, Path],
    cfg: Dict[str, Any],
    force: bool = False,
) -> pd.DataFrame:
    """Compute mask features for all successful inference results."""
    output_parquet = Path(output_parquet)
    if output_parquet.exists() and not force:
        logger.info("Mask features exist, skipping: %s", output_parquet)
        return pd.read_parquet(output_parquet)

    valid = inference_df[
        inference_df["inference_status"].isin(["success", "skipped_existing"])
        & inference_df["mask_path"].notna()
    ]

    all_areas_list: List[float] = []
    for _, row in valid.iterrows():
        mp = Path(row["mask_path"])
        if not mp.exists():
            continue
        mask = _load_mask(mp)
        all_areas_list.extend(compute_instance_areas(mask).tolist())

    small_th, large_th = resolve_area_thresholds(np.array(all_areas_list), cfg)
    logger.info("Area thresholds: small=%.1f, large=%.1f", small_th, large_th)

    records: List[Dict[str, Any]] = []
    mf_cfg = cfg.get("mask_features", {})
    for _, row in tqdm(
        valid.iterrows(),
        total=len(valid),
        desc="Mask features",
        mininterval=mf_cfg.get("progress_mininterval", 30),
        miniters=mf_cfg.get("progress_miniters", 100),
    ):
        mp = Path(row["mask_path"])
        rec: Dict[str, Any] = {
            "image_id": row["image_id"],
            "file_path": row["file_path"],
            "mask_path": row["mask_path"],
        }
        if not mp.exists():
            rec["feature_status"] = "missing_mask"
            records.append(rec)
            continue
        try:
            mask = _load_mask(mp)
            stats = compute_mask_stats_single(mask, small_th, large_th)
            rec.update(stats)
            rec["feature_status"] = "success"
            rec["small_area_threshold"] = small_th
            rec["large_area_threshold"] = large_th
        except Exception as exc:
            rec["feature_status"] = "failed"
            rec["error_message"] = str(exc)
        records.append(rec)

    df = pd.DataFrame(records)
    save_table(df, output_parquet)
    return df
