"""Failure proxy and composite failure_risk_score computation."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Dict, Union

import numpy as np
import pandas as pd

from .temporal_features import compute_temporal_failure_score
from .utils import save_table, weighted_score_with_nan, zscore_to_failure_score

logger = logging.getLogger(__name__)


def _modality_match(modality: str, keywords: tuple) -> bool:
    m = str(modality).lower()
    return any(k.lower() in m for k in keywords)


def compute_morphology_failure_score(df: pd.DataFrame, cfg: Dict[str, Any]) -> np.ndarray:
    """Morphology-based failure proxy in [0, 1]."""
    m_cfg = cfg.get("morphology", {})
    fw = m_cfg.get("feature_weights", {})
    features = {
        "small_instance_ratio": zscore_to_failure_score(
            df["small_instance_ratio"].values, higher_is_worse=True
        ),
        "large_instance_ratio": zscore_to_failure_score(
            df["large_instance_ratio"].values, higher_is_worse=True
        ),
        "area_cv": zscore_to_failure_score(df["area_cv"].values, higher_is_worse=True),
        "foreground_ratio": zscore_to_failure_score(
            np.abs(df["foreground_ratio"].values - df["foreground_ratio"].median()),
            higher_is_worse=True,
        ),
        "instance_count": zscore_to_failure_score(
            np.abs(df["instance_count"].values - df["instance_count"].median()),
            higher_is_worse=True,
        ),
    }
    total_w = sum(fw.values()) or 1.0
    combined = np.zeros(len(df))
    for key, arr in features.items():
        w = fw.get(key, 0.0) / total_w
        valid = np.isfinite(arr)
        combined[valid] += arr[valid] * w
    return np.clip(combined, 0, 1)


def compute_image_quality_failure_score(df: pd.DataFrame, cfg: Dict[str, Any]) -> np.ndarray:
    """Image quality failure proxy in [0, 1]."""
    iq_cfg = cfg.get("image_quality_failure", {})
    fw = iq_cfg.get("feature_weights", {})

    col_map = {
        "blur_score": "blur_score",
        "contrast_score": "contrast_score",
        "saturation_ratio": "saturation_ratio",
        "low_intensity_ratio": "low_intensity_ratio",
        "high_intensity_ratio": "high_intensity_ratio",
    }
    features: Dict[str, np.ndarray] = {}
    for key, col in col_map.items():
        if col not in df.columns:
            continue
        vals = df[col].values
        if key == "blur_score":
            features[key] = zscore_to_failure_score(-vals, higher_is_worse=True)
        elif key == "contrast_score":
            features[key] = zscore_to_failure_score(-vals, higher_is_worse=True)
        else:
            features[key] = zscore_to_failure_score(vals, higher_is_worse=True)

    if not features:
        return np.zeros(len(df))

    total_w = sum(fw.get(k, 0.0) for k in features) or 1.0
    combined = np.zeros(len(df))
    for key, arr in features.items():
        w = fw.get(key, 0.0) / total_w
        valid = np.isfinite(arr)
        combined[valid] += arr[valid] * w
    return np.clip(combined, 0, 1)


def compute_model_disagreement_score(df: pd.DataFrame) -> np.ndarray:
    """Compare Cellpose vs MAE-UNet masks when available."""
    scores = np.full(len(df), np.nan, dtype=float)
    if "mae_unet_mask_path" not in df.columns:
        return scores

    import tifffile

    for i, row in df.iterrows():
        mae_path = row.get("mae_unet_mask_path")
        cp_path = row.get("mask_path")
        if pd.isna(mae_path) or pd.isna(cp_path):
            continue
        try:
            mae = tifffile.imread(str(mae_path)) > 0
            cp = tifffile.imread(str(cp_path)) > 0
            inter = (mae & cp).sum()
            union = (mae | cp).sum()
            iou = inter / max(union, 1)
            fg_diff = abs(mae.mean() - cp.mean())
            scores[df.index.get_loc(i)] = float(np.clip(1 - iou + fg_diff, 0, 1))
        except Exception:
            continue
    return scores


def run_failure_scoring(
    metadata_df: pd.DataFrame,
    mask_features_df: pd.DataFrame,
    image_quality_df: pd.DataFrame,
    output_parquet: Union[str, Path],
    output_csv: Union[str, Path],
    cfg: Dict[str, Any],
    stability_df: pd.DataFrame | None = None,
    force: bool = False,
) -> pd.DataFrame:
    """Compute all failure proxies and composite failure_risk_score."""
    output_parquet = Path(output_parquet)
    if output_parquet.exists() and not force:
        logger.info("Failure scores exist, skipping: %s", output_parquet)
        return pd.read_parquet(output_parquet)

    mf_cols = [c for c in mask_features_df.columns if c not in metadata_df.columns or c in ("image_id", "file_path")]
    iq_cols = [c for c in image_quality_df.columns if c not in metadata_df.columns or c in ("image_id", "file_path")]

    df = metadata_df.merge(mask_features_df[mf_cols], on=["image_id", "file_path"], how="left")
    df = df.merge(image_quality_df[iq_cols], on=["image_id", "file_path"], how="left")

    if stability_df is not None and "stability_failure_score" in stability_df.columns:
        df = df.merge(
            stability_df[["image_id", "stability_failure_score"]],
            on="image_id",
            how="left",
        )
    else:
        df["stability_failure_score"] = np.nan

    df = compute_temporal_failure_score(df, cfg)
    df["morphology_failure_score"] = compute_morphology_failure_score(df, cfg)
    df["image_quality_failure_score"] = compute_image_quality_failure_score(df, cfg)
    df["model_disagreement_score"] = compute_model_disagreement_score(df)

    weights = cfg.get("failure_weights", {})
    component_scores = {
        "morphology_failure_score": df["morphology_failure_score"].values,
        "image_quality_failure_score": df["image_quality_failure_score"].values,
        "temporal_failure_score": df["temporal_failure_score"].values,
        "stability_failure_score": df["stability_failure_score"].values,
        "model_disagreement_score": df["model_disagreement_score"].values,
    }
    df["failure_risk_score"] = weighted_score_with_nan(component_scores, weights)

    out_cols = [
        "image_id", "file_path", "cell_type", "well_id", "fov_id", "modality",
        "time_index", "time_stage", "is_edge_well",
        "morphology_failure_score", "image_quality_failure_score",
        "temporal_failure_score", "stability_failure_score",
        "model_disagreement_score", "failure_risk_score",
    ]
    out_cols = [c for c in out_cols if c in df.columns]
    result = df[out_cols].copy()
    save_table(result, output_parquet, output_csv)
    logger.info("Saved failure scores: %d rows", len(result))
    return result
