"""Failure proxy and composite failure_risk_score computation."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Dict, Union

import numpy as np
import pandas as pd

from .temporal_features import compute_temporal_failure_score
from .utils import read_image_grayscale, save_table, weighted_score_with_nan

logger = logging.getLogger(__name__)


def _modality_match(modality: str, keywords: tuple) -> bool:
    m = str(modality).lower()
    return any(k.lower() in m for k in keywords)


def _rank_score(values: np.ndarray, higher_is_worse: bool = True) -> np.ndarray:
    raw = np.asarray(values, dtype=float)
    valid = np.isfinite(raw)
    out = np.full(len(raw), np.nan, dtype=float)
    if valid.sum() == 0:
        return out
    if np.nanmax(raw[valid]) - np.nanmin(raw[valid]) < 1e-12:
        out[valid] = 0.0
        return out
    arr = pd.Series(raw)
    ranks = arr.rank(method="average").to_numpy(dtype=float)
    denom = max(float(valid.sum() - 1), 1.0)
    out = (ranks - 1.0) / denom
    if not higher_is_worse:
        out = 1.0 - out
    out[~valid] = np.nan
    return out


def _robust_deviation_score(values: np.ndarray) -> np.ndarray:
    arr = np.asarray(values, dtype=float)
    valid = np.isfinite(arr)
    out = np.full(len(arr), np.nan, dtype=float)
    if valid.sum() < 2:
        return out
    median = np.nanmedian(arr[valid])
    mad = np.nanmedian(np.abs(arr[valid] - median))
    scale = 1.4826 * mad
    if scale < 1e-12:
        q25, q75 = np.nanpercentile(arr[valid], [25, 75])
        scale = max((q75 - q25) / 1.349, 1e-6)
    z = np.abs(arr - median) / scale
    out[valid] = np.clip(z[valid] / 3.0, 0, 1)
    return out


def _centrality_score(values: np.ndarray) -> np.ndarray:
    dev = _robust_deviation_score(values)
    return 1.0 - np.nan_to_num(dev, nan=0.0)


def _safe_col(df: pd.DataFrame, col: str, default: float = np.nan) -> np.ndarray:
    if col not in df.columns:
        return np.full(len(df), default, dtype=float)
    return df[col].to_numpy(dtype=float)


def compute_morphology_failure_score(df: pd.DataFrame, cfg: Dict[str, Any]) -> np.ndarray:
    """Morphology-based failure proxy in [0, 1]."""
    m_cfg = cfg.get("morphology", {})
    fw = m_cfg.get("feature_weights", {})
    if not fw:
        fw = {
            "small_instance_ratio": 0.20,
            "large_instance_ratio": 0.20,
            "area_cv": 0.15,
            "foreground_ratio": 0.20,
            "instance_count": 0.25,
        }
    features = {
        "small_instance_ratio": _rank_score(_safe_col(df, "small_instance_ratio"), higher_is_worse=True),
        "large_instance_ratio": _rank_score(_safe_col(df, "large_instance_ratio"), higher_is_worse=True),
        "area_cv": _rank_score(_safe_col(df, "area_cv"), higher_is_worse=True),
        "foreground_ratio": _robust_deviation_score(_safe_col(df, "foreground_ratio")),
        "instance_count": _robust_deviation_score(_safe_col(df, "instance_count")),
    }
    return np.nan_to_num(
        np.clip(weighted_score_with_nan(features, fw), 0, 1),
        nan=0.0,
    )


def compute_image_quality_failure_score(df: pd.DataFrame, cfg: Dict[str, Any]) -> np.ndarray:
    """Image quality failure proxy in [0, 1]."""
    iq_cfg = cfg.get("image_quality_failure", {})
    fw = iq_cfg.get("feature_weights", {})
    if not fw:
        fw = {
            "blur_score": 0.25,
            "contrast_score": 0.25,
            "saturation_ratio": 0.20,
            "low_intensity_ratio": 0.15,
            "high_intensity_ratio": 0.15,
        }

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
            features[key] = _rank_score(vals, higher_is_worse=False)
        elif key == "contrast_score":
            features[key] = _rank_score(vals, higher_is_worse=False)
        else:
            features[key] = _rank_score(vals, higher_is_worse=True)

    if not features:
        return np.zeros(len(df))

    total_w = sum(fw.get(k, 0.0) for k in features) or 1.0
    combined = np.zeros(len(df))
    for key, arr in features.items():
        w = fw.get(key, 0.0) / total_w
        valid = np.isfinite(arr)
        combined[valid] += arr[valid] * w
    return np.clip(combined, 0, 1)


def compute_representativeness_score(df: pd.DataFrame, cfg: Dict[str, Any]) -> np.ndarray:
    """Approximate main-distribution membership without embeddings."""
    rep_cfg = cfg.get("representativeness", {})
    weights = rep_cfg.get("feature_weights", {})
    cell_counts = df.get("cell_type", pd.Series([""] * len(df))).fillna("").value_counts()
    if cell_counts.empty:
        cell_freq = np.ones(len(df), dtype=float)
    else:
        max_count = float(cell_counts.max())
        cell_freq = df.get("cell_type", pd.Series([""] * len(df))).fillna("").map(cell_counts).to_numpy(dtype=float)
        cell_freq = np.sqrt(cell_freq / max(max_count, 1.0))

    features = {
        "cell_type_frequency": cell_freq,
        "foreground_ratio_centrality": _centrality_score(_safe_col(df, "foreground_ratio")),
        "instance_count_centrality": _centrality_score(_safe_col(df, "instance_count")),
        "mean_instance_area_centrality": _centrality_score(_safe_col(df, "mean_instance_area")),
        "contrast_centrality": _centrality_score(_safe_col(df, "contrast_score")),
        "blur_centrality": _centrality_score(_safe_col(df, "blur_score")),
    }
    if not weights:
        weights = {
            "cell_type_frequency": 0.35,
            "foreground_ratio_centrality": 0.15,
            "instance_count_centrality": 0.20,
            "mean_instance_area_centrality": 0.10,
            "contrast_centrality": 0.10,
            "blur_centrality": 0.10,
        }
    return np.nan_to_num(
        np.clip(weighted_score_with_nan(features, weights), 0, 1),
        nan=0.0,
    )


def compute_unlabelable_risk_score(df: pd.DataFrame, cfg: Dict[str, Any]) -> np.ndarray:
    """Risk that the sample is a low-value or hard-to-label image."""
    ul_cfg = cfg.get("unlabelable_risk", {})
    weights = ul_cfg.get("feature_weights", {})
    fg = _safe_col(df, "foreground_ratio")
    empty_score = np.where(np.isfinite(fg), (fg <= ul_cfg.get("empty_foreground_threshold", 0.002)).astype(float), np.nan)
    full_score = np.where(np.isfinite(fg), (fg >= ul_cfg.get("full_foreground_threshold", 0.85)).astype(float), np.nan)
    features = {
        "image_quality_failure_score": _safe_col(df, "image_quality_failure_score"),
        "empty_mask_score": empty_score,
        "full_mask_score": full_score,
        "edge_well_score": df.get("is_edge_well", pd.Series([False] * len(df))).astype(float).to_numpy(),
    }
    if not weights:
        weights = {
            "image_quality_failure_score": 0.65,
            "empty_mask_score": 0.15,
            "full_mask_score": 0.15,
            "edge_well_score": 0.05,
        }
    return np.nan_to_num(
        np.clip(weighted_score_with_nan(features, weights), 0, 1),
        nan=0.0,
    )


def _load_mask_any(path: Any) -> np.ndarray:
    import tifffile

    p = Path(str(path))
    if p.suffix == ".npy":
        return np.load(str(p))
    return tifffile.imread(str(p))


def compute_image_mask_inconsistency_score(df: pd.DataFrame, cfg: Dict[str, Any]) -> np.ndarray:
    """Proxy for whether predicted masks align with visible image structure."""
    if "mask_path" not in df.columns:
        return np.full(len(df), np.nan, dtype=float)

    import cv2

    cons_cfg = cfg.get("image_mask_consistency", {})
    eps = cons_cfg.get("eps", 1e-6)
    scores = np.full(len(df), np.nan, dtype=float)

    for pos, (_, row) in enumerate(df.iterrows()):
        mask_path = row.get("mask_path")
        if pd.isna(mask_path) or not Path(str(mask_path)).exists():
            continue
        try:
            img = read_image_grayscale(row["file_path"]).astype(np.float32)
            if img.ndim > 2:
                img = img[..., 0]
            lo, hi = np.percentile(img, [1, 99])
            if hi - lo < eps:
                hi = lo + 1.0
            norm = np.clip((img - lo) / (hi - lo + eps), 0, 1).astype(np.float32)
            mask = _load_mask_any(mask_path) > 0
            if mask.shape != norm.shape:
                continue
            if mask.sum() == 0 or mask.sum() == mask.size:
                scores[pos] = 1.0
                continue

            grad_x = cv2.Sobel(norm, cv2.CV_32F, 1, 0, ksize=3)
            grad_y = cv2.Sobel(norm, cv2.CV_32F, 0, 1, ksize=3)
            grad = np.sqrt(grad_x * grad_x + grad_y * grad_y)
            fg_u8 = mask.astype(np.uint8)
            kernel = np.ones((3, 3), dtype=np.uint8)
            boundary = cv2.dilate(fg_u8, kernel, iterations=1) != cv2.erode(fg_u8, kernel, iterations=1)
            boundary_grad = float(grad[boundary].mean()) if boundary.any() else 0.0
            grad_ref = float(np.percentile(grad, 95)) + eps
            boundary_bad = 1.0 - np.clip(boundary_grad / grad_ref, 0, 1)

            outside = ~mask
            sep = abs(float(norm[mask].mean()) - float(norm[outside].mean()))
            sep_ref = float(norm.std()) + eps
            separation_bad = 1.0 - np.clip(sep / (sep_ref * cons_cfg.get("separation_std_scale", 0.75)), 0, 1)

            scores[pos] = float(np.clip(0.65 * boundary_bad + 0.35 * separation_bad, 0, 1))
        except Exception as exc:
            logger.debug("Image-mask consistency failed for %s: %s", row.get("image_id"), exc)
            continue
    return scores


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
    profile_parquet: Union[str, Path, None] = None,
    profile_csv: Union[str, Path, None] = None,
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
        stability_cols = [c for c in stability_df.columns if c == "image_id" or c not in df.columns]
        df = df.merge(
            stability_df[stability_cols],
            on="image_id",
            how="left",
        )
    else:
        df["stability_failure_score"] = np.nan

    df = compute_temporal_failure_score(df, cfg)
    df["morphology_failure_score"] = compute_morphology_failure_score(df, cfg)
    df["image_quality_failure_score"] = compute_image_quality_failure_score(df, cfg)
    df["image_mask_inconsistency_score"] = compute_image_mask_inconsistency_score(df, cfg)
    df["model_disagreement_score"] = compute_model_disagreement_score(df)
    df["representativeness_score"] = compute_representativeness_score(df, cfg)
    df["instability_score"] = df["stability_failure_score"]
    if df["instability_score"].isna().all():
        df["instability_score"] = df["temporal_failure_score"]
    else:
        df["instability_score"] = df["instability_score"].fillna(df["temporal_failure_score"])

    weights = cfg.get("heuristic_failure_weights", cfg.get("failure_weights", {}))
    component_scores = {
        "morphology_failure_score": df["morphology_failure_score"].values,
        "image_quality_failure_score": df["image_quality_failure_score"].values,
        "image_mask_inconsistency_score": df["image_mask_inconsistency_score"].values,
        "temporal_failure_score": df["temporal_failure_score"].values,
        "stability_failure_score": df["stability_failure_score"].values,
        "model_disagreement_score": df["model_disagreement_score"].values,
    }
    df["heuristic_failure_risk_score"] = weighted_score_with_nan(component_scores, weights)
    df["heuristic_failure_risk_score"] = np.nan_to_num(
        df["heuristic_failure_risk_score"].values,
        nan=0.0,
    )
    if "model_instability_score" not in df.columns:
        df["model_instability_score"] = df["stability_failure_score"]
    has_model_instability = df["model_instability_score"].notna()
    df["failure_risk_score"] = df["model_instability_score"].where(
        has_model_instability,
        df["heuristic_failure_risk_score"],
    )
    df["failure_risk_source"] = np.where(
        has_model_instability,
        "model_instability",
        "heuristic_fallback",
    )
    df["unlabelable_risk_score"] = compute_unlabelable_risk_score(df, cfg)

    penalty_cfg = cfg.get("annotation_priority_penalties", cfg.get("sample_value_penalties", {}))
    penalty = penalty_cfg.get("unlabelable_risk_score", 0.30)
    df["annotation_priority_score"] = np.clip(
        df["failure_risk_score"] - penalty * df["unlabelable_risk_score"],
        0,
        1,
    )
    # Backward-compatible alias for existing bucket and selection code.
    df["sample_value_score"] = df["annotation_priority_score"]

    if profile_parquet is not None:
        save_table(df, profile_parquet, profile_csv)

    out_cols = [
        "image_id", "file_path", "cell_type", "well_id", "fov_id", "modality",
        "position_id", "time_index", "time_stage", "is_edge_well",
        "instance_count", "foreground_ratio", "mean_instance_area",
        "small_instance_ratio", "large_instance_ratio", "area_cv",
        "contrast_score", "blur_score", "saturation_ratio", "low_intensity_ratio",
        "high_intensity_ratio", "noise_proxy",
        "representativeness_score", "instability_score",
        "morphology_failure_score", "image_quality_failure_score",
        "image_mask_inconsistency_score", "temporal_failure_score",
        "stability_failure_score", "model_disagreement_score",
        "heuristic_failure_risk_score", "failure_risk_source",
        "model_instability_score", "foreground_instability_score",
        "stability_cache_version",
        "boundary_instability_score", "instance_instability_score",
        "statistics_instability_score", "split_risk_score", "merge_risk_score",
        "miss_risk_score", "new_instance_risk_score",
        "tta_instability_mean", "tta_instability_p90", "tta_instability_max",
        "worst_transform", "tta_mask_count", "tta_empty_mask_count", "tta_full_mask_count",
        "base_empty_mask", "base_full_mask", "all_tta_empty_mask", "all_tta_full_mask",
        "stable_empty_mask", "stable_full_mask",
        "failure_risk_score", "unlabelable_risk_score",
        "annotation_priority_score", "sample_value_score",
    ]
    out_cols = [c for c in out_cols if c in df.columns]
    result = df[out_cols].copy()
    save_table(result, output_parquet, output_csv)
    logger.info("Saved failure scores: %d rows", len(result))
    return result
