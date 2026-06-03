"""Failure-aware bucketing for interpretable sample grouping."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Callable, Dict, List, Union

import numpy as np
import pandas as pd

from .utils import save_table

logger = logging.getLogger(__name__)


def _quantile(series: pd.Series, q: float, default: float = 0.0) -> float:
    valid = series.dropna()
    if valid.empty:
        return default
    return float(valid.quantile(q))


def _modality_match(modality: str, keywords: tuple) -> bool:
    m = str(modality).lower()
    return any(k.lower() in m for k in keywords)


def _assign_bucket(
    df: pd.DataFrame,
    name: str,
    mask: pd.Series,
    reason: str,
    score_col: str = "failure_risk_score",
) -> pd.DataFrame:
    sub = df[mask].copy()
    if sub.empty:
        return pd.DataFrame(columns=["image_id", "bucket_name", "bucket_reason", "bucket_score"])
    return pd.DataFrame({
        "image_id": sub["image_id"],
        "bucket_name": name,
        "bucket_reason": reason,
        "bucket_score": sub[score_col].values if score_col in sub.columns else sub.get("bucket_score", 0.5),
    })


def _available(df: pd.DataFrame, cols: List[str]) -> List[str]:
    return [c for c in cols if c in df.columns]


def run_bucketing(
    scores_df: pd.DataFrame,
    mask_features_df: pd.DataFrame,
    image_quality_df: pd.DataFrame,
    output_parquet: Union[str, Path],
    output_csv: Union[str, Path],
    cfg: Dict[str, Any],
    force: bool = False,
) -> pd.DataFrame:
    """Assign images to interpretable failure buckets (long format, multi-label)."""
    output_parquet = Path(output_parquet)
    if output_parquet.exists() and not force:
        logger.info("Failure buckets exist, skipping: %s", output_parquet)
        return pd.read_parquet(output_parquet)

    b_cfg = cfg.get("bucketing", {})
    mask_cols = _available(mask_features_df, [
            "image_id", "instance_count", "foreground_ratio",
            "small_instance_ratio", "large_instance_ratio",
            "mean_instance_area", "max_instance_area",
        ])
    iq_cols = _available(image_quality_df, ["image_id", "contrast_score", "saturation_ratio", "noise_proxy"])
    df = scores_df.merge(
        mask_features_df[mask_cols],
        on="image_id",
        how="left",
        suffixes=("", "_mask"),
    )
    df = df.merge(
        image_quality_df[iq_cols],
        on="image_id",
        how="left",
        suffixes=("", "_iq"),
    )
    for col in [
        "instance_count", "foreground_ratio", "small_instance_ratio", "large_instance_ratio",
        "mean_instance_area", "max_instance_area", "contrast_score", "saturation_ratio",
        "noise_proxy", "image_quality_failure_score", "temporal_failure_score",
        "morphology_failure_score", "image_mask_inconsistency_score", "instability_score",
        "representativeness_score", "unlabelable_risk_score", "sample_value_score",
        "annotation_priority_score", "model_instability_score",
        "split_risk_score", "merge_risk_score", "miss_risk_score", "new_instance_risk_score",
        "tta_empty_mask_count", "tta_full_mask_count",
    ]:
        if col not in df.columns:
            df[col] = np.nan
    for col in ["stable_empty_mask", "stable_full_mask"]:
        if col not in df.columns:
            df[col] = False

    hq = _quantile(df["failure_risk_score"], b_cfg.get("high_score_quantile", 0.75))
    lq = _quantile(df["contrast_score"], b_cfg.get("low_contrast_quantile", 0.25))
    hfq = _quantile(df["foreground_ratio"], b_cfg.get("high_foreground_quantile", 0.80))
    hiq = _quantile(df["instance_count"], b_cfg.get("high_instance_count_quantile", 0.90))
    hi_large = _quantile(df["large_instance_ratio"], 0.80)
    hi_small = _quantile(df["small_instance_ratio"], 0.80)
    hi_iq = _quantile(df["image_quality_failure_score"], 0.75)
    hi_temp = _quantile(df["temporal_failure_score"], 0.75)
    hi_consistency = _quantile(df["image_mask_inconsistency_score"], 0.75)
    hi_value = _quantile(df["sample_value_score"], 0.75)
    hi_rep = _quantile(df["representativeness_score"], 0.60)
    hi_unlabelable = _quantile(df["unlabelable_risk_score"], 0.85)
    hi_model_instability = _quantile(df["model_instability_score"], 0.75)
    hi_split = _quantile(df["split_risk_score"], 0.75)
    hi_merge = _quantile(df["merge_risk_score"], 0.75)

    buckets: List[pd.DataFrame] = []
    assigned = pd.Series(False, index=df.index)

    rules: List[tuple] = [
        (
            "tta_prediction_collapse",
            (
                (df["tta_empty_mask_count"] > 0)
                & (~df["stable_empty_mask"].fillna(False).astype(bool))
            ) | (
                (df["tta_full_mask_count"] > 0)
                & (~df["stable_full_mask"].fillna(False).astype(bool))
            ),
            "Cellpose-SAM prediction collapses to an empty or full mask under at least one TTA",
            "model_instability_score",
        ),
        (
            "tta_split_sensitive",
            df["model_instability_score"].notna()
            & (df["split_risk_score"] > 0)
            & (df["split_risk_score"] >= hi_split)
            & (df["unlabelable_risk_score"] < hi_unlabelable),
            "Cellpose-SAM instances split under small input perturbations",
            "split_risk_score",
        ),
        (
            "tta_merge_sensitive",
            df["model_instability_score"].notna()
            & (df["merge_risk_score"] > 0)
            & (df["merge_risk_score"] >= hi_merge)
            & (df["unlabelable_risk_score"] < hi_unlabelable),
            "Cellpose-SAM instances merge under small input perturbations",
            "merge_risk_score",
        ),
        (
            "model_instability",
            df["model_instability_score"].notna()
            & (df["model_instability_score"] > 0)
            & (df["model_instability_score"] >= hi_model_instability)
            & (df["unlabelable_risk_score"] < hi_unlabelable),
            "high Cellpose-SAM instability under input perturbations",
            "model_instability_score",
        ),
        (
            "representative_unstable",
            (df["representativeness_score"] >= hi_rep)
            & df["model_instability_score"].notna()
            & (df["model_instability_score"] > 0)
            & (df["model_instability_score"] >= hi_model_instability)
            & (df["unlabelable_risk_score"] < hi_unlabelable),
            "common target-domain slice with unstable Cellpose-SAM outputs",
            "sample_value_score",
        ),
        (
            "image_mask_inconsistency",
            (df["image_mask_inconsistency_score"] >= hi_consistency)
            & (df["unlabelable_risk_score"] < hi_unlabelable),
            "predicted mask boundary or foreground is weakly aligned with image structure",
            "image_mask_inconsistency_score",
        ),
        (
            "high_value_failure_boundary",
            (df["sample_value_score"] >= hi_value)
            & (df["failure_risk_score"] >= hq)
            & (df["unlabelable_risk_score"] < hi_unlabelable),
            "high value score from representative failure or instability signals",
            "sample_value_score",
        ),
        (
            "low_contrast_phase",
            (df["modality"].apply(lambda m: _modality_match(m, ("相差", "phase", "ph")))
             & (df["image_quality_failure_score"] >= hi_iq)
             & (df["contrast_score"] <= lq)),
            "phase modality with low contrast and high IQ failure score",
            "image_quality_failure_score",
        ),
        (
            "high_density_merge_risk",
            (df["foreground_ratio"] >= hfq)
            & (df["large_instance_ratio"] >= hi_large)
            & ((df["mean_instance_area"] >= df["mean_instance_area"].quantile(0.85))
               | (df["max_instance_area"] >= df["max_instance_area"].quantile(0.90))),
            "high foreground with large merged instances",
            "morphology_failure_score",
        ),
        (
            "over_segmentation_fragment",
            (df["small_instance_ratio"] >= hi_small)
            & (df["instance_count"] >= hiq),
            "many small fragments suggesting over-segmentation",
            "morphology_failure_score",
        ),
        (
            "temporal_instability",
            df["temporal_failure_score"] >= hi_temp,
            "large deviation from temporal neighbors",
            "temporal_failure_score",
        ),
        (
            "edge_well_quality_issue",
            (df["is_edge_well"] == True) & (df["image_quality_failure_score"] >= hi_iq),
            "edge well with image quality issues",
            "image_quality_failure_score",
        ),
        (
            "late_stage_confluence",
            (df["time_stage"] == "late")
            & (df["foreground_ratio"] >= hfq)
            & ((df["instance_count"] >= hiq) | (df["large_instance_ratio"] >= hi_large)),
            "late stage high confluence",
            "failure_risk_score",
        ),
        (
            "fluorescence_noise_risk",
            (df["modality"].apply(lambda m: _modality_match(m, ("荧光", "fluorescence", "fl")))
             & (df["small_instance_ratio"] >= hi_small)
             & ((df["saturation_ratio"] >= df["saturation_ratio"].quantile(0.80))
                | (df["noise_proxy"] >= df["noise_proxy"].quantile(0.80)))),
            "fluorescence modality with noise/saturation artifacts",
            "image_quality_failure_score",
        ),
        (
            "low_value_unlabelable_risk",
            (df["unlabelable_risk_score"] >= hi_unlabelable)
            | df["stable_empty_mask"].fillna(False).astype(bool)
            | df["stable_full_mask"].fillna(False).astype(bool),
            "bad image or ambiguous mask risk; review before sending to annotation",
            "unlabelable_risk_score",
        ),
    ]

    for name, mask, reason, score_col in rules:
        bdf = _assign_bucket(df, name, mask, reason, score_col)
        buckets.append(bdf)
        assigned |= mask

    general_mask = (df["failure_risk_score"] > 0) & (df["failure_risk_score"] >= hq) & (~assigned)
    buckets.append(_assign_bucket(
        df, "general_high_failure_risk", general_mask,
        "high overall failure risk without specific bucket match",
        "failure_risk_score",
    ))

    non_empty = [b for b in buckets if not b.empty]
    if not non_empty:
        result = pd.DataFrame(columns=["image_id", "bucket_name", "bucket_reason", "bucket_score"])
    else:
        result = pd.concat(non_empty, ignore_index=True)
    save_table(result, output_parquet, output_csv)
    logger.info("Assigned %d bucket entries across %d images", len(result), result["image_id"].nunique())
    return result
