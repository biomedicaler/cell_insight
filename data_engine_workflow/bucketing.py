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
    df = scores_df.merge(
        mask_features_df[[
            "image_id", "instance_count", "foreground_ratio",
            "small_instance_ratio", "large_instance_ratio",
            "mean_instance_area", "max_instance_area",
        ]],
        on="image_id",
        how="left",
    )
    df = df.merge(
        image_quality_df[["image_id", "contrast_score", "saturation_ratio", "noise_proxy"]],
        on="image_id",
        how="left",
    )

    hq = _quantile(df["failure_risk_score"], b_cfg.get("high_score_quantile", 0.75))
    lq = _quantile(df["contrast_score"], b_cfg.get("low_contrast_quantile", 0.25))
    hfq = _quantile(df["foreground_ratio"], b_cfg.get("high_foreground_quantile", 0.80))
    hiq = _quantile(df["instance_count"], b_cfg.get("high_instance_count_quantile", 0.90))
    hi_large = _quantile(df["large_instance_ratio"], 0.80)
    hi_small = _quantile(df["small_instance_ratio"], 0.80)
    hi_iq = _quantile(df["image_quality_failure_score"], 0.75)
    hi_temp = _quantile(df["temporal_failure_score"], 0.75)

    buckets: List[pd.DataFrame] = []
    assigned = pd.Series(False, index=df.index)

    rules: List[tuple] = [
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
    ]

    for name, mask, reason, score_col in rules:
        bdf = _assign_bucket(df, name, mask, reason, score_col)
        buckets.append(bdf)
        assigned |= mask

    general_mask = (df["failure_risk_score"] >= hq) & (~assigned)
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
