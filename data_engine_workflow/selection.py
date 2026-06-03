"""Representative sample selection from failure buckets."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path
from typing import Any, Dict, Iterable, List, Set, Union

import numpy as np
import pandas as pd

from .utils import filter_temporal_neighbors, load_table, save_table

logger = logging.getLogger(__name__)


def select_candidates_from_bucket(
    bucket_df: pd.DataFrame,
    scores_df: pd.DataFrame,
    bucket_name: str,
    num_per_bucket: int,
    temporal_gap: int,
    diversity_keys: List[str],
    excluded_image_ids: Iterable[str] | None = None,
    global_selected_ids: Set[str] | None = None,
    redundancy_feature_cols: List[str] | None = None,
    min_feature_distance: float = 0.15,
) -> pd.DataFrame:
    """Select diverse high-score candidates from one bucket."""
    excluded = set(excluded_image_ids or [])
    selected_ids = global_selected_ids if global_selected_ids is not None else set()
    merged = bucket_df[bucket_df["bucket_name"] == bucket_name].merge(
        scores_df,
        on="image_id",
        how="inner",
        suffixes=("_bucket", ""),
    )
    if merged.empty:
        return pd.DataFrame()
    merged = merged[
        ~merged["image_id"].astype(str).isin(excluded)
        & ~merged["image_id"].astype(str).isin(selected_ids)
    ].copy()
    if merged.empty:
        return pd.DataFrame()

    for score_col in ("sample_value_score", "failure_risk_score", "unlabelable_risk_score"):
        if score_col not in merged.columns:
            merged[score_col] = 0.0
    merged = merged.sort_values(
        ["bucket_score", "sample_value_score", "failure_risk_score", "unlabelable_risk_score"],
        ascending=[False, False, False, True],
    ).reset_index(drop=True)

    redundancy_feature_cols = redundancy_feature_cols or [
        "foreground_ratio", "instance_count", "mean_instance_area", "contrast_score", "blur_score"
    ]
    norm_cols: List[str] = []
    for col in redundancy_feature_cols:
        if col not in merged.columns:
            continue
        vals = merged[col].astype(float)
        med = vals.median()
        mad = (vals - med).abs().median()
        scale = max(float(1.4826 * mad), 1e-6)
        norm_col = f"__norm_{col}"
        merged[norm_col] = (vals - med) / scale
        norm_cols.append(norm_col)

    selected_indices: List[int] = []
    diversity_seen: Set[str] = set()

    def _too_redundant(idx: int) -> bool:
        if not norm_cols or not selected_indices:
            return False
        cand = merged.loc[idx]
        for sel_idx in selected_indices:
            other = merged.loc[sel_idx]
            same_slice = (
                str(cand.get("cell_type", "")) == str(other.get("cell_type", ""))
                and str(cand.get("modality", "")) == str(other.get("modality", ""))
                and str(cand.get("time_stage", "")) == str(other.get("time_stage", ""))
            )
            if not same_slice:
                continue
            diffs = np.abs(cand[norm_cols].astype(float).values - other[norm_cols].astype(float).values)
            if not np.isfinite(diffs).any():
                continue
            dist = float(np.nanmean(diffs))
            if dist < min_feature_distance:
                return True
        return False

    def _select_pass(require_new_diversity: bool, require_nonredundant: bool) -> None:
        for idx, row in merged.iterrows():
            if len(selected_indices) >= num_per_bucket:
                break
            if idx in selected_indices:
                continue
            div_key = "|".join(str(row.get(k, "")) for k in diversity_keys)
            if require_new_diversity and div_key in diversity_seen:
                continue
            if not filter_temporal_neighbors(selected_indices, merged, idx, temporal_gap):
                continue
            if require_nonredundant and _too_redundant(idx):
                continue
            selected_indices.append(idx)
            diversity_seen.add(div_key)
            selected_ids.add(str(row["image_id"]))

    _select_pass(require_new_diversity=True, require_nonredundant=True)
    _select_pass(require_new_diversity=False, require_nonredundant=True)
    _select_pass(require_new_diversity=False, require_nonredundant=False)

    if not selected_indices:
        return pd.DataFrame()

    out_rows = []
    for rank, idx in enumerate(selected_indices, start=1):
        row = merged.loc[idx]
        out_rows.append({
            "image_id": row["image_id"],
            "file_path": row["file_path"],
            "cell_type": row.get("cell_type", ""),
            "well_id": row.get("well_id", ""),
            "fov_id": row.get("fov_id", ""),
            "modality": row.get("modality", ""),
            "time_index": row.get("time_index", ""),
            "time_stage": row.get("time_stage", ""),
            "is_edge_well": row.get("is_edge_well", False),
            "bucket_name": bucket_name,
            "bucket_score": row.get("bucket_score", row.get("bucket_score_bucket", 0.0)),
            "representativeness_score": row.get("representativeness_score", 0.0),
            "instability_score": row.get("instability_score", 0.0),
            "failure_risk_score": row.get("failure_risk_score", 0.0),
            "unlabelable_risk_score": row.get("unlabelable_risk_score", 0.0),
            "sample_value_score": row.get("sample_value_score", 0.0),
            "selection_reason": f"high value and failure-risk signals in {bucket_name}",
            "selected_rank": rank,
        })

    return pd.DataFrame(out_rows)


def run_selection(
    scores_path: Union[str, Path],
    buckets_path: Union[str, Path],
    output_path: Union[str, Path],
    cfg: Dict[str, Any],
    num_per_bucket: int | None = None,
    output_csv: Union[str, Path, None] = None,
    exclude_image_ids: Iterable[str] | None = None,
    force: bool = False,
) -> pd.DataFrame:
    """Select annotation candidates from all buckets."""
    output_path = Path(output_path)
    if output_path.exists() and not force:
        logger.info("Selection results exist, skipping: %s", output_path)
        return load_table(output_path)

    sel_cfg = cfg.get("selection", {})
    n_per = num_per_bucket or sel_cfg.get("num_per_bucket", 30)
    temporal_gap = sel_cfg.get("temporal_gap", 3)
    diversity_keys = sel_cfg.get("diversity_keys", ["cell_type", "modality", "time_stage", "well_id"])
    exclude_buckets = set(sel_cfg.get("exclude_buckets", ["low_value_unlabelable_risk"]))
    redundancy_feature_cols = sel_cfg.get(
        "redundancy_feature_cols",
        ["foreground_ratio", "instance_count", "mean_instance_area", "contrast_score", "blur_score"],
    )
    min_feature_distance = sel_cfg.get("min_feature_distance", 0.15)

    scores_df = load_table(scores_path)
    buckets_df = load_table(buckets_path)
    if exclude_buckets:
        buckets_df = buckets_df[~buckets_df["bucket_name"].isin(exclude_buckets)].copy()

    all_selected = []
    global_selected_ids: Set[str] = set()
    for bucket_name in buckets_df["bucket_name"].unique():
        selected = select_candidates_from_bucket(
            buckets_df,
            scores_df,
            bucket_name,
            n_per,
            temporal_gap,
            diversity_keys,
            excluded_image_ids=exclude_image_ids,
            global_selected_ids=global_selected_ids,
            redundancy_feature_cols=redundancy_feature_cols,
            min_feature_distance=min_feature_distance,
        )
        if not selected.empty:
            all_selected.append(selected)

    if not all_selected:
        result = pd.DataFrame()
    else:
        result = pd.concat(all_selected, ignore_index=True)

    save_table(result, output_path, output_csv)
    logger.info("Selected %d annotation candidates", len(result))
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Select annotation candidates from failure buckets")
    parser.add_argument("--scores", required=True, help="Path to failure_scores.parquet")
    parser.add_argument("--buckets", required=True, help="Path to failure_buckets.parquet")
    parser.add_argument("--num-per-bucket", type=int, default=30)
    parser.add_argument("--output", required=True, help="Output parquet path")
    parser.add_argument("--output-csv", default=None, help="Optional output csv path")
    parser.add_argument("--config", default=None, help="Optional config yaml")
    args = parser.parse_args()

    from .config import load_config

    cfg = load_config(args.config)
    run_selection(
        args.scores, args.buckets, args.output, cfg,
        num_per_bucket=args.num_per_bucket,
        output_csv=args.output_csv,
    )


if __name__ == "__main__":
    main()
