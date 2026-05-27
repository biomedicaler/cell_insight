"""Representative sample selection from failure buckets."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path
from typing import Any, Dict, List, Set, Union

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
) -> pd.DataFrame:
    """Select diverse high-score candidates from one bucket."""
    merged = bucket_df[bucket_df["bucket_name"] == bucket_name].merge(
        scores_df,
        on="image_id",
        how="inner",
        suffixes=("_bucket", ""),
    )
    if merged.empty:
        return pd.DataFrame()

    merged = merged.sort_values(
        ["bucket_score", "failure_risk_score"],
        ascending=False,
    ).reset_index(drop=True)

    selected_indices: List[int] = []
    diversity_seen: Set[str] = set()

    for idx, row in merged.iterrows():
        if len(selected_indices) >= num_per_bucket:
            break
        div_key = "|".join(str(row.get(k, "")) for k in diversity_keys)
        if not filter_temporal_neighbors(selected_indices, merged, idx, temporal_gap):
            continue
        selected_indices.append(idx)
        diversity_seen.add(div_key)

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
            "failure_risk_score": row.get("failure_risk_score", 0.0),
            "selection_reason": f"high bucket_score and failure_risk in {bucket_name}",
            "selected_rank": rank,
        })

    return pd.DataFrame(out_rows)


def run_selection(
    scores_path: Union[str, Path],
    buckets_path: Union[str, Path],
    output_path: Union[str, Path],
    cfg: Dict[str, Any],
    num_per_bucket: int | None = None,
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

    scores_df = load_table(scores_path)
    buckets_df = load_table(buckets_path)

    all_selected = []
    for bucket_name in buckets_df["bucket_name"].unique():
        selected = select_candidates_from_bucket(
            buckets_df, scores_df, bucket_name, n_per, temporal_gap, diversity_keys
        )
        if not selected.empty:
            all_selected.append(selected)

    if not all_selected:
        result = pd.DataFrame()
    else:
        result = pd.concat(all_selected, ignore_index=True)

    save_table(result, output_path)
    logger.info("Selected %d annotation candidates", len(result))
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Select annotation candidates from failure buckets")
    parser.add_argument("--scores", required=True, help="Path to failure_scores.parquet")
    parser.add_argument("--buckets", required=True, help="Path to failure_buckets.parquet")
    parser.add_argument("--num-per-bucket", type=int, default=30)
    parser.add_argument("--output", required=True, help="Output parquet path")
    parser.add_argument("--config", default=None, help="Optional config yaml")
    args = parser.parse_args()

    from .config import load_config

    cfg = load_config(args.config)
    run_selection(
        args.scores, args.buckets, args.output, cfg,
        num_per_bucket=args.num_per_bucket,
    )


if __name__ == "__main__":
    main()
