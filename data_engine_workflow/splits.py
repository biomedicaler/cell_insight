"""Train/eval split generation from annotation candidates."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path
from typing import Any, Dict, List, Set, Union

import pandas as pd

from .utils import ensure_dir, filter_temporal_neighbors, load_table

logger = logging.getLogger(__name__)


def _diversity_key(row: pd.Series, keys: List[str]) -> str:
    return "|".join(str(row.get(k, "")) for k in keys)


def make_splits(
    candidates_df: pd.DataFrame,
    eval_size: int,
    train_size: int,
    temporal_gap: int,
    diversity_keys: List[str],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split candidates into eval set and train annotation candidates."""
    df = candidates_df.sort_values("failure_risk_score", ascending=False).reset_index(drop=True)

    eval_selected: List[int] = []
    eval_slices: Set[str] = set()

    def _select_eval_pass(require_new_slice: bool) -> None:
        for idx, row in df.iterrows():
            if len(eval_selected) >= eval_size:
                break
            if idx in eval_selected:
                continue
            slice_key = _diversity_key(row, diversity_keys)
            if require_new_slice and slice_key in eval_slices:
                continue
            if not filter_temporal_neighbors(eval_selected, df, idx, temporal_gap):
                continue
            eval_selected.append(idx)
            eval_slices.add(slice_key)

    _select_eval_pass(require_new_slice=True)
    _select_eval_pass(require_new_slice=False)

    eval_df = df.loc[eval_selected].copy()
    eval_ids = set(eval_df["image_id"])

    train_selected: List[int] = []
    for idx, row in df.iterrows():
        if len(train_selected) >= train_size:
            break
        if row["image_id"] in eval_ids:
            continue
        combined = eval_selected + train_selected
        if not filter_temporal_neighbors(combined, df, idx, temporal_gap):
            continue
        train_selected.append(idx)

    train_df = df.loc[train_selected].copy()
    return eval_df, train_df


def _ensure_score_columns(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    defaults = {
        "representativeness_score": 0.0,
        "failure_risk_score": 0.0,
        "instability_score": 0.0,
        "unlabelable_risk_score": 0.0,
        "sample_value_score": 0.0,
    }
    for col, default in defaults.items():
        if col not in out.columns:
            out[col] = default
    out["eval_representative_score"] = (
        out["representativeness_score"] - 0.30 * out["unlabelable_risk_score"]
    ).clip(0, 1)
    out["eval_boundary_score"] = (
        0.40 * out["representativeness_score"]
        + 0.25 * out["failure_risk_score"]
        + 0.25 * out["instability_score"]
        - 0.25 * out["unlabelable_risk_score"]
    ).clip(0, 1)
    return out


def _greedy_select(
    df: pd.DataFrame,
    score_col: str,
    size: int,
    temporal_gap: int,
    diversity_keys: List[str],
    already_selected: List[int] | None = None,
) -> List[int]:
    selected = list(already_selected or [])
    local_selected: List[int] = []
    seen: Set[str] = set()
    ordered = df.sort_values(score_col, ascending=False).reset_index()

    def _pass(require_new_slice: bool) -> None:
        for _, row in ordered.iterrows():
            if len(local_selected) >= size:
                break
            original_idx = int(row["index"])
            if original_idx in selected or original_idx in local_selected:
                continue
            slice_key = _diversity_key(row, diversity_keys)
            if require_new_slice and slice_key in seen:
                continue
            candidate_pool = selected + local_selected
            if not filter_temporal_neighbors(candidate_pool, df, original_idx, temporal_gap):
                continue
            local_selected.append(original_idx)
            seen.add(slice_key)

    _pass(require_new_slice=True)
    _pass(require_new_slice=False)
    return local_selected


def make_eval_set(
    scores_df: pd.DataFrame,
    eval_size: int,
    representative_fraction: float,
    temporal_gap: int,
    diversity_keys: List[str],
) -> pd.DataFrame:
    """Select a fixed target-domain eval set before boundary annotation selection."""
    df = _ensure_score_columns(scores_df).reset_index(drop=True)
    if df.empty or eval_size <= 0:
        return df.head(0)

    main_n = int(round(eval_size * representative_fraction))
    main_n = min(max(main_n, 0), eval_size)
    boundary_n = eval_size - main_n

    main_indices = _greedy_select(
        df,
        "eval_representative_score",
        main_n,
        temporal_gap,
        diversity_keys,
    )
    boundary_indices = _greedy_select(
        df,
        "eval_boundary_score",
        boundary_n,
        temporal_gap,
        diversity_keys,
        already_selected=main_indices,
    )
    selected = main_indices + boundary_indices
    result = df.loc[selected].copy()
    roles = ["main_distribution"] * len(main_indices) + ["boundary_slice"] * len(boundary_indices)
    result["eval_role"] = roles
    result["selected_rank"] = range(1, len(result) + 1)
    return result


def run_eval_selection(
    scores_path: Union[str, Path],
    output_dir: Union[str, Path],
    cfg: Dict[str, Any],
    eval_size: int | None = None,
    force: bool = False,
) -> pd.DataFrame:
    """Generate target_eval_set.csv directly from scored sample profiles."""
    output_dir = ensure_dir(output_dir)
    eval_path = output_dir / "target_eval_set.csv"
    eval_parquet = output_dir / "target_eval_set.parquet"
    if eval_path.exists() and eval_parquet.exists() and not force:
        logger.info("Eval set exists, skipping: %s", eval_path)
        return pd.read_csv(eval_path)

    split_cfg = cfg.get("splits", {})
    eval_n = eval_size or split_cfg.get("eval_size", 100)
    representative_fraction = split_cfg.get("eval_representative_fraction", 0.70)
    temporal_gap = split_cfg.get("temporal_gap", 3)
    diversity_keys = cfg.get("selection", {}).get(
        "diversity_keys", ["cell_type", "modality", "time_stage", "well_id"]
    )
    scores_df = load_table(scores_path)
    eval_df = make_eval_set(scores_df, eval_n, representative_fraction, temporal_gap, diversity_keys)
    eval_df.to_csv(eval_path, index=False)
    eval_df.to_parquet(eval_parquet, index=False)
    logger.info("Target eval set: %d", len(eval_df))
    return eval_df


def run_splits(
    candidates_path: Union[str, Path],
    output_dir: Union[str, Path],
    cfg: Dict[str, Any],
    eval_size: int | None = None,
    train_size: int | None = None,
    force: bool = False,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Generate eval and train candidate splits."""
    output_dir = ensure_dir(output_dir)
    eval_path = output_dir / "target_eval_set.csv"
    train_path = output_dir / "annotation_train_candidates.csv"

    if eval_path.exists() and train_path.exists() and not force:
        logger.info("Splits exist, skipping: %s", output_dir)
        return pd.read_csv(eval_path), pd.read_csv(train_path)

    split_cfg = cfg.get("splits", {})
    eval_n = eval_size or split_cfg.get("eval_size", 100)
    train_n = train_size or split_cfg.get("train_size", 300)
    temporal_gap = split_cfg.get("temporal_gap", 3)
    diversity_keys = cfg.get("selection", {}).get(
        "diversity_keys", ["cell_type", "modality", "time_stage", "well_id"]
    )

    candidates_df = load_table(candidates_path)
    eval_df, train_df = make_splits(candidates_df, eval_n, train_n, temporal_gap, diversity_keys)

    eval_df.to_csv(eval_path, index=False)
    train_df.to_csv(train_path, index=False)
    logger.info("Eval set: %d, Train candidates: %d", len(eval_df), len(train_df))
    return eval_df, train_df


def main() -> None:
    parser = argparse.ArgumentParser(description="Make eval/train splits from candidates")
    parser.add_argument("--candidates", required=True)
    parser.add_argument("--eval-size", type=int, default=100)
    parser.add_argument("--train-size", type=int, default=300)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--config", default=None)
    args = parser.parse_args()

    from .config import load_config

    cfg = load_config(args.config)
    run_splits(
        args.candidates, args.output_dir, cfg,
        eval_size=args.eval_size, train_size=args.train_size,
    )


if __name__ == "__main__":
    main()
