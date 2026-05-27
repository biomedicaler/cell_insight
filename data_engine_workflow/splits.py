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

    for idx, row in df.iterrows():
        if len(eval_selected) >= eval_size:
            break
        slice_key = _diversity_key(row, diversity_keys)
        if slice_key in eval_slices and len(eval_slices) < eval_size // 2:
            continue
        if not filter_temporal_neighbors(eval_selected, df, idx, temporal_gap):
            continue
        eval_selected.append(idx)
        eval_slices.add(slice_key)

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
