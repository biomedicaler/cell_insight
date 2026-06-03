"""Temporal feature and failure score computation."""

from __future__ import annotations

import logging
from typing import Any, Dict, List

import numpy as np
import pandas as pd

from .utils import weighted_score_with_nan, zscore_to_failure_score

logger = logging.getLogger(__name__)


def compute_temporal_deviation(
    df: pd.DataFrame,
    metric: str,
    window: int = 1,
) -> pd.Series:
    """Compute per-frame deviation from temporal neighbors for one metric."""
    deviations = pd.Series(np.zeros(len(df)), index=df.index, dtype=float)
    group_cols = ["cell_type", "well_id", "fov_id", "modality"]

    for _, grp in df.groupby(group_cols, dropna=False):
        grp = grp.sort_values("time_index")
        vals = grp[metric].astype(float).values
        idxs = grp.index.values
        for i, idx in enumerate(idxs):
            neighbors = []
            for j in range(max(0, i - window), min(len(vals), i + window + 1)):
                if j != i:
                    neighbors.append(vals[j])
            if not neighbors or not np.isfinite(vals[i]):
                deviations.loc[idx] = 0.0
            else:
                deviations.loc[idx] = abs(vals[i] - np.mean(neighbors))
    return deviations


def compute_temporal_failure_score(
    features_df: pd.DataFrame,
    cfg: Dict[str, Any],
) -> pd.DataFrame:
    """Compute temporal_failure_score from mask feature time series."""
    t_cfg = cfg.get("temporal", {})
    metrics = t_cfg.get("metrics", ["instance_count", "foreground_ratio", "mean_instance_area"])
    weights = t_cfg.get("metric_weights", {})
    window = t_cfg.get("window", 1)

    df = features_df.copy()
    component_scores: Dict[str, np.ndarray] = {}
    component_weights: Dict[str, float] = {}

    for metric in metrics:
        if metric not in df.columns:
            continue
        dev = compute_temporal_deviation(df, metric, window=window)
        col = f"temporal_{metric}_deviation"
        df[col] = dev
        score = zscore_to_failure_score(dev.values, higher_is_worse=True)
        component_scores[metric] = score
        component_weights[metric] = float(weights.get(metric, 1.0))

    if component_scores:
        combined = weighted_score_with_nan(component_scores, component_weights)
        df["temporal_failure_score"] = np.nan_to_num(np.clip(combined, 0, 1), nan=0.0)
    else:
        df["temporal_failure_score"] = 0.0

    return df
