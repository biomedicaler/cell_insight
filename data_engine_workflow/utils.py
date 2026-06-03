"""Shared utilities for data_engine_workflow."""

from __future__ import annotations

import logging
import re
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Union

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


def setup_logging(level: int = logging.INFO) -> None:
    logging.basicConfig(
        level=level,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )


def ensure_dir(path: Union[str, Path]) -> Path:
    p = Path(path)
    p.mkdir(parents=True, exist_ok=True)
    return p


def save_table(
    df: pd.DataFrame,
    parquet_path: Union[str, Path],
    csv_path: Optional[Union[str, Path]] = None,
) -> None:
    """Save DataFrame to parquet and optionally csv backup."""
    parquet_path = Path(parquet_path)
    ensure_dir(parquet_path.parent)
    df.to_parquet(parquet_path, index=False)
    if csv_path is not None:
        csv_path = Path(csv_path)
        ensure_dir(csv_path.parent)
        df.to_csv(csv_path, index=False)


def load_table(path: Union[str, Path]) -> pd.DataFrame:
    path = Path(path)
    if path.suffix == ".parquet":
        return pd.read_parquet(path)
    if path.suffix == ".csv":
        return pd.read_csv(path)
    raise ValueError(f"Unsupported table format: {path}")


def artifact_exists(path: Union[str, Path], force: bool = False) -> bool:
    return Path(path).exists() and not force


def normalize_to_unit(values: np.ndarray, higher_is_worse: Optional[np.ndarray] = None) -> np.ndarray:
    """Min-max normalize array to [0, 1]. NaN preserved."""
    arr = np.asarray(values, dtype=float)
    valid = np.isfinite(arr)
    out = np.full_like(arr, np.nan, dtype=float)
    if valid.sum() == 0:
        return out
    vmin, vmax = arr[valid].min(), arr[valid].max()
    if vmax - vmin < 1e-12:
        out[valid] = 0.5
    else:
        out[valid] = (arr[valid] - vmin) / (vmax - vmin)
    return out


def zscore_to_failure_score(
    values: np.ndarray,
    higher_is_worse: bool = True,
    clip: float = 3.0,
) -> np.ndarray:
    """Convert values to 0-1 failure score via z-score magnitude."""
    arr = np.asarray(values, dtype=float)
    valid = np.isfinite(arr)
    out = np.full_like(arr, np.nan, dtype=float)
    if valid.sum() < 2:
        return out
    mu, sigma = arr[valid].mean(), arr[valid].std()
    if sigma < 1e-12:
        out[valid] = 0.5
        return out
    z = (arr - mu) / sigma
    if not higher_is_worse:
        z = -z
    z = np.clip(z, -clip, clip)
    out[valid] = (z[valid] + clip) / (2 * clip)
    return out


def weighted_score_with_nan(
    scores: Dict[str, np.ndarray],
    weights: Dict[str, float],
) -> np.ndarray:
    """Combine component scores, re-normalizing weights when components are NaN."""
    keys = list(weights.keys())
    n = len(next(iter(scores.values())))
    result = np.zeros(n, dtype=float)
    weight_sum = np.zeros(n, dtype=float)

    for key in keys:
        w = weights[key]
        arr = np.asarray(scores[key], dtype=float)
        valid = np.isfinite(arr)
        result[valid] += w * arr[valid]
        weight_sum[valid] += w

    out = np.full(n, np.nan, dtype=float)
    mask = weight_sum > 0
    out[mask] = result[mask] / weight_sum[mask]
    return out


def compute_time_stages(
    df: pd.DataFrame,
    time_col: str = "time_index",
    quantiles: Sequence[float] = (0.33, 0.67),
    group_cols: Optional[Sequence[str]] = None,
) -> pd.Series:
    """Assign early/middle/late based on global or per-series time quantiles."""
    if group_cols:
        out = pd.Series(["unknown"] * len(df), index=df.index, dtype=object)
        valid_group_cols = [c for c in group_cols if c in df.columns]
        if valid_group_cols:
            for _, grp in df.groupby(valid_group_cols, dropna=False):
                out.loc[grp.index] = compute_time_stages(
                    grp, time_col=time_col, quantiles=quantiles, group_cols=None
                )
            return out

    times = df[time_col].dropna()
    if times.empty:
        return pd.Series(["unknown"] * len(df), index=df.index)
    q1, q2 = times.quantile(list(quantiles))

    def _stage(t: Any) -> str:
        if pd.isna(t):
            return "unknown"
        if t <= q1:
            return "early"
        if t <= q2:
            return "middle"
        return "late"

    return df[time_col].apply(_stage)


def is_edge_well(row: str, col: int) -> bool:
    """Return True if well is on plate edge (row A/H or col 1/12)."""
    return row.upper() in ("A", "H") or col in (1, 12)


def make_image_id(file_path: Union[str, Path]) -> str:
    return Path(file_path).stem


def iter_image_files(image_root: Union[str, Path], extensions: Iterable[str] = (".tif", ".tiff", ".png")) -> List[Path]:
    root = Path(image_root)
    exts = {e.lower() if e.startswith(".") else f".{e.lower()}" for e in extensions}
    files: List[Path] = []
    for p in root.rglob("*"):
        if p.is_file() and p.suffix.lower() in exts:
            files.append(p)
    return sorted(files)


def read_image_grayscale(path: Union[str, Path]) -> np.ndarray:
    """Read image as float32 grayscale, supporting 8/16-bit."""
    import tifffile

    arr = tifffile.imread(str(path))
    if arr.ndim == 3:
        arr = arr[..., 0] if arr.shape[-1] <= 4 else arr[0]
    return arr.astype(np.float32)


def normalize_for_display(img: np.ndarray) -> np.ndarray:
    """Normalize image to uint8 for visualization."""
    arr = img.astype(np.float32)
    valid = np.isfinite(arr)
    if not valid.any():
        return np.zeros(arr.shape, dtype=np.uint8)
    lo, hi = np.percentile(arr[valid], [1, 99])
    if hi - lo < 1e-6:
        hi = lo + 1.0
    scaled = np.clip((arr - lo) / (hi - lo), 0, 1)
    return (scaled * 255).astype(np.uint8)


def temporal_series_key(row: pd.Series) -> str:
    return f"{row.get('cell_type','')}|{row.get('well_id','')}|{row.get('fov_id','')}|{row.get('modality','')}"


def filter_temporal_neighbors(
    selected_indices: List[int],
    df: pd.DataFrame,
    candidate_idx: int,
    temporal_gap: int,
    group_cols: Sequence[str] = ("cell_type", "well_id", "fov_id", "modality"),
) -> bool:
    """Return True if candidate can be added without violating temporal gap."""
    cand = df.loc[candidate_idx]
    cand_time = cand.get("time_index")
    if pd.isna(cand_time):
        return True
    for idx in selected_indices:
        other = df.loc[idx]
        if all(str(cand.get(c, "")) == str(other.get(c, "")) for c in group_cols):
            other_time = other.get("time_index")
            if pd.notna(other_time) and abs(int(cand_time) - int(other_time)) < temporal_gap:
                return False
    return True
