"""Image quality feature extraction."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Dict, List, Union

import cv2
import numpy as np
import pandas as pd
from tqdm import tqdm

from .utils import read_image_grayscale, save_table

logger = logging.getLogger(__name__)


def compute_image_quality_single(img: np.ndarray, cfg: Dict[str, Any]) -> Dict[str, float]:
    """Compute image quality metrics for one grayscale image."""
    iq_cfg = cfg.get("image_quality", {})
    arr = img.astype(np.float32)
    if arr.ndim > 2:
        arr = arr[..., 0]
    total = arr.size
    mean_int = float(arr.mean())
    std_int = float(arr.std())

    p5, p95 = np.percentile(arr, [5, 95])
    contrast_score = float(p95 - p5)

    arr64 = arr.astype(np.float64)
    lap = cv2.Laplacian(arr64, cv2.CV_64F)
    blur_score = float(lap.var())

    max_val = float(arr.max()) if arr.max() > 0 else 1.0
    sat_thresh = iq_cfg.get("saturation_threshold", 0.98)
    saturation_ratio = float((arr >= max_val * sat_thresh).sum() / max(total, 1))

    lo_p = iq_cfg.get("low_intensity_percentile", 5)
    hi_p = iq_cfg.get("high_intensity_percentile", 95)
    lo_val = np.percentile(arr, lo_p)
    hi_val = np.percentile(arr, hi_p)
    low_intensity_ratio = float((arr <= lo_val).sum() / max(total, 1))
    high_intensity_ratio = float((arr >= hi_val).sum() / max(total, 1))

    arr_u8 = ((arr - arr.min()) / max(arr.max() - arr.min(), 1e-6) * 255).astype(np.uint8)
    blurred = cv2.GaussianBlur(arr_u8, (5, 5), 0).astype(np.float32)
    residual = arr_u8.astype(np.float32) - blurred
    noise_proxy = float(np.abs(residual).mean())

    return {
        "mean_intensity": mean_int,
        "std_intensity": std_int,
        "contrast_score": contrast_score,
        "blur_score": blur_score,
        "saturation_ratio": saturation_ratio,
        "low_intensity_ratio": low_intensity_ratio,
        "high_intensity_ratio": high_intensity_ratio,
        "noise_proxy": noise_proxy,
    }


def run_image_quality_features(
    metadata_df: pd.DataFrame,
    output_parquet: Union[str, Path],
    cfg: Dict[str, Any],
    force: bool = False,
) -> pd.DataFrame:
    """Compute image quality features for all images."""
    output_parquet = Path(output_parquet)
    if output_parquet.exists() and not force:
        logger.info("Image quality features exist, skipping: %s", output_parquet)
        return pd.read_parquet(output_parquet)

    records: List[Dict[str, Any]] = []
    for _, row in tqdm(metadata_df.iterrows(), total=len(metadata_df), desc="Image quality"):
        fp = Path(row["file_path"])
        rec: Dict[str, Any] = {"image_id": row["image_id"], "file_path": str(fp)}
        try:
            img = read_image_grayscale(fp)
            rec.update(compute_image_quality_single(img, cfg))
            rec["feature_status"] = "success"
        except Exception as exc:
            rec["feature_status"] = "failed"
            rec["error_message"] = str(exc)
        records.append(rec)

    df = pd.DataFrame(records)
    save_table(df, output_parquet)
    return df
