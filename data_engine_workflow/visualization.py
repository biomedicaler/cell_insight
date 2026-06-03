"""Review visualization for annotation candidates."""

from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import Any, Dict, Union

import cv2

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import tifffile
from tqdm import tqdm

from .utils import ensure_dir, normalize_for_display, read_image_grayscale

logger = logging.getLogger(__name__)


def create_mask_overlay(
    image: np.ndarray,
    mask: np.ndarray,
    alpha: float = 0.45,
    color: tuple = (0, 255, 0),
) -> np.ndarray:
    """Create RGB overlay of instance mask on grayscale image."""
    display = normalize_for_display(image)
    rgb = cv2.cvtColor(display, cv2.COLOR_GRAY2RGB)
    overlay = rgb.copy()
    fg = mask > 0
    overlay[fg] = (
        (1 - alpha) * overlay[fg] + alpha * np.array(color, dtype=np.float32)
    ).astype(np.uint8)

    # Instance boundaries
    boundaries = np.zeros_like(mask, dtype=np.uint8)
    for lab in np.unique(mask):
        if lab == 0:
            continue
        inst = (mask == lab).astype(np.uint8)
        contours, _ = cv2.findContours(inst, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(boundaries, contours, -1, 255, 1)
    overlay[boundaries > 0] = [255, 255, 0]
    return overlay


def save_candidate_overlay(
    candidate_row: pd.Series,
    inference_df: pd.DataFrame,
    output_path: Path,
    cfg: Dict[str, Any],
) -> None:
    """Save single candidate overlay PNG with metadata text."""
    vis_cfg = cfg.get("visualization", {})
    alpha = vis_cfg.get("overlay_alpha", 0.45)
    color = tuple(vis_cfg.get("mask_color", [0, 255, 0]))

    image = read_image_grayscale(candidate_row["file_path"])
    inf_row = inference_df[inference_df["image_id"] == candidate_row["image_id"]]
    if inf_row.empty or not Path(inf_row.iloc[0]["mask_path"]).exists():
        overlay = cv2.cvtColor(normalize_for_display(image), cv2.COLOR_GRAY2RGB)
    else:
        mask = tifffile.imread(str(inf_row.iloc[0]["mask_path"]))
        overlay = create_mask_overlay(image, mask, alpha=alpha, color=color)

    fig, ax = plt.subplots(figsize=(6, 6))
    ax.imshow(overlay)
    ax.axis("off")
    meta_lines = [
        f"ID: {candidate_row['image_id']}",
        f"cell_type: {candidate_row.get('cell_type', '')}",
        f"well: {candidate_row.get('well_id', '')} fov: {candidate_row.get('fov_id', '')}",
        f"modality: {candidate_row.get('modality', '')} T{candidate_row.get('time_index', '')}",
        f"bucket: {candidate_row.get('bucket_name', '')}",
        f"failure_risk: {candidate_row.get('failure_risk_score', 0):.3f}",
        f"reason: {candidate_row.get('selection_reason', '')}",
    ]
    ax.set_title("\n".join(meta_lines), fontsize=8)
    ensure_dir(output_path.parent)
    fig.savefig(str(output_path), dpi=120, bbox_inches="tight", pad_inches=0.1)
    plt.close(fig)


def create_montage(image_paths: list, output_path: Path, cols: int = 6) -> None:
    """Create contact sheet montage from overlay PNG paths."""
    if not image_paths:
        return
    imgs = [cv2.imread(str(p)) for p in image_paths if Path(p).exists()]
    imgs = [im for im in imgs if im is not None]
    if not imgs:
        return

    h = max(im.shape[0] for im in imgs)
    w = max(im.shape[1] for im in imgs)
    n = len(imgs)
    rows = int(np.ceil(n / cols))
    canvas = np.zeros((rows * h, cols * w, 3), dtype=np.uint8)
    for i, im in enumerate(imgs):
        r, c = divmod(i, cols)
        ih, iw = im.shape[:2]
        y0 = r * h + (h - ih) // 2
        x0 = c * w + (w - iw) // 2
        canvas[y0 : y0 + ih, x0 : x0 + iw] = im
    ensure_dir(output_path.parent)
    cv2.imwrite(str(output_path), canvas)


def run_visualization(
    candidates_df: pd.DataFrame,
    inference_df: pd.DataFrame,
    review_dir: Union[str, Path],
    cfg: Dict[str, Any],
    force: bool = False,
) -> None:
    """Generate per-bucket review materials."""
    review_dir = ensure_dir(review_dir)
    vis_cfg = cfg.get("visualization", {})
    cols = vis_cfg.get("montage_cols", 6)

    for bucket_name, grp in candidates_df.groupby("bucket_name"):
        bucket_dir = review_dir / bucket_name
        if bucket_dir.exists() and (bucket_dir / "montage.png").exists() and not force:
            logger.info("Review exists for bucket %s, skipping", bucket_name)
            continue
        ensure_dir(bucket_dir)

        overlay_paths = []
        for _, row in tqdm(
            grp.iterrows(),
            total=len(grp),
            desc=f"Visualize {bucket_name}",
            mininterval=vis_cfg.get("progress_mininterval", 30),
            miniters=vis_cfg.get("progress_miniters", 20),
        ):
            stem = Path(row["file_path"]).stem
            out_png = bucket_dir / f"{stem}_overlay.png"
            save_candidate_overlay(row, inference_df, out_png, cfg)
            overlay_paths.append(out_png)

        grp.to_csv(bucket_dir / "candidates.csv", index=False)
        create_montage(overlay_paths, bucket_dir / "montage.png", cols=cols)
        logger.info("Saved review for bucket %s: %d images", bucket_name, len(grp))
