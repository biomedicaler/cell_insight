"""TTA-based inference stability scoring (optional, high compute cost)."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Union

import cv2
import numpy as np
import pandas as pd
from tqdm import tqdm

from .inference import iter_prefetched
from .mask_cache import load_mask, mask_suffix, resolve_base_mask_path, tta_mask_path
from .mask_features import compute_mask_stats_single, resolve_area_thresholds
from .utils import save_table

logger = logging.getLogger(__name__)


def brightness_transform(img: np.ndarray, factor: float) -> np.ndarray:
    """Adjust a normalized image while preserving the [0, 1] input range."""
    out = img * factor
    return np.clip(out, 0, 1)


def contrast_transform(img: np.ndarray, factor: float) -> np.ndarray:
    """Adjust contrast of a normalized image while preserving its input range."""
    mean = img.mean()
    out = (img - mean) * factor + mean
    return np.clip(out, 0, 1)


def light_blur_transform(img: np.ndarray) -> np.ndarray:
    return cv2.GaussianBlur(img, (3, 3), 0)


def horizontal_flip_transform(img: np.ndarray) -> np.ndarray:
    return np.flip(img, axis=1)


def resize_transform(img: np.ndarray, factor: float) -> np.ndarray:
    return cv2.resize(img, None, fx=factor, fy=factor, interpolation=cv2.INTER_LINEAR)


def _resize_mask_to_shape(mask: np.ndarray, target_shape: tuple[int, int]) -> np.ndarray:
    height, width = target_shape
    return cv2.resize(mask, (width, height), interpolation=cv2.INTER_NEAREST)


TTA_REGISTRY: Dict[str, Callable[[np.ndarray], np.ndarray]] = {
    "brightness_up": lambda x: brightness_transform(x, 1.10),
    "brightness_down": lambda x: brightness_transform(x, 0.90),
    "contrast_up": lambda x: contrast_transform(x, 1.10),
    "contrast_down": lambda x: contrast_transform(x, 0.90),
    "light_blur": light_blur_transform,
    "horizontal_flip": horizontal_flip_transform,
    "resize_down": lambda x: resize_transform(x, 0.90),
    "resize_up": lambda x: resize_transform(x, 1.10),
}

TTA_INVERSE_REGISTRY: Dict[str, Callable[[np.ndarray, tuple[int, int]], np.ndarray]] = {
    "horizontal_flip": lambda x, _shape: np.flip(x, axis=1),
    "resize_down": _resize_mask_to_shape,
    "resize_up": _resize_mask_to_shape,
}


def _foreground_iou(a: np.ndarray, b: np.ndarray) -> float:
    af = a > 0
    bf = b > 0
    union = np.logical_or(af, bf).sum()
    if union == 0:
        return 1.0
    return float(np.logical_and(af, bf).sum() / union)


def _foreground_dice(a: np.ndarray, b: np.ndarray) -> float:
    af = a > 0
    bf = b > 0
    total = af.sum() + bf.sum()
    if total == 0:
        return 1.0
    return float(2.0 * np.logical_and(af, bf).sum() / total)


def _instance_boundary(mask: np.ndarray) -> np.ndarray:
    """Return instance boundaries, including borders between touching labels."""
    labels = np.asarray(mask)
    padded = np.pad(labels, 1, mode="constant", constant_values=0)
    center = padded[1:-1, 1:-1]
    boundary = np.zeros(labels.shape, dtype=bool)
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            if dy == 0 and dx == 0:
                continue
            neighbor = padded[1 + dy:1 + dy + labels.shape[0], 1 + dx:1 + dx + labels.shape[1]]
            boundary |= (center > 0) & (neighbor != center)
    return boundary


def _boundary_f1(a: np.ndarray, b: np.ndarray, tolerance_px: int) -> float:
    a_boundary = _instance_boundary(a)
    b_boundary = _instance_boundary(b)
    if not a_boundary.any() and not b_boundary.any():
        return 1.0
    if not a_boundary.any() or not b_boundary.any():
        return 0.0

    kernel = np.ones((3, 3), dtype=np.uint8)
    iterations = max(int(tolerance_px), 0)
    if iterations:
        a_near = cv2.dilate(a_boundary.astype(np.uint8), kernel, iterations=iterations) > 0
        b_near = cv2.dilate(b_boundary.astype(np.uint8), kernel, iterations=iterations) > 0
    else:
        a_near = a_boundary
        b_near = b_boundary
    precision = float(b_near[a_boundary].mean())
    recall = float(a_near[b_boundary].mean())
    if precision + recall == 0:
        return 0.0
    return float(2.0 * precision * recall / (precision + recall))


def _instance_overlap_records(a: np.ndarray, b: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    a_flat = np.asarray(a).ravel()
    b_flat = np.asarray(b).ravel()
    a_ids, a_counts = np.unique(a_flat[a_flat > 0], return_counts=True)
    b_ids, b_counts = np.unique(b_flat[b_flat > 0], return_counts=True)
    both = (a_flat > 0) & (b_flat > 0)
    if not both.any():
        return a_counts.astype(float), b_counts.astype(float), np.empty((0, 3), dtype=float)

    a_idx = np.searchsorted(a_ids, a_flat[both])
    b_idx = np.searchsorted(b_ids, b_flat[both])
    encoded = a_idx.astype(np.int64) * max(len(b_ids), 1) + b_idx
    pair_ids, intersections = np.unique(encoded, return_counts=True)
    pair_a_idx = pair_ids // max(len(b_ids), 1)
    pair_b_idx = pair_ids % max(len(b_ids), 1)
    pairs = np.column_stack([pair_a_idx, pair_b_idx, intersections]).astype(float)
    return a_counts.astype(float), b_counts.astype(float), pairs


def _instance_matching_stats(
    a: np.ndarray,
    b: np.ndarray,
    match_iou_threshold: float,
    topology_overlap_threshold: float,
) -> Dict[str, float]:
    a_counts, b_counts, pairs = _instance_overlap_records(a, b)
    a_n, b_n = len(a_counts), len(b_counts)
    if a_n == 0 and b_n == 0:
        return {
            "matched_instance_iou": 1.0,
            "unmatched_base_ratio": 0.0,
            "unmatched_variant_ratio": 0.0,
            "split_risk": 0.0,
            "merge_risk": 0.0,
            "instance_instability": 0.0,
        }
    if a_n == 0 or b_n == 0:
        return {
            "matched_instance_iou": 0.0,
            "unmatched_base_ratio": float(a_n > 0),
            "unmatched_variant_ratio": float(b_n > 0),
            "split_risk": 0.0,
            "merge_risk": 0.0,
            "instance_instability": 1.0,
        }

    if len(pairs):
        a_idx = pairs[:, 0].astype(int)
        b_idx = pairs[:, 1].astype(int)
        intersections = pairs[:, 2]
        ious = intersections / (a_counts[a_idx] + b_counts[b_idx] - intersections)
        order = np.argsort(-ious)
    else:
        a_idx = np.array([], dtype=int)
        b_idx = np.array([], dtype=int)
        intersections = np.array([], dtype=float)
        ious = np.array([], dtype=float)
        order = np.array([], dtype=int)

    matched_a: set[int] = set()
    matched_b: set[int] = set()
    matched_ious: List[float] = []
    for pair_idx in order:
        ai = int(a_idx[pair_idx])
        bi = int(b_idx[pair_idx])
        iou = float(ious[pair_idx])
        if iou < match_iou_threshold:
            break
        if ai in matched_a or bi in matched_b:
            continue
        matched_a.add(ai)
        matched_b.add(bi)
        matched_ious.append(iou)

    significant_a_links = np.zeros(a_n, dtype=int)
    significant_b_links = np.zeros(b_n, dtype=int)
    if len(pairs):
        significant = (
            (intersections / a_counts[a_idx] >= topology_overlap_threshold)
            | (intersections / b_counts[b_idx] >= topology_overlap_threshold)
        )
        np.add.at(significant_a_links, a_idx[significant], 1)
        np.add.at(significant_b_links, b_idx[significant], 1)

    matched_iou = float(np.mean(matched_ious)) if matched_ious else 0.0
    unmatched_base = float((a_n - len(matched_a)) / a_n)
    unmatched_variant = float((b_n - len(matched_b)) / b_n)
    split_risk = float((significant_a_links > 1).mean())
    merge_risk = float((significant_b_links > 1).mean())
    unmatched_penalty = 0.5 * (unmatched_base + unmatched_variant)
    topology_penalty = 0.5 * (split_risk + merge_risk)
    instance_instability = float(np.clip(
        0.50 * (1.0 - matched_iou) + 0.30 * unmatched_penalty + 0.20 * topology_penalty,
        0,
        1,
    ))
    return {
        "matched_instance_iou": matched_iou,
        "unmatched_base_ratio": unmatched_base,
        "unmatched_variant_ratio": unmatched_variant,
        "split_risk": split_risk,
        "merge_risk": merge_risk,
        "instance_instability": instance_instability,
    }


def _relative_change(a: float, b: float, minimum_denominator: float = 1e-6) -> float:
    return float(abs(a - b) / max(abs(a), abs(b), minimum_denominator))


def compute_mask_pair_stability(
    base_mask: np.ndarray,
    variant_mask: np.ndarray,
    base_stats: Dict[str, float],
    variant_stats: Dict[str, float],
    cfg: Optional[Dict[str, Any]] = None,
) -> Dict[str, float]:
    """Compute interpretable instability metrics for one base/TTA mask pair."""
    stab_cfg = (cfg or {}).get("stability", cfg or {})
    metric_weights = stab_cfg.get("metric_weights", {})
    stats_weights = stab_cfg.get("statistics_weights", {})
    boundary_tolerance = stab_cfg.get("boundary_tolerance_px", 3)
    match_iou_threshold = stab_cfg.get("instance_match_iou_threshold", 0.10)
    topology_overlap_threshold = stab_cfg.get("topology_overlap_threshold", 0.10)

    foreground_iou = _foreground_iou(base_mask, variant_mask)
    foreground_dice = _foreground_dice(base_mask, variant_mask)
    boundary_f1 = _boundary_f1(base_mask, variant_mask, boundary_tolerance)
    instance = _instance_matching_stats(
        base_mask,
        variant_mask,
        match_iou_threshold,
        topology_overlap_threshold,
    )
    instance_count_change = _relative_change(
        base_stats.get("instance_count", 0.0),
        variant_stats.get("instance_count", 0.0),
        stab_cfg.get("minimum_instance_count_denominator", 1.0),
    )
    foreground_ratio_change = abs(
        base_stats.get("foreground_ratio", 0.0) - variant_stats.get("foreground_ratio", 0.0)
    )
    mean_instance_area_change = _relative_change(
        base_stats.get("mean_instance_area", 0.0),
        variant_stats.get("mean_instance_area", 0.0),
    )
    statistics_instability = (
        stats_weights.get("instance_count_change", 0.40) * instance_count_change
        + stats_weights.get("foreground_ratio_change", 0.30) * foreground_ratio_change
        + stats_weights.get("mean_instance_area_change", 0.30) * mean_instance_area_change
    ) / max(sum(stats_weights.values()) if stats_weights else 1.0, 1e-12)

    foreground_instability = 1.0 - foreground_dice
    boundary_instability = 1.0 - boundary_f1
    tta_instability = (
        metric_weights.get("foreground_instability", 0.25) * foreground_instability
        + metric_weights.get("boundary_instability", 0.20) * boundary_instability
        + metric_weights.get("instance_instability", 0.45) * instance["instance_instability"]
        + metric_weights.get("statistics_instability", 0.10) * statistics_instability
    ) / max(sum(metric_weights.values()) if metric_weights else 1.0, 1e-12)

    return {
        "foreground_iou": foreground_iou,
        "foreground_dice": foreground_dice,
        "foreground_instability": float(np.clip(foreground_instability, 0, 1)),
        "boundary_f1": boundary_f1,
        "boundary_instability": float(np.clip(boundary_instability, 0, 1)),
        **instance,
        "miss_risk": instance["unmatched_base_ratio"],
        "new_instance_risk": instance["unmatched_variant_ratio"],
        "instance_count_change": instance_count_change,
        "foreground_ratio_change": foreground_ratio_change,
        "mean_instance_area_change": mean_instance_area_change,
        "statistics_instability": float(np.clip(statistics_instability, 0, 1)),
        "tta_instability_score": float(np.clip(tta_instability, 0, 1)),
        "base_empty_mask": bool((base_mask > 0).sum() == 0),
        "variant_empty_mask": bool((variant_mask > 0).sum() == 0),
        "base_full_mask": bool((base_mask > 0).sum() == base_mask.size),
        "variant_full_mask": bool((variant_mask > 0).sum() == variant_mask.size),
    }


def _aggregate_metric(details: List[Dict[str, Any]], key: str, cfg: Dict[str, Any]) -> float:
    values = np.array([detail[key] for detail in details], dtype=float)
    agg_weights = cfg.get("stability", cfg).get("aggregate_weights", {})
    p90_weight = agg_weights.get("p90", 0.60)
    mean_weight = agg_weights.get("mean", 0.40)
    return float((p90_weight * np.percentile(values, 90) + mean_weight * values.mean())
                 / max(p90_weight + mean_weight, 1e-12))


def aggregate_stability_details(
    details: List[Dict[str, Any]],
    cfg: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Aggregate per-transform instability while preserving review-oriented summaries."""
    cfg = cfg or {}
    if not details:
        return {"stability_failure_score": np.nan, "model_instability_score": np.nan}

    keys = [
        "foreground_instability", "boundary_instability", "instance_instability",
        "statistics_instability", "split_risk", "merge_risk", "miss_risk", "new_instance_risk",
    ]
    out: Dict[str, Any] = {f"{key}_score": _aggregate_metric(details, key, cfg) for key in keys}
    scores = np.array([detail["tta_instability_score"] for detail in details], dtype=float)
    out["tta_instability_mean"] = float(scores.mean())
    out["tta_instability_p90"] = float(np.percentile(scores, 90))
    out["tta_instability_max"] = float(scores.max())
    out["foreground_iou_mean"] = float(np.mean([detail["foreground_iou"] for detail in details]))
    out["foreground_iou_min"] = float(np.min([detail["foreground_iou"] for detail in details]))
    out["foreground_dice_mean"] = float(np.mean([detail["foreground_dice"] for detail in details]))
    out["foreground_dice_min"] = float(np.min([detail["foreground_dice"] for detail in details]))
    out["worst_transform"] = str(details[int(scores.argmax())]["transform_name"])
    out["tta_empty_mask_count"] = int(sum(detail["variant_empty_mask"] for detail in details))
    out["tta_full_mask_count"] = int(sum(detail["variant_full_mask"] for detail in details))
    out["base_empty_mask"] = bool(details[0]["base_empty_mask"])
    out["base_full_mask"] = bool(details[0]["base_full_mask"])
    out["all_tta_empty_mask"] = bool(out["tta_empty_mask_count"] == len(details))
    out["all_tta_full_mask"] = bool(out["tta_full_mask_count"] == len(details))
    out["stable_empty_mask"] = bool(out["base_empty_mask"] and out["all_tta_empty_mask"])
    out["stable_full_mask"] = bool(out["base_full_mask"] and out["all_tta_full_mask"])
    out["model_instability_score"] = _aggregate_metric(details, "tta_instability_score", cfg)
    out["stability_failure_score"] = out["model_instability_score"]
    return out


def compute_stability_stats(
    base_stats: Dict[str, float],
    variant_stats: List[Dict[str, float]],
    base_mask: Optional[np.ndarray] = None,
    variant_masks: Optional[List[np.ndarray]] = None,
    transform_names: Optional[List[str]] = None,
    cfg: Optional[Dict[str, Any]] = None,
    details_out: Optional[List[Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """Compute aggregate stability metrics, retaining legacy CV summaries."""
    keys = ["instance_count", "foreground_ratio", "mean_instance_area"]
    out: Dict[str, Any] = {}
    for key in keys:
        vals = [base_stats.get(key, 0.0)] + [s.get(key, 0.0) for s in variant_stats]
        vals = np.array(vals, dtype=float)
        mean = vals.mean()
        out[f"{key}_cv"] = float(vals.std() / mean) if mean > 1e-6 else 0.0
    if base_mask is not None and variant_masks:
        names = transform_names or [f"variant_{i}" for i in range(len(variant_masks))]
        details = []
        for name, stats, mask in zip(names, variant_stats, variant_masks):
            detail = compute_mask_pair_stability(base_mask, mask, base_stats, stats, cfg)
            detail["transform_name"] = name
            details.append(detail)
        if details_out is not None:
            details_out.extend(details)
        out.update(aggregate_stability_details(details, cfg))
    else:
        out["foreground_iou_mean"] = np.nan
        out["foreground_iou_min"] = np.nan
        out["stability_failure_score"] = np.nan
        out["model_instability_score"] = np.nan
    return out


def stability_details_path(output_parquet: Union[str, Path]) -> Path:
    output_parquet = Path(output_parquet)
    return output_parquet.with_name(f"{output_parquet.stem}_by_transform{output_parquet.suffix}")


def run_stability_scoring(
    metadata_df: pd.DataFrame,
    masks_dir: Union[str, Path],
    output_parquet: Union[str, Path],
    cfg: Dict[str, Any],
    force: bool = False,
) -> pd.DataFrame:
    """Compute stability metrics from cached base and TTA masks without inference."""
    output_parquet = Path(output_parquet)
    masks_dir = Path(masks_dir)
    stab_cfg = cfg.get("stability", {})
    cache_namespace = stab_cfg.get("cache_version")
    cache_version = str(cache_namespace or "legacy")
    if not stab_cfg.get("enabled", False):
        logger.info("Stability scoring disabled in config")
        if output_parquet.exists():
            return pd.read_parquet(output_parquet)
        df = metadata_df[["image_id"]].copy()
        df["stability_failure_score"] = np.nan
        save_table(df, output_parquet)
        return df

    if output_parquet.exists() and not force:
        cached = pd.read_parquet(output_parquet)
        cached_versions = cached.get("stability_cache_version")
        if cached_versions is not None and cached_versions.astype(str).eq(cache_version).all():
            return cached
        logger.info("Stability cache version changed, recomputing: %s", output_parquet)

    transforms = stab_cfg.get("tta_transforms", list(TTA_REGISTRY.keys()))
    suffix = mask_suffix(cfg)
    all_areas = np.array([], dtype=float)
    small_th, large_th = resolve_area_thresholds(all_areas, cfg)
    compute_workers = stab_cfg.get("compute_workers", 4)
    compute_prefetch = stab_cfg.get("compute_prefetch", 32)

    def _compute_row(row: Dict[str, Any]) -> Dict[str, Any]:
        rec: Dict[str, Any] = {
            "image_id": row["image_id"],
            "stability_cache_version": cache_version,
        }
        try:
            base_path = resolve_base_mask_path(masks_dir, row, suffix=suffix)
            if base_path is None:
                raise FileNotFoundError("base mask cache missing")
            base_mask = load_mask(base_path)
            base_stats = compute_mask_stats_single(base_mask, small_th, large_th)

            variant_stats = []
            variant_masks = []
            loaded_transforms = []
            missing_transforms = []
            for transform_name in transforms:
                variant_path = tta_mask_path(
                    masks_dir,
                    transform_name,
                    row,
                    suffix=suffix,
                    cache_version=cache_namespace,
                )
                if not variant_path.exists():
                    missing_transforms.append(transform_name)
                    continue
                variant_mask = load_mask(variant_path)
                inverse_fn = TTA_INVERSE_REGISTRY.get(transform_name)
                if inverse_fn is not None:
                    variant_mask = inverse_fn(variant_mask, base_mask.shape)
                if variant_mask.shape != base_mask.shape:
                    raise ValueError(
                        f"TTA mask shape mismatch for {transform_name}: "
                        f"{variant_mask.shape} != {base_mask.shape}"
                    )
                variant_masks.append(variant_mask)
                variant_stats.append(compute_mask_stats_single(variant_mask, small_th, large_th))
                loaded_transforms.append(transform_name)

            if missing_transforms:
                raise FileNotFoundError(f"TTA mask cache missing: {','.join(missing_transforms)}")
            row_details: List[Dict[str, Any]] = []
            rec.update(compute_stability_stats(
                base_stats,
                variant_stats,
                base_mask,
                variant_masks,
                transform_names=loaded_transforms,
                cfg=cfg,
                details_out=row_details,
            ))
            for detail in row_details:
                detail["image_id"] = row["image_id"]
            rec["_transform_details"] = row_details
            rec["base_mask_path"] = str(base_path)
            rec["tta_mask_count"] = len(variant_masks)
        except Exception as exc:
            rec["stability_failure_score"] = np.nan
            rec["error_message"] = str(exc)
        return rec

    records = list(tqdm(
        iter_prefetched(
            (row.to_dict() for _, row in metadata_df.iterrows()),
            _compute_row,
            compute_workers,
            compute_prefetch,
        ),
        total=len(metadata_df),
        desc="Stability",
        mininterval=stab_cfg.get("progress_mininterval", 30),
        miniters=stab_cfg.get("progress_miniters", 20),
    ))

    detail_records = [
        detail
        for record in records
        for detail in record.pop("_transform_details", [])
    ]
    df = pd.DataFrame(records)
    save_table(df, output_parquet)
    save_table(pd.DataFrame(detail_records), stability_details_path(output_parquet))
    return df
