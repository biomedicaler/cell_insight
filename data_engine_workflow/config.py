"""Configuration loading and path helpers for data_engine_workflow."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Optional, Union

import yaml

DEFAULT_CONFIG_PATH = Path(__file__).resolve().parent.parent / "configs" / "data_engine.yaml"


def load_config(config_path: Optional[Union[str, Path]] = None) -> Dict[str, Any]:
    """Load YAML config and merge with built-in defaults."""
    path = Path(config_path) if config_path else DEFAULT_CONFIG_PATH
    with open(path, "r", encoding="utf-8") as f:
        user_cfg = yaml.safe_load(f) or {}
    cfg = _default_config()
    _deep_merge(cfg, user_cfg)
    return cfg


def _default_config() -> Dict[str, Any]:
    return {
        "paths": {
            "metadata_dir": "metadata",
            "inference_dir": "inference",
            "masks_dir": "masks",
            "features_dir": "features",
            "scoring_dir": "scoring",
            "buckets_dir": "buckets",
            "selection_dir": "selection",
            "review_dir": "review",
            "splits_dir": "splits",
        },
        "metadata": {
            "filename_pattern": r"^(?P<well_row>[A-H])(?P<well_col>\d{1,2})[-_]+(?P<fov_id>\d+)[-_]+(?P<modality>[^-_]+)[-_]+T(?P<time_index>\d+)\.(?P<ext>tif|tiff|png)$",
            "time_stage_quantiles": [0.33, 0.67],
            "require_existing_files": True,
        },
        "inference": {
            "enabled": True,
            "batch_size": 8,
            "cellpose_config": "configs/cellpose_sam2.yaml",
            "checkpoint_path": None,
            "save_format": "tif",
            "skip_existing": True,
            "materialize_legacy_base_masks": True,
            "image_batch_size": 4,
            "tile_batch_size": 8,
            "read_workers": 4,
            "read_prefetch": 16,
            "save_workers": 2,
            "save_queue_size": 32,
            "progress_mininterval": 30,
            "progress_miniters": 20,
            "normalization": {
                "low_percentile": 1,
                "high_percentile": 99,
                "clip": True,
                "eps": 1e-6,
            },
        },
        "mask_features": {
            "small_instance_percentile": 5,
            "large_instance_percentile": 95,
            "small_instance_area_threshold": None,
            "large_instance_area_threshold": None,
            "progress_mininterval": 30,
            "progress_miniters": 100,
        },
        "image_quality": {
            "saturation_threshold": 0.98,
            "low_intensity_fraction": 0.02,
            "high_intensity_fraction": 0.98,
            "progress_mininterval": 30,
            "progress_miniters": 100,
        },
        "heuristic_failure_weights": {
            "morphology_failure_score": 0.25,
            "image_mask_inconsistency_score": 0.20,
            "image_quality_failure_score": 0.15,
            "temporal_failure_score": 0.15,
            "stability_failure_score": 0.20,
            "model_disagreement_score": 0.05,
        },
        "representativeness": {
            "feature_weights": {
                "cell_type_frequency": 0.35,
                "foreground_ratio_centrality": 0.15,
                "instance_count_centrality": 0.20,
                "mean_instance_area_centrality": 0.10,
                "contrast_centrality": 0.10,
                "blur_centrality": 0.10,
            },
        },
        "morphology": {
            "zscore_clip": 3.0,
            "feature_weights": {
                "small_instance_ratio": 0.20,
                "large_instance_ratio": 0.20,
                "area_cv": 0.15,
                "foreground_ratio": 0.20,
                "instance_count": 0.25,
            },
        },
        "image_quality_failure": {
            "feature_weights": {
                "blur_score": 0.25,
                "contrast_score": 0.25,
                "saturation_ratio": 0.20,
                "low_intensity_ratio": 0.15,
                "high_intensity_ratio": 0.15,
            },
        },
        "temporal": {
            "window": 1,
            "metrics": ["instance_count", "foreground_ratio", "mean_instance_area"],
            "metric_weights": {
                "instance_count": 0.40,
                "foreground_ratio": 0.30,
                "mean_instance_area": 0.30,
            },
        },
        "stability": {
            "enabled": False,
            "cache_version": "stability_v1",
            "compute_workers": 4,
            "compute_prefetch": 32,
            "progress_mininterval": 30,
            "progress_miniters": 20,
            "boundary_tolerance_px": 3,
            "instance_match_iou_threshold": 0.10,
            "topology_overlap_threshold": 0.10,
            "minimum_instance_count_denominator": 1.0,
            "metric_weights": {
                "foreground_instability": 0.25,
                "boundary_instability": 0.20,
                "instance_instability": 0.45,
                "statistics_instability": 0.10,
            },
            "statistics_weights": {
                "instance_count_change": 0.40,
                "foreground_ratio_change": 0.30,
                "mean_instance_area_change": 0.30,
            },
            "aggregate_weights": {
                "p90": 0.60,
                "mean": 0.40,
            },
            "tta_transforms": [
                "brightness_up",
                "brightness_down",
                "contrast_up",
                "contrast_down",
                "light_blur",
                "horizontal_flip",
                "resize_down",
                "resize_up",
            ],
        },
        "image_mask_consistency": {
            "separation_std_scale": 0.75,
            "eps": 1e-6,
        },
        "unlabelable_risk": {
            "empty_foreground_threshold": 0.002,
            "full_foreground_threshold": 0.85,
            "feature_weights": {
                "image_quality_failure_score": 0.65,
                "empty_mask_score": 0.15,
                "full_mask_score": 0.15,
                "edge_well_score": 0.05,
            },
        },
        "annotation_priority_penalties": {
            "unlabelable_risk_score": 0.30,
        },
        "bucketing": {
            "high_score_quantile": 0.75,
            "low_contrast_quantile": 0.25,
            "high_foreground_quantile": 0.80,
            "high_instance_count_quantile": 0.90,
        },
        "selection": {
            "num_per_bucket": 30,
            "temporal_gap": 3,
            "diversity_keys": ["cell_type", "modality", "time_stage", "well_id"],
            "exclude_buckets": ["low_value_unlabelable_risk"],
            "redundancy_feature_cols": [
                "foreground_ratio", "instance_count", "mean_instance_area",
                "contrast_score", "blur_score",
            ],
            "min_feature_distance": 0.15,
        },
        "splits": {
            "eval_size": 100,
            "train_size": 300,
            "eval_representative_fraction": 0.70,
            "temporal_gap": 3,
        },
        "visualization": {
            "montage_cols": 6,
            "montage_rows": 5,
            "overlay_alpha": 0.45,
            "mask_color": [0, 255, 0],
            "progress_mininterval": 30,
            "progress_miniters": 20,
        },
    }


def _deep_merge(base: Dict[str, Any], override: Dict[str, Any]) -> None:
    for key, value in override.items():
        if key in base and isinstance(base[key], dict) and isinstance(value, dict):
            _deep_merge(base[key], value)
        else:
            base[key] = value


def resolve_output_paths(output_root: Union[str, Path], cfg: Dict[str, Any]) -> Dict[str, Path]:
    """Resolve standard output subdirectories under output_root."""
    root = Path(output_root)
    paths_cfg = cfg.get("paths", {})
    return {name: root / sub for name, sub in paths_cfg.items()}


def get_artifact_path(
    output_root: Union[str, Path],
    cfg: Dict[str, Any],
    category: str,
    filename: str,
) -> Path:
    """Return path for a named artifact, e.g. category='metadata', filename='images_metadata.parquet'."""
    paths = resolve_output_paths(output_root, cfg)
    return paths[category] / filename
