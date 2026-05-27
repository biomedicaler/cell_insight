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
            "filename_pattern": r"^(?P<well_row>[A-H])(?P<well_col>\d{1,2})_(?P<fov_id>\d+)_(?P<modality>[^_]+)_T(?P<time_index>\d+)\.(?P<ext>tif|tiff|png)$",
            "time_stage_quantiles": [0.33, 0.67],
        },
        "inference": {
            "enabled": True,
            "batch_size": 8,
            "cellpose_config": "configs/cellpose_sam2.yaml",
            "checkpoint_path": None,
            "save_format": "tif",
            "skip_existing": True,
        },
        "mask_features": {
            "small_instance_percentile": 5,
            "large_instance_percentile": 95,
            "small_instance_area_threshold": None,
            "large_instance_area_threshold": None,
        },
        "image_quality": {
            "saturation_threshold": 0.98,
            "low_intensity_percentile": 5,
            "high_intensity_percentile": 95,
        },
        "failure_weights": {
            "morphology_failure_score": 0.30,
            "image_quality_failure_score": 0.25,
            "temporal_failure_score": 0.25,
            "stability_failure_score": 0.10,
            "model_disagreement_score": 0.05,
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
            "tta_transforms": [
                "brightness_up",
                "brightness_down",
                "contrast_up",
                "contrast_down",
                "light_blur",
                "horizontal_flip",
            ],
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
        },
        "splits": {
            "eval_size": 100,
            "train_size": 300,
            "temporal_gap": 3,
        },
        "visualization": {
            "montage_cols": 6,
            "montage_rows": 5,
            "overlay_alpha": 0.45,
            "mask_color": [0, 255, 0],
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
