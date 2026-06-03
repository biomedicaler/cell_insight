#!/usr/bin/env python3
"""Cache readable base and TTA Cellpose-SAM masks for the data engine."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from data_engine_workflow.config import load_config, resolve_output_paths
from data_engine_workflow.inference import run_inference
from data_engine_workflow.metadata import run_metadata_parsing
from data_engine_workflow.tta_inference import run_tta_inference
from data_engine_workflow.utils import ensure_dir, setup_logging


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Cache base and TTA Cellpose-SAM masks")
    parser.add_argument("--input-csv", required=True, help="CSV with image_path and cell_type")
    parser.add_argument("--output-root", required=True, help="Data engine output root")
    parser.add_argument(
        "--config",
        default=str(PROJECT_ROOT / "configs" / "data_engine.yaml"),
        help="Data engine config yaml",
    )
    parser.add_argument("--cellpose-config", default=None, help="Optional model config override")
    parser.add_argument("--checkpoint-path", default=None, help="Optional model checkpoint override")
    parser.add_argument("--force", action="store_true", help="Recompute masks even if cached")
    parser.add_argument("--base-only", action="store_true", help="Cache base masks only")
    parser.add_argument("--tta-only", action="store_true", help="Cache TTA masks only")
    return parser.parse_args()


def main() -> None:
    setup_logging()
    args = parse_args()
    if args.base_only and args.tta_only:
        raise ValueError("--base-only and --tta-only cannot be used together")

    cfg = load_config(args.config)
    if args.cellpose_config:
        cfg.setdefault("inference", {})["cellpose_config"] = args.cellpose_config
    if args.checkpoint_path:
        cfg.setdefault("inference", {})["checkpoint_path"] = args.checkpoint_path

    paths = resolve_output_paths(args.output_root, cfg)
    for path in paths.values():
        ensure_dir(path)

    metadata_parquet = paths["metadata_dir"] / "images_metadata.parquet"
    metadata_df = run_metadata_parsing(
        image_root=None,
        input_csv=args.input_csv,
        output_parquet=metadata_parquet,
        output_csv=metadata_parquet.with_suffix(".csv"),
        pattern=cfg.get("metadata", {}).get("filename_pattern", ""),
        require_existing=cfg.get("metadata", {}).get("require_existing_files", True),
        force=args.force,
    )

    if not args.tta_only:
        run_inference(
            metadata_df,
            paths["masks_dir"],
            paths["inference_dir"] / "inference_results.parquet",
            cfg,
            force=args.force,
        )

    if not args.base_only:
        run_tta_inference(
            metadata_df,
            paths["masks_dir"],
            paths["inference_dir"] / "tta_inference_results.parquet",
            cfg,
            force=args.force,
        )


if __name__ == "__main__":
    main()

    """
    nohup python scripts/run_cached_cellpose_inference.py \
    --input-csv /home/wsy_cellspace/data/all_phase_cell_type1.csv \
    --output-root /mnt/disk1/cell_space/data_sample_select/data_engine_v1 \
    --tta-only
    """