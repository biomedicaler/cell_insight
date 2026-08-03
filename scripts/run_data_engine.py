#!/usr/bin/env python3
"""Main entry point for data_engine_workflow."""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path
from typing import Dict

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from data_engine_workflow.bucketing import run_bucketing
from data_engine_workflow.config import load_config, resolve_output_paths
from data_engine_workflow.image_quality import run_image_quality_features
from data_engine_workflow.inference import run_inference
from data_engine_workflow.mask_features import run_mask_features
from data_engine_workflow.metadata import run_metadata_parsing
from data_engine_workflow.scoring import run_failure_scoring
from data_engine_workflow.selection import run_selection
from data_engine_workflow.splits import run_eval_selection
from data_engine_workflow.stability import run_stability_scoring
from data_engine_workflow.tta_inference import run_tta_inference
from data_engine_workflow.utils import ensure_dir, setup_logging
from data_engine_workflow.visualization import run_visualization

logger = logging.getLogger(__name__)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run data engine workflow for failure mining and sample selection",
    )
    parser.add_argument("--input-csv", default=None, help="CSV with image_path and cell_type")
    parser.add_argument("--image-root", default=None, help="Root directory of images")
    parser.add_argument("--cell-type-csv", default=None, help="CSV with image_path and cell_type")
    parser.add_argument(
        "--output-root",
        default="/home/wsy_cellspace/data/results/test",
        help="Output root directory",
    )
    parser.add_argument(
        "--config",
        default=str(PROJECT_ROOT / "configs" / "data_engine.yaml"),
        help="Path to data_engine config yaml",
    )
    parser.add_argument("--cellpose-config", default=None, help="Cellpose-SAM model config yaml")
    parser.add_argument("--checkpoint-path", default=None, help="Optional Cellpose-SAM checkpoint path")
    parser.add_argument("--pipeline-type", default=None, help="Optional registered Cellpose pipeline type")
    parser.add_argument("--force", action="store_true", help="Recompute all steps")
    parser.add_argument(
        "--steps",
        nargs="+",
        default=None,
        help="Run only specific steps (metadata, inference, mask_features, image_quality, "
        "tta_inference, stability, scoring, eval_selection, bucketing, selection, visualization). "
        "The old splits step name is accepted as an alias for eval_selection.",
    )
    parser.add_argument("--skip-inference", action="store_true", help="Skip Cellpose inference")
    return parser.parse_args()


def main() -> None:
    setup_logging()
    args = parse_args()
    cfg = load_config(args.config)
    if args.cellpose_config:
        cfg.setdefault("inference", {})["cellpose_config"] = args.cellpose_config
    if args.checkpoint_path:
        cfg.setdefault("inference", {})["checkpoint_path"] = args.checkpoint_path
    if args.pipeline_type:
        cfg.setdefault("inference", {})["pipeline_type"] = args.pipeline_type
    paths = resolve_output_paths(args.output_root, cfg)

    for p in paths.values():
        ensure_dir(p)

    all_steps = [
        "metadata", "inference", "mask_features", "image_quality",
        "tta_inference", "stability", "scoring", "eval_selection",
        "bucketing", "selection", "visualization",
    ]
    steps = set(args.steps or all_steps)
    if "splits" in steps:
        steps.add("eval_selection")

    default_output_root = Path("/home/wsy_cellspace/data/results/test")
    use_legacy_test_paths = Path(args.output_root).resolve() == default_output_root
    test_out: Dict[str, str] = cfg.get("default_test_output", {}) if use_legacy_test_paths else {}
    metadata_parquet = Path(test_out.get("metadata_parquet", paths["metadata_dir"] / "images_metadata.parquet"))
    metadata_csv = Path(test_out.get("metadata_csv", metadata_parquet.with_suffix(".csv")))
    inference_parquet = Path(test_out.get("inference_parquet", paths["inference_dir"] / "inference_results.parquet"))
    mask_feat_parquet = Path(test_out.get("mask_features_parquet", paths["features_dir"] / "mask_features.parquet"))
    iq_parquet = Path(test_out.get("image_quality_parquet", paths["features_dir"] / "image_quality_features.parquet"))
    scores_parquet = Path(test_out.get("failure_scores_parquet", paths["scoring_dir"] / "failure_scores.parquet"))
    scores_csv = Path(test_out.get("failure_scores_csv", scores_parquet.with_suffix(".csv")))
    profiles_parquet = paths["features_dir"] / "sample_profiles.parquet"
    profiles_csv = paths["features_dir"] / "sample_profiles.csv"
    buckets_parquet = Path(test_out.get("failure_buckets_parquet", paths["buckets_dir"] / "failure_buckets.parquet"))
    buckets_csv = Path(test_out.get("failure_buckets_csv", buckets_parquet.with_suffix(".csv")))
    candidates_parquet = paths["selection_dir"] / "boundary_annotation_candidates.parquet"
    candidates_csv = paths["selection_dir"] / "boundary_annotation_candidates.csv"
    review_root = Path(test_out.get("review_root", paths["review_dir"]))
    splits_dir = paths["splits_dir"]
    masks_dir = paths["masks_dir"]

    metadata_df = None
    inference_df = None
    mask_features_df = None
    image_quality_df = None
    scores_df = None
    buckets_df = None
    candidates_df = None
    eval_df = None

    needs_inference = bool(steps & {"mask_features", "visualization"})
    needs_mask_features = bool(steps & {"scoring", "bucketing"})
    needs_image_quality = bool(steps & {"scoring", "bucketing"})
    needs_scores = bool(steps & {"eval_selection", "bucketing"})
    needs_candidates = bool(steps & {"visualization"})

    if "metadata" in steps:
        logger.info("Step 1: Parse metadata")
        metadata_df = run_metadata_parsing(
            image_root=args.image_root,
            output_parquet=metadata_parquet,
            output_csv=metadata_csv,
            cell_type_csv=args.cell_type_csv,
            input_csv=args.input_csv,
            pattern=cfg.get("metadata", {}).get("filename_pattern", ""),
            require_existing=cfg.get("metadata", {}).get("require_existing_files", True),
            force=args.force,
        )
    else:
        import pandas as pd
        metadata_df = pd.read_parquet(metadata_parquet)

    if "inference" in steps and not args.skip_inference:
        logger.info("Step 2: Run inference")
        inference_df = run_inference(
            metadata_df=metadata_df,
            masks_dir=masks_dir,
            output_parquet=inference_parquet,
            cfg=cfg,
            force=args.force,
        )
    elif needs_inference:
        import pandas as pd
        inference_df = pd.read_parquet(inference_parquet) if inference_parquet.exists() else None

    if inference_df is None and needs_inference:
        logger.error("Inference results required. Run inference step first.")
        sys.exit(1)

    if "mask_features" in steps:
        logger.info("Step 3: Compute mask features")
        mask_features_df = run_mask_features(
            inference_df, mask_feat_parquet, cfg, force=args.force,
        )
    elif needs_mask_features:
        import pandas as pd
        mask_features_df = pd.read_parquet(mask_feat_parquet)

    if "image_quality" in steps:
        logger.info("Step 4: Compute image quality features")
        image_quality_df = run_image_quality_features(
            metadata_df, iq_parquet, cfg, force=args.force,
        )
    elif needs_image_quality:
        import pandas as pd
        image_quality_df = pd.read_parquet(iq_parquet)

    stability_df = None
    if "tta_inference" in steps:
        logger.info("Step 5: Cache TTA masks (optional)")
        run_tta_inference(
            metadata_df,
            masks_dir,
            paths["inference_dir"] / "tta_inference_results.parquet",
            cfg,
            force=args.force,
        )

    if "stability" in steps:
        logger.info("Step 6: Stability scoring from cached masks (optional)")
        stability_df = run_stability_scoring(
            metadata_df, masks_dir, paths["features_dir"] / "stability_scores.parquet",
            cfg, force=args.force,
        )

    if "scoring" in steps:
        logger.info("Step 7: Compute failure scores")
        scores_df = run_failure_scoring(
            metadata_df, mask_features_df, image_quality_df,
            scores_parquet, scores_csv, cfg,
            stability_df=stability_df,
            profile_parquet=profiles_parquet,
            profile_csv=profiles_csv,
            force=args.force,
        )
    elif needs_scores:
        import pandas as pd
        scores_df = pd.read_parquet(scores_parquet)

    if "eval_selection" in steps:
        logger.info("Step 8: Select target eval set")
        eval_df = run_eval_selection(
            scores_parquet, splits_dir, cfg, force=args.force,
        )

    if "bucketing" in steps:
        logger.info("Step 9: Assign failure buckets")
        buckets_df = run_bucketing(
            scores_df, mask_features_df, image_quality_df,
            buckets_parquet, buckets_csv, cfg, force=args.force,
        )

    if "selection" in steps:
        logger.info("Step 10: Select boundary annotation candidates")
        exclude_ids = None
        if eval_df is not None and not eval_df.empty:
            exclude_ids = eval_df["image_id"].astype(str).tolist()
        else:
            eval_csv = splits_dir / "target_eval_set.csv"
            if eval_csv.exists():
                import pandas as pd

                exclude_ids = pd.read_csv(eval_csv)["image_id"].astype(str).tolist()
        candidates_df = run_selection(
            scores_parquet,
            buckets_parquet,
            candidates_parquet,
            cfg,
            output_csv=candidates_csv,
            exclude_image_ids=exclude_ids,
            force=args.force,
        )
    elif needs_candidates:
        import pandas as pd
        candidates_df = pd.read_parquet(candidates_parquet) if candidates_parquet.exists() else None

    if "visualization" in steps and candidates_df is not None and not candidates_df.empty:
        logger.info("Step 11: Generate review visualizations")
        run_visualization(candidates_df, inference_df, review_root, cfg, force=args.force)

    logger.info("Data engine workflow complete. Output root: %s", args.output_root)


if __name__ == "__main__":
    main()
    """
   nohup python scripts/run_data_engine.py \
  --input-csv /home/wsy_cellspace/data/all_phase_cell_type1.csv \
  --output-root /mnt/disk1/cell_space/data_sample_select/data_engine_v1 \
  --steps stability scoring eval_selection bucketing selection visualization \
  --force
    """
