"""Unit tests for data_engine_workflow."""

from __future__ import annotations

import numpy as np
import pandas as pd
import tifffile
import cv2

from data_engine_workflow.bucketing import run_bucketing
from data_engine_workflow.mask_cache import (
    base_mask_path,
    resolve_base_mask_path,
    tta_mask_path,
)
from data_engine_workflow.mask_features import compute_mask_stats_single
from data_engine_workflow.metadata import parse_filename, parse_metadata_from_csv
from data_engine_workflow.selection import select_candidates_from_bucket
from data_engine_workflow.scoring import run_failure_scoring
from data_engine_workflow.splits import make_eval_set, make_splits
from data_engine_workflow.stability import (
    aggregate_stability_details,
    compute_mask_pair_stability,
    run_stability_scoring,
    stability_details_path,
)
from data_engine_workflow.temporal_features import compute_temporal_failure_score
from data_engine_workflow.tta_inference import run_tta_inference
from data_engine_workflow.visualization import create_montage
from data_engine_workflow.utils import (
    filter_temporal_neighbors,
    is_edge_well,
    weighted_score_with_nan,
)


class TestMetadataParser:
    def test_parse_chinese_modality(self):
        parsed, err = parse_filename("G1_5_相差_T036.tif")
        assert err is None
        assert parsed["well_id"] == "G1"
        assert parsed["well_row"] == "G"
        assert parsed["well_col"] == 1
        assert parsed["fov_id"] == 5
        assert parsed["modality"] == "相差"
        assert parsed["time_index"] == 36

    def test_parse_phase_modality(self):
        parsed, err = parse_filename("A12_3_Ph_T001.tif")
        assert err is None
        assert parsed["well_id"] == "A12"
        assert parsed["well_row"] == "A"
        assert parsed["well_col"] == 12
        assert parsed["time_index"] == 1

    def test_parse_dash_phase_modality(self):
        parsed, err = parse_filename("F7-5-Ph_T018.tif")
        assert err is None
        assert parsed["well_id"] == "F7"
        assert parsed["position_id"] == "F7-5"
        assert parsed["fov_id"] == 5
        assert parsed["modality"] == "Ph"
        assert parsed["time_index"] == 18

    def test_ignores_livecell_style_name(self):
        parsed, err = parse_filename("A172_Phase_C7_1_00d00h00m_1.tif")
        assert parsed is None
        assert err is not None

    def test_invalid_filename(self):
        parsed, err = parse_filename("bad_name.tif")
        assert parsed is None
        assert err is not None


class TestEdgeWell:
    def test_corner_well(self):
        assert is_edge_well("A", 1) is True
        assert is_edge_well("H", 12) is True

    def test_center_well(self):
        assert is_edge_well("D", 6) is False
        assert is_edge_well("C", 5) is False

    def test_edge_row_only(self):
        assert is_edge_well("A", 6) is True
        assert is_edge_well("H", 6) is True

    def test_edge_col_only(self):
        assert is_edge_well("D", 1) is True
        assert is_edge_well("D", 12) is True


class TestWeightedScoreWithNan:
    def test_renormalize_when_nan(self):
        scores = {
            "a": np.array([1.0, 0.5, np.nan]),
            "b": np.array([0.0, 0.5, 0.8]),
        }
        weights = {"a": 0.6, "b": 0.4}
        result = weighted_score_with_nan(scores, weights)
        assert np.isclose(result[0], 0.6)
        assert np.isclose(result[1], 0.5)
        assert np.isclose(result[2], 0.8)

    def test_all_nan_returns_nan(self):
        scores = {"a": np.array([np.nan, np.nan])}
        weights = {"a": 1.0}
        result = weighted_score_with_nan(scores, weights)
        assert np.all(np.isnan(result))


class TestTemporalRedundancy:
    def _make_df(self) -> pd.DataFrame:
        return pd.DataFrame({
            "cell_type": ["A549"] * 4,
            "well_id": ["G1"] * 4,
            "fov_id": [5] * 4,
            "modality": ["相差"] * 4,
            "time_index": [34, 35, 36, 37],
        })

    def test_blocks_adjacent_time(self):
        df = self._make_df()
        selected = [2]  # T036
        assert filter_temporal_neighbors(selected, df, 1, temporal_gap=3) is False  # T035
        assert filter_temporal_neighbors(selected, df, 3, temporal_gap=3) is False  # T037
        assert filter_temporal_neighbors(selected, df, 0, temporal_gap=2) is True   # T034 (gap=2, threshold=2)
        assert filter_temporal_neighbors(selected, df, 0, temporal_gap=3) is False  # T034 (gap=2 < 3)

    def test_different_series_allowed(self):
        df = self._make_df()
        df.loc[3, "well_id"] = "G2"
        selected = [2]
        assert filter_temporal_neighbors(selected, df, 3, temporal_gap=3) is True


class TestTimeIndexParsing:
    def test_time_index_values(self):
        for fname, expected in [
            ("B3_1_相差_T036.tif", 36),
            ("C4_2_Ph_T001.tif", 1),
            ("H12_9_荧光_T999.tif", 999),
        ]:
            parsed, err = parse_filename(fname)
            assert err is None
            assert parsed["time_index"] == expected


class TestCsvMetadata:
    def test_csv_import_uses_only_path_and_cell_type(self, tmp_path):
        img = tmp_path / "F7-5-Ph_T018.tif"
        img.write_bytes(b"fake")
        csv_path = tmp_path / "input.csv"
        pd.DataFrame({
            "image_path": [str(img)],
            "cell_type": ["JIMT-1"],
            "split": ["train"],
            "mask_path": ["/ignored/mask.png"],
        }).to_csv(csv_path, index=False)

        df = parse_metadata_from_csv(csv_path, require_existing=True)

        assert len(df) == 1
        assert df.loc[0, "cell_type"] == "JIMT-1"
        assert df.loc[0, "well_id"] == "F7"
        assert "split" not in df.columns


class TestMaskCache:
    def _row(self):
        return {
            "image_id": "A1-1-Ph_T001_4b853a2f98",
            "file_path": "/tmp/A1-1-Ph_T001.tif",
            "file_stem": "A1-1-Ph_T001",
            "cell_type": "JIMT-1",
        }

    def test_readable_cache_name(self, tmp_path):
        assert base_mask_path(tmp_path, self._row()).name == "JIMT-1_A1-1-Ph_T001.tif"
        assert (
            tta_mask_path(tmp_path, "light_blur", self._row()).as_posix()
            .endswith("tta/light_blur/JIMT-1_A1-1-Ph_T001.tif")
        )

    def test_legacy_hash_mask_is_hard_linked(self, tmp_path):
        row = self._row()
        legacy = tmp_path / f"{row['image_id']}.tif"
        tifffile.imwrite(legacy, np.ones((4, 4), dtype=np.int32))

        resolved = resolve_base_mask_path(tmp_path, row, materialize_legacy=True)

        assert resolved == tmp_path / "base" / "JIMT-1_A1-1-Ph_T001.tif"
        assert resolved.exists()
        assert legacy.stat().st_ino == resolved.stat().st_ino


class TestCachedStability:
    def test_stability_reads_cached_masks_only(self, tmp_path):
        row = {
            "image_id": "a",
            "file_path": "/tmp/A1-1-Ph_T001.tif",
            "file_stem": "A1-1-Ph_T001",
            "cell_type": "JIMT-1",
        }
        base = np.zeros((8, 8), dtype=np.int32)
        base[2:6, 2:6] = 1
        variant = base.copy()
        variant[2:6, 5:7] = 0
        base_path = base_mask_path(tmp_path / "masks", row)
        variant_path = tta_mask_path(tmp_path / "masks", "light_blur", row)
        base_path.parent.mkdir(parents=True)
        variant_path.parent.mkdir(parents=True)
        tifffile.imwrite(base_path, base)
        tifffile.imwrite(variant_path, variant)

        result = run_stability_scoring(
            pd.DataFrame([row]),
            tmp_path / "masks",
            tmp_path / "stability.parquet",
            {"stability": {"enabled": True, "tta_transforms": ["light_blur"], "compute_workers": 0}},
            force=True,
        )

        assert result.loc[0, "tta_mask_count"] == 1
        assert result.loc[0, "stability_failure_score"] > 0
        assert result.loc[0, "model_instability_score"] == result.loc[0, "stability_failure_score"]
        details = pd.read_parquet(stability_details_path(tmp_path / "stability.parquet"))
        assert details["transform_name"].tolist() == ["light_blur"]


class TestStabilityMetrics:
    @staticmethod
    def _stats(mask):
        return compute_mask_stats_single(mask, small_threshold=1, large_threshold=1000)

    def test_identical_masks_are_stable(self):
        mask = np.zeros((12, 12), dtype=np.int32)
        mask[2:6, 2:6] = 1
        mask[7:10, 7:10] = 2

        detail = compute_mask_pair_stability(mask, mask.copy(), self._stats(mask), self._stats(mask))

        assert detail["foreground_instability"] == 0
        assert detail["boundary_instability"] == 0
        assert detail["instance_instability"] == 0
        assert detail["tta_instability_score"] == 0

    def test_split_is_visible_when_foreground_is_unchanged(self):
        base = np.zeros((12, 12), dtype=np.int32)
        base[2:10, 2:10] = 1
        variant = base.copy()
        variant[2:10, 6:10] = 2
        cfg = {"stability": {"boundary_tolerance_px": 0}}

        detail = compute_mask_pair_stability(
            base, variant, self._stats(base), self._stats(variant), cfg
        )

        assert detail["foreground_instability"] == 0
        assert detail["split_risk"] == 1
        assert detail["instance_instability"] > 0
        assert detail["boundary_instability"] > 0

    def test_nonempty_to_empty_is_high_instability(self):
        base = np.zeros((12, 12), dtype=np.int32)
        base[2:10, 2:10] = 1
        variant = np.zeros_like(base)

        detail = compute_mask_pair_stability(
            base, variant, self._stats(base), self._stats(variant)
        )

        assert detail["miss_risk"] == 1
        assert detail["instance_instability"] == 1
        assert detail["tta_instability_score"] > 0.8

    def test_aggregation_uses_p90_and_mean_and_records_worst_transform(self):
        details = [
            {
                "transform_name": "stable",
                "tta_instability_score": 0.0,
                "foreground_instability": 0.0,
                "boundary_instability": 0.0,
                "instance_instability": 0.0,
                "statistics_instability": 0.0,
                "split_risk": 0.0,
                "merge_risk": 0.0,
                "miss_risk": 0.0,
                "new_instance_risk": 0.0,
                "foreground_iou": 1.0,
                "foreground_dice": 1.0,
                "variant_empty_mask": False,
                "variant_full_mask": False,
                "base_empty_mask": False,
                "base_full_mask": False,
            },
            {
                "transform_name": "collapse",
                "tta_instability_score": 1.0,
                "foreground_instability": 1.0,
                "boundary_instability": 1.0,
                "instance_instability": 1.0,
                "statistics_instability": 1.0,
                "split_risk": 0.0,
                "merge_risk": 0.0,
                "miss_risk": 1.0,
                "new_instance_risk": 0.0,
                "foreground_iou": 0.0,
                "foreground_dice": 0.0,
                "variant_empty_mask": True,
                "variant_full_mask": False,
                "base_empty_mask": False,
                "base_full_mask": False,
            },
        ]

        summary = aggregate_stability_details(details)

        assert np.isclose(summary["model_instability_score"], 0.74)
        assert summary["worst_transform"] == "collapse"
        assert summary["tta_empty_mask_count"] == 1


class TestTtaInference:
    class _FakeEngine:
        def __init__(self):
            self.max_values = []

        def preprocess_array(self, image):
            image = image.astype(np.float32)
            return image / max(float(image.max()), 1.0)

        def predict_preprocessed_arrays(self, images):
            self.max_values.extend(float(image.max()) for image in images)
            return [np.zeros(image.shape, dtype=np.int32) for image in images]

        def predict_preprocessed_array(self, image):
            self.max_values.append(float(image.max()))
            return np.zeros(image.shape, dtype=np.int32)

        @staticmethod
        def save_mask(mask, mask_path):
            mask_path.parent.mkdir(parents=True, exist_ok=True)
            tifffile.imwrite(mask_path, mask)

    def test_photometric_tta_is_applied_after_base_normalization(self, tmp_path):
        image_path = tmp_path / "A1-1-Ph_T001.tif"
        tifffile.imwrite(image_path, np.array([[0, 100], [200, 255]], dtype=np.uint8))
        metadata = pd.DataFrame([{
            "image_id": "a",
            "file_path": str(image_path),
            "file_stem": image_path.stem,
            "cell_type": "JIMT-1",
        }])
        engine = self._FakeEngine()

        run_tta_inference(
            metadata,
            tmp_path / "masks",
            tmp_path / "tta.parquet",
            {
                "stability": {"enabled": True, "tta_transforms": ["brightness_down"]},
                "inference": {"read_workers": 0, "save_workers": 1, "image_batch_size": 1},
            },
            engine=engine,
        )

        assert np.isclose(engine.max_values[0], 0.9)


class TestStabilityLedScoring:
    def test_model_instability_drives_failure_risk_when_available(self, tmp_path):
        image_path = tmp_path / "A1-1-Ph_T001.tif"
        mask_path = tmp_path / "mask.tif"
        tifffile.imwrite(image_path, np.array([[0, 1], [1, 0]], dtype=np.uint8))
        tifffile.imwrite(mask_path, np.array([[0, 1], [1, 0]], dtype=np.int32))
        metadata = pd.DataFrame([{
            "image_id": "a",
            "file_path": str(image_path),
            "cell_type": "A549",
            "well_id": "A1",
            "fov_id": 1,
            "modality": "Ph",
            "position_id": "A1-1",
            "time_index": 1,
            "time_stage": "early",
            "is_edge_well": True,
        }])
        mask_features = pd.DataFrame([{
            "image_id": "a",
            "file_path": str(image_path),
            "mask_path": str(mask_path),
            "instance_count": 1,
            "foreground_ratio": 0.5,
            "mean_instance_area": 2.0,
            "small_instance_ratio": 0.0,
            "large_instance_ratio": 0.0,
            "area_cv": 0.0,
        }])
        image_quality = pd.DataFrame([{
            "image_id": "a",
            "file_path": str(image_path),
            "contrast_score": 1.0,
            "blur_score": 1.0,
            "saturation_ratio": 0.0,
            "low_intensity_ratio": 0.0,
            "high_intensity_ratio": 0.0,
            "noise_proxy": 0.0,
        }])
        stability = pd.DataFrame([{
            "image_id": "a",
            "stability_failure_score": 0.8,
            "model_instability_score": 0.8,
        }])

        result = run_failure_scoring(
            metadata,
            mask_features,
            image_quality,
            tmp_path / "scores.parquet",
            tmp_path / "scores.csv",
            {},
            stability_df=stability,
            force=True,
        )

        assert result.loc[0, "failure_risk_score"] == 0.8
        assert result.loc[0, "failure_risk_source"] == "model_instability"
        assert result.loc[0, "annotation_priority_score"] <= 0.8

    def test_bucketing_exposes_model_instability_and_split_sensitivity(self, tmp_path):
        scores = pd.DataFrame({
            "image_id": ["a", "b", "c", "d"],
            "modality": ["Ph"] * 4,
            "is_edge_well": [False] * 4,
            "time_stage": ["early"] * 4,
            "failure_risk_score": [0.9, 0.4, 0.2, 0.0],
            "model_instability_score": [0.9, 0.4, 0.2, 0.0],
            "split_risk_score": [0.8, 0.0, 0.0, 0.0],
            "merge_risk_score": [0.0] * 4,
            "unlabelable_risk_score": [0.0, 0.1, 0.2, 0.9],
            "representativeness_score": [0.8] * 4,
            "sample_value_score": [0.9, 0.4, 0.2, 0.0],
            "temporal_failure_score": [0.0] * 4,
            "image_quality_failure_score": [0.0] * 4,
            "morphology_failure_score": [0.0] * 4,
            "image_mask_inconsistency_score": [0.0] * 4,
            "tta_empty_mask_count": [0] * 4,
            "tta_full_mask_count": [0] * 4,
            "stable_empty_mask": [False] * 4,
            "stable_full_mask": [False] * 4,
        })
        mask_features = pd.DataFrame({
            "image_id": ["a", "b", "c", "d"],
            "instance_count": [1] * 4,
            "foreground_ratio": [0.1] * 4,
            "small_instance_ratio": [0.0] * 4,
            "large_instance_ratio": [0.0] * 4,
            "mean_instance_area": [10.0] * 4,
            "max_instance_area": [10.0] * 4,
        })
        image_quality = pd.DataFrame({
            "image_id": ["a", "b", "c", "d"],
            "contrast_score": [1.0] * 4,
            "saturation_ratio": [0.0] * 4,
            "noise_proxy": [0.0] * 4,
        })

        result = run_bucketing(
            scores,
            mask_features,
            image_quality,
            tmp_path / "buckets.parquet",
            tmp_path / "buckets.csv",
            {},
            force=True,
        )

        image_a_buckets = set(result.loc[result["image_id"] == "a", "bucket_name"])
        assert "model_instability" in image_a_buckets
        assert "tta_split_sensitive" in image_a_buckets


class TestVisualization:
    def test_montage_accepts_different_overlay_sizes(self, tmp_path):
        first = np.full((10, 12, 3), 100, dtype=np.uint8)
        second = np.full((14, 8, 3), 200, dtype=np.uint8)
        first_path = tmp_path / "first.png"
        second_path = tmp_path / "second.png"
        output_path = tmp_path / "montage.png"
        cv2.imwrite(str(first_path), first)
        cv2.imwrite(str(second_path), second)

        create_montage([first_path, second_path], output_path, cols=2)

        montage = cv2.imread(str(output_path))
        assert montage.shape == (14, 24, 3)


class TestTemporalFailureScore:
    def test_spike_has_highest_temporal_score(self):
        df = pd.DataFrame({
            "cell_type": ["A549"] * 5,
            "well_id": ["G1"] * 5,
            "fov_id": [5] * 5,
            "modality": ["相差"] * 5,
            "time_index": [34, 35, 36, 37, 38],
            "instance_count": [116, 119, 43, 121, 118],
            "foreground_ratio": [0.30, 0.31, 0.10, 0.32, 0.31],
            "mean_instance_area": [100, 102, 50, 101, 99],
        })
        cfg = {
            "temporal": {
                "window": 1,
                "metrics": ["instance_count", "foreground_ratio", "mean_instance_area"],
                "metric_weights": {
                    "instance_count": 0.4,
                    "foreground_ratio": 0.3,
                    "mean_instance_area": 0.3,
                },
            }
        }

        result = compute_temporal_failure_score(df, cfg)
        spike_idx = result.index[result["time_index"] == 36][0]

        assert result.loc[spike_idx, "temporal_failure_score"] == result["temporal_failure_score"].max()
        assert result.loc[spike_idx, "temporal_failure_score"] > 0.5


class TestSelectionDiversity:
    def test_prefers_new_diversity_before_filling_bucket(self):
        buckets = pd.DataFrame({
            "image_id": ["a", "b", "c"],
            "bucket_name": ["temporal_instability"] * 3,
            "bucket_reason": ["reason"] * 3,
            "bucket_score": [0.9, 0.8, 0.7],
        })
        scores = pd.DataFrame({
            "image_id": ["a", "b", "c"],
            "file_path": ["/tmp/a.tif", "/tmp/b.tif", "/tmp/c.tif"],
            "cell_type": ["A549", "A549", "MCF7"],
            "well_id": ["G1", "G1", "G1"],
            "fov_id": [5, 5, 5],
            "modality": ["相差", "相差", "相差"],
            "time_index": [10, 20, 30],
            "time_stage": ["middle", "middle", "middle"],
            "is_edge_well": [True, True, True],
            "failure_risk_score": [0.9, 0.8, 0.7],
        })

        selected = select_candidates_from_bucket(
            buckets,
            scores,
            "temporal_instability",
            num_per_bucket=2,
            temporal_gap=3,
            diversity_keys=["cell_type", "modality", "time_stage", "well_id"],
        )

        assert selected["image_id"].tolist() == ["a", "c"]


class TestSplitFill:
    def test_eval_split_fills_after_diversity_pass(self):
        candidates = pd.DataFrame({
            "image_id": ["a", "b", "c", "d"],
            "file_path": ["/tmp/a.tif", "/tmp/b.tif", "/tmp/c.tif", "/tmp/d.tif"],
            "cell_type": ["A549"] * 4,
            "well_id": ["G1"] * 4,
            "fov_id": [1, 2, 3, 4],
            "modality": ["相差"] * 4,
            "time_index": [10, 10, 10, 10],
            "time_stage": ["middle"] * 4,
            "failure_risk_score": [0.9, 0.8, 0.7, 0.6],
        })

        eval_df, train_df = make_splits(
            candidates,
            eval_size=3,
            train_size=1,
            temporal_gap=3,
            diversity_keys=["cell_type", "modality", "time_stage", "well_id"],
        )

        assert len(eval_df) == 3
        assert set(eval_df["image_id"]).isdisjoint(set(train_df["image_id"]))


class TestEvalSelection:
    def test_eval_selection_prioritizes_main_then_boundary(self):
        scores = pd.DataFrame({
            "image_id": ["a", "b", "c", "d"],
            "file_path": ["/tmp/a.tif", "/tmp/b.tif", "/tmp/c.tif", "/tmp/d.tif"],
            "cell_type": ["A", "A", "B", "B"],
            "well_id": ["A1", "A2", "B1", "B2"],
            "fov_id": [1, 1, 1, 1],
            "modality": ["Ph"] * 4,
            "time_index": [1, 1, 1, 1],
            "time_stage": ["early"] * 4,
            "representativeness_score": [0.95, 0.90, 0.20, 0.20],
            "failure_risk_score": [0.10, 0.20, 0.95, 0.90],
            "instability_score": [0.10, 0.20, 0.80, 0.75],
            "unlabelable_risk_score": [0.05, 0.05, 0.05, 0.05],
        })

        eval_df = make_eval_set(
            scores,
            eval_size=4,
            representative_fraction=0.5,
            temporal_gap=1,
            diversity_keys=["cell_type", "well_id"],
        )

        assert eval_df["eval_role"].tolist().count("main_distribution") == 2
        assert eval_df["eval_role"].tolist().count("boundary_slice") == 2
