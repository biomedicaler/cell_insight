"""Unit tests for data_engine_workflow."""

from __future__ import annotations

import numpy as np
import pandas as pd

from data_engine_workflow.metadata import parse_filename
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
