"""Unit tests for src/tyresim/data/clean.py."""

from __future__ import annotations

import pandas as pd

from tyresim.config import Settings
from tyresim.data.clean import (
    CleaningReport,
    _add_stint_column,
    _flag_in_out_laps,
    _flag_lap1,
    _flag_non_dry,
    _flag_outliers,
    _flag_sc_heuristic,
    apply_cleaning_rules,
)


def _base_laps() -> pd.DataFrame:
    """20 clean laps for a single driver (driver_number=1, season=2024, round=1).

    Lap times have small natural variation (+/- 0.3s) so MAD > 0 and
    outlier detection works as expected.
    """
    base_times = [
        92.0,
        92.1,
        91.9,
        92.2,
        91.8,
        92.1,
        92.0,
        91.9,
        92.2,
        92.0,
        92.1,
        91.9,
        92.0,
        92.2,
        91.8,
        92.1,
        92.0,
        91.9,
        92.2,
        92.0,
    ]
    return pd.DataFrame(
        {
            "season": 2024,
            "round": 1,
            "race_name": "Test GP",
            "driver_number": 1,
            "driver_id": "1",
            "lap_number": list(range(1, 21)),
            "lap_time_s": base_times,
            "is_pit_out_lap": [False] * 20,
            "position": list(range(1, 21)),
        }
    )


def _base_pitstops(pit_lap: int = 10) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "season": [2024],
            "round": [1],
            "driver_id": ["1"],
            "driver_number": [1],
            "stop": [1],
            "lap": [pit_lap],
            "duration_s": [25.0],
        }
    )


def _base_compounds() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "season": [2024, 2024],
            "round": [1, 1],
            "driver_number": [1, 1],
            "driver_id": ["1", "1"],
            "stint": [1, 2],
            "compound": ["SOFT", "MEDIUM"],
            "lap_start": [1, 11],
            "lap_end": [10, 20],
            "tyre_age_at_start": [0, 0],
        }
    )


class TestFlagInOutLaps:
    def test_in_lap_flagged(self) -> None:
        laps = _base_laps()
        pits = _base_pitstops(pit_lap=10)
        result = _flag_in_out_laps(laps, pits)
        assert result.loc[result["lap_number"] == 10, "flag_inlap"].all()
        assert not result.loc[result["lap_number"] != 10, "flag_inlap"].any()

    def test_out_lap_flagged(self) -> None:
        laps = _base_laps()
        pits = _base_pitstops(pit_lap=10)
        result = _flag_in_out_laps(laps, pits)
        assert result.loc[result["lap_number"] == 11, "flag_outlap"].all()
        assert not result.loc[result["lap_number"] != 11, "flag_outlap"].any()

    def test_empty_pitstops_no_flags(self) -> None:
        laps = _base_laps()
        result = _flag_in_out_laps(laps, pd.DataFrame())
        assert not result["flag_inlap"].any()
        assert not result["flag_outlap"].any()


class TestFlagLap1:
    def test_only_lap1_flagged(self) -> None:
        laps = _base_laps()
        result = _flag_lap1(laps)
        assert result.loc[result["lap_number"] == 1, "flag_lap1"].all()
        assert not result.loc[result["lap_number"] != 1, "flag_lap1"].any()


class TestFlagScHeuristic:
    def test_sc_lap_flagged(self) -> None:
        laps = _base_laps()
        # Make lap 8 much slower for all drivers (simulate SC)
        laps.loc[laps["lap_number"] == 8, "lap_time_s"] = 120.0
        result = _flag_sc_heuristic(laps, threshold=0.20)
        assert result.loc[result["lap_number"] == 8, "flag_sc_heuristic"].all()

    def test_normal_variation_not_flagged(self) -> None:
        laps = _base_laps()
        # Small variation (5%) should NOT trigger the heuristic
        laps.loc[laps["lap_number"] == 8, "lap_time_s"] = 96.0
        result = _flag_sc_heuristic(laps, threshold=0.20)
        assert not result.loc[result["lap_number"] == 8, "flag_sc_heuristic"].any()


class TestFlagNonDry:
    def test_wet_compound_flagged(self) -> None:
        laps = _base_laps()
        compounds = _base_compounds()
        compounds.loc[0, "compound"] = "WET"
        result = _flag_non_dry(laps, compounds, round_num=1)
        wet_laps = laps[laps["lap_number"] <= 10]
        assert result.loc[wet_laps.index, "flag_non_dry"].all()

    def test_dry_compound_not_flagged(self) -> None:
        laps = _base_laps()
        result = _flag_non_dry(laps, _base_compounds(), round_num=1)
        assert not result["flag_non_dry"].any()

    def test_empty_compounds_no_flags(self) -> None:
        laps = _base_laps()
        result = _flag_non_dry(laps, pd.DataFrame(), round_num=1)
        assert not result["flag_non_dry"].any()


class TestFlagOutliers:
    def test_outlier_lap_flagged(self) -> None:
        laps = _base_laps()
        laps = _add_stint_column(laps)
        # Inject one extreme outlier lap
        laps.loc[laps["lap_number"] == 15, "lap_time_s"] = 200.0
        result = _flag_outliers(laps, k=3.5)
        assert result.loc[result["lap_number"] == 15, "flag_outlier"].all()

    def test_normal_laps_not_outliers(self) -> None:
        laps = _base_laps()
        laps = _add_stint_column(laps)
        result = _flag_outliers(laps, k=3.5)
        assert not result["flag_outlier"].any()


class TestApplyCleaningRules:
    def test_is_clean_column_exists(self) -> None:
        cfg = Settings(data_dir=".", artifacts_dir=".", reports_dir=".")
        import structlog

        log = structlog.get_logger("test")
        laps = _base_laps()
        result, report = apply_cleaning_rules(laps, _base_pitstops(), _base_compounds(), cfg, log)
        assert "is_clean" in result.columns

    def test_lap1_removed_from_clean(self) -> None:
        cfg = Settings(data_dir=".", artifacts_dir=".", reports_dir=".")
        import structlog

        log = structlog.get_logger("test")
        laps = _base_laps()
        result, _report = apply_cleaning_rules(laps, _base_pitstops(), _base_compounds(), cfg, log)
        assert not result.loc[result["lap_number"] == 1, "is_clean"].any()

    def test_cleaning_report_counts(self) -> None:
        cfg = Settings(data_dir=".", artifacts_dir=".", reports_dir=".")
        import structlog

        log = structlog.get_logger("test")
        laps = _base_laps()
        _result, report = apply_cleaning_rules(laps, _base_pitstops(), _base_compounds(), cfg, log)
        assert isinstance(report, CleaningReport)
        assert report.total_laps == 20
        # lap1 + in_lap(10) + out_lap(11) = 3 removed at minimum
        assert report.removed_counts["flag_lap1"] == 1
        assert report.removed_counts["flag_inlap"] == 1
        assert report.removed_counts["flag_outlap"] == 1

    def test_total_removed_pct_computed_correctly(self) -> None:
        cfg = Settings(data_dir=".", artifacts_dir=".", reports_dir=".")
        import structlog

        log = structlog.get_logger("test")
        laps = _base_laps()
        result, report = apply_cleaning_rules(laps, _base_pitstops(), _base_compounds(), cfg, log)
        expected_removed = int((~result["is_clean"]).sum())
        assert abs(report.total_removed_pct - expected_removed / 20.0) < 1e-9
