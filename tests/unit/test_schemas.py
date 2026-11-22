"""Unit tests for src/tyresim/data/schemas.py."""

from __future__ import annotations

import pandas as pd
import pandera.errors
import pytest

from tyresim.data.schemas import (
    validate_clean_laps,
    validate_raw_compounds,
    validate_raw_laps,
    validate_raw_pitstops,
)


def _make_raw_laps() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "season": [2024, 2024],
            "round": [1, 1],
            "race_name": ["Bahrain Grand Prix", "Bahrain Grand Prix"],
            "lap_number": [2, 3],
            "driver_id": ["1", "1"],
            "lap_time_s": [92.3, 91.8],
            "position": pd.array([1, 1], dtype=pd.Int64Dtype()),
        }
    )


def _make_raw_pitstops() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "season": [2024],
            "round": [1],
            "driver_id": ["1"],
            "stop": [1],
            "lap": [15],
            "duration_s": [25.3],
        }
    )


def _make_raw_compounds() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "season": [2024, 2024],
            "round": [1, 1],
            "driver_id": ["1", "1"],
            "stint": [1, 2],
            "compound": ["SOFT", "MEDIUM"],
        }
    )


def _make_clean_laps() -> pd.DataFrame:
    base = _make_raw_laps()
    for col in [
        "flag_inlap",
        "flag_outlap",
        "flag_lap1",
        "flag_sc_heuristic",
        "flag_deleted",
        "flag_traffic",
        "flag_non_dry",
        "flag_outlier",
        "is_clean",
    ]:
        base[col] = False
    return base


class TestRawLapsSchema:
    def test_valid_data_passes(self) -> None:
        validate_raw_laps(_make_raw_laps())

    def test_negative_lap_time_fails(self) -> None:
        df = _make_raw_laps()
        df.loc[0, "lap_time_s"] = -1.0
        with pytest.raises(pandera.errors.SchemaError):
            validate_raw_laps(df)

    def test_lap_number_zero_fails(self) -> None:
        df = _make_raw_laps()
        df.loc[0, "lap_number"] = 0
        with pytest.raises(pandera.errors.SchemaError):
            validate_raw_laps(df)


class TestRawPitStopsSchema:
    def test_valid_data_passes(self) -> None:
        validate_raw_pitstops(_make_raw_pitstops())

    def test_zero_duration_fails(self) -> None:
        df = _make_raw_pitstops()
        df.loc[0, "duration_s"] = 0.0
        with pytest.raises(pandera.errors.SchemaError):
            validate_raw_pitstops(df)


class TestRawCompoundsSchema:
    def test_valid_data_passes(self) -> None:
        validate_raw_compounds(_make_raw_compounds())

    def test_invalid_compound_fails(self) -> None:
        df = _make_raw_compounds()
        df.loc[0, "compound"] = "SUPERSOFT"  # not in VALID_COMPOUNDS
        with pytest.raises(pandera.errors.SchemaError):
            validate_raw_compounds(df)


class TestCleanLapsSchema:
    def test_valid_clean_laps_pass(self) -> None:
        validate_clean_laps(_make_clean_laps())

    def test_missing_flag_column_fails(self) -> None:
        df = _make_clean_laps().drop(columns=["is_clean"])
        with pytest.raises(pandera.errors.SchemaError):
            validate_clean_laps(df)
