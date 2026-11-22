"""Unit tests for src/tyresim/data/io.py."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from tyresim.data.io import (
    clean_laps_path,
    raw_compounds_path,
    raw_laps_path,
    raw_pitstops_path,
    read_parquet,
    write_parquet,
)


def test_path_helpers_produce_expected_patterns(tmp_path: Path) -> None:
    assert raw_laps_path(tmp_path, 2024, 1) == tmp_path / "raw" / "2024" / "r01" / "laps.parquet"
    assert raw_laps_path(tmp_path, 2024, 12) == tmp_path / "raw" / "2024" / "r12" / "laps.parquet"
    assert (
        raw_pitstops_path(tmp_path, 2024, 1)
        == tmp_path / "raw" / "2024" / "r01" / "pitstops.parquet"
    )
    assert raw_compounds_path(tmp_path, 2024) == tmp_path / "raw" / "2024" / "compounds.parquet"
    assert (
        clean_laps_path(tmp_path, 2024, 1) == tmp_path / "clean" / "2024" / "r01" / "laps.parquet"
    )


def test_write_creates_parent_dirs(tmp_path: Path) -> None:
    df = pd.DataFrame({"a": [1, 2], "b": [3.0, 4.0]})
    dest = tmp_path / "deep" / "nested" / "file.parquet"
    write_parquet(df, dest)
    assert dest.exists()


def test_round_trip_preserves_data(tmp_path: Path) -> None:
    df = pd.DataFrame(
        {
            "season": [2024, 2024],
            "round": [1, 1],
            "driver_id": ["ver", "ham"],
            "lap_time_s": [90.1, 91.2],
        }
    )
    path = tmp_path / "test.parquet"
    write_parquet(df, path)
    result = read_parquet(path)
    pd.testing.assert_frame_equal(df, result)
