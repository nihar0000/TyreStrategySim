"""Unit tests for path conventions and atomic writes (src/tyresim/data/io.py)."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest
from pandas.testing import assert_frame_equal

from tyresim.data.io import (
    clean_laps_path,
    cleaning_report_path,
    manifest_path,
    raw_table_path,
    read_parquet,
    write_parquet,
    write_text,
)


class TestPaths:
    def test_raw_table_path_is_per_round(self, tmp_path: Path) -> None:
        assert raw_table_path(tmp_path, 2024, 3, "stints") == (
            tmp_path / "raw" / "2024" / "r03" / "stints.parquet"
        )

    def test_manifest_path(self, tmp_path: Path) -> None:
        assert manifest_path(tmp_path, 2024) == tmp_path / "raw" / "2024" / "manifest.json"

    def test_clean_paths(self, tmp_path: Path) -> None:
        assert clean_laps_path(tmp_path, 2025, 12) == (
            tmp_path / "clean" / "2025" / "r12" / "laps.parquet"
        )
        assert cleaning_report_path(tmp_path, 2025) == (
            tmp_path / "clean" / "2025" / "cleaning_report.json"
        )


class TestWrites:
    def test_parquet_round_trip(self, tmp_path: Path) -> None:
        df = pd.DataFrame({"a": [1, 2], "b": [0.5, 1.5]})
        path = tmp_path / "x" / "t.parquet"
        write_parquet(df, path)
        assert_frame_equal(read_parquet(path), df)

    def test_no_temp_file_left_behind(self, tmp_path: Path) -> None:
        write_parquet(pd.DataFrame({"a": [1]}), tmp_path / "t.parquet")
        write_text("hello", tmp_path / "t.json")
        assert sorted(p.name for p in tmp_path.iterdir()) == ["t.json", "t.parquet"]

    def test_failed_write_keeps_previous_file(self, tmp_path: Path) -> None:
        path = tmp_path / "t.parquet"
        write_parquet(pd.DataFrame({"a": [1]}), path)
        bad = pd.DataFrame({"a": [object()]})  # pyarrow cannot serialise this
        with pytest.raises(Exception):  # noqa: B017 - any pyarrow error
            write_parquet(bad, path)
        assert read_parquet(path)["a"].tolist() == [1]
        assert not (tmp_path / "t.parquet.tmp").exists()

    def test_write_text_is_utf8(self, tmp_path: Path) -> None:
        write_text("São Paulo", tmp_path / "r.json")
        assert (tmp_path / "r.json").read_text(encoding="utf-8") == "São Paulo"
