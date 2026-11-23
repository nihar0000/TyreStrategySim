"""
Ingest builders run on REAL OpenF1 responses (2024 São Paulo, session 9636).

Why this file exists: the committed parquet fixtures are ingest's *output*, so
a bug in a builder (e.g. rainfall always True, pit lap off by one) would never
reach the clean or integration tests. Here the builders consume the raw JSON
OpenF1 actually returned (tests/fixtures/openf1_json/2024_r21, trimmed) and
must reproduce the committed parquet exactly, plus targeted value checks on
the quirks seen in real data (leader interval 0.0, "+1 LAP", mixed ISO
timestamp precision, null lap times, INTERMEDIATE compounds).
"""

from __future__ import annotations

import json
from typing import Any

import pandas as pd
import pytest
import structlog
from pandas.testing import assert_frame_equal

from tests.conftest import FIXTURE_DIR
from tyresim.config import Settings
from tyresim.data.clean import RoundData, apply_cleaning_rules
from tyresim.data.ingest import OPENF1_ENDPOINTS, RoundMeta, build_round_tables
from tyresim.data.io import raw_table_path, read_parquet
from tyresim.data.schemas import validate_raw

JSON_DIR = FIXTURE_DIR / "openf1_json" / "2024_r21"
RACE_NAME = str(read_parquet(raw_table_path(FIXTURE_DIR, 2024, 21, "laps"))["race_name"].iloc[0])
META = RoundMeta(season=2024, round=21, race_name=RACE_NAME, session_key=9636)


def _json(endpoint: str) -> list[dict[str, Any]]:
    return json.loads((JSON_DIR / f"{endpoint}.json").read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def records() -> dict[str, list[dict[str, Any]]]:
    return {table: _json(endpoint) for table, endpoint in OPENF1_ENDPOINTS.items()}


@pytest.fixture(scope="module")
def built(records: dict[str, list[dict[str, Any]]]) -> dict[str, pd.DataFrame]:
    return build_round_tables(records, META)


def _committed(table: str) -> pd.DataFrame:
    return read_parquet(raw_table_path(FIXTURE_DIR, 2024, 21, table))


def _same_rows(built: pd.DataFrame, committed: pd.DataFrame, keys: list[str]) -> None:
    """Built rows must equal the committed rows with the same keys, column for column."""
    subset = committed.merge(built[keys], on=keys, how="inner")
    assert len(subset) == len(built), "built rows missing from the committed parquet"
    left = built.sort_values(keys, ignore_index=True)
    right = subset[built.columns].sort_values(keys, ignore_index=True)
    assert_frame_equal(left, right, check_dtype=True)


# ---------------------------------------------------------------------------
# Golden: builders reproduce the committed raw parquet
# ---------------------------------------------------------------------------


class TestGoldenAgainstCommittedParquet:
    def test_every_table_is_schema_valid(self, built: dict[str, pd.DataFrame]) -> None:
        for table, df in built.items():
            validate_raw(table, df)

    def test_laps(self, built: dict[str, pd.DataFrame]) -> None:
        _same_rows(built["laps"], _committed("laps"), ["driver_number", "lap_number"])

    def test_stints(self, built: dict[str, pd.DataFrame]) -> None:
        _same_rows(built["stints"], _committed("stints"), ["driver_number", "stint"])

    def test_pits(self, built: dict[str, pd.DataFrame]) -> None:
        _same_rows(built["pits"], _committed("pits"), ["driver_number", "date"])

    def test_intervals(self, built: dict[str, pd.DataFrame]) -> None:
        committed = _committed("intervals")
        keys = ["driver_number", "date", "interval"]
        # Same driver can have two samples at one timestamp; match on value too.
        _same_rows(built["intervals"], committed, keys)

    def test_race_control_complete_and_equal(self, built: dict[str, pd.DataFrame]) -> None:
        assert_frame_equal(built["race_control"], _committed("race_control"), check_dtype=True)

    def test_weather_complete_and_equal(self, built: dict[str, pd.DataFrame]) -> None:
        assert_frame_equal(built["weather"], _committed("weather"), check_dtype=True)


# ---------------------------------------------------------------------------
# Targeted value checks (each would catch a specific builder bug)
# ---------------------------------------------------------------------------


class TestValueMapping:
    def test_rainfall_zero_one_maps_to_false_true(
        self, records: dict[str, list[dict[str, Any]]], built: dict[str, pd.DataFrame]
    ) -> None:
        raw = [r["rainfall"] for r in records["weather"]]
        assert set(raw) == {0, 1}  # the real feed sends integers
        assert built["weather"]["rainfall"].tolist() == [bool(v) for v in raw]
        assert int(built["weather"]["rainfall"].sum()) == raw.count(1) == 117

    def test_is_pit_out_lap_preserved(
        self, records: dict[str, list[dict[str, Any]]], built: dict[str, pd.DataFrame]
    ) -> None:
        expected = {
            (r["driver_number"], r["lap_number"]) for r in records["laps"] if r["is_pit_out_lap"]
        }
        laps = built["laps"]
        got = set(
            zip(
                laps.loc[laps["is_pit_out_lap"], "driver_number"],
                laps.loc[laps["is_pit_out_lap"], "lap_number"],
                strict=True,
            )
        )
        assert got == expected
        assert len(got) == 6  # 5 in-subset stops + car 43's lap 31 (no lap time)

    def test_pit_lap_is_the_in_lap(
        self, records: dict[str, list[dict[str, Any]]], built: dict[str, pd.DataFrame]
    ) -> None:
        assert sorted(built["pits"]["lap_number"]) == sorted(
            r["lap_number"] for r in records["pits"]
        )
        laps = built["laps"]
        out_laps = laps[laps["is_pit_out_lap"]]
        pit_out = set(zip(out_laps["driver_number"], out_laps["lap_number"], strict=True))
        checked = 0
        for d, lap in zip(built["pits"]["driver_number"], built["pits"]["lap_number"], strict=True):
            if lap + 1 <= 35:  # the JSON keeps laps 1-35 for these drivers
                assert (d, lap + 1) in pit_out, (
                    f"car {d}: lap after pit lap {lap} is not an out-lap"
                )
                checked += 1
        assert checked > 0

    def test_race_control_sector_kept(
        self, records: dict[str, list[dict[str, Any]]], built: dict[str, pd.DataFrame]
    ) -> None:
        raw_sectors = [r["sector"] for r in records["race_control"]]
        assert built["race_control"]["sector"].notna().sum() == sum(
            s is not None for s in raw_sectors
        )
        assert built["race_control"]["sector"].dropna().astype(int).min() >= 1

    def test_mixed_timestamp_precision_parses_exactly(self, built: dict[str, pd.DataFrame]) -> None:
        # Real race_control mixes "...57.515000+00:00" and "...58+00:00".
        dates = built["race_control"]["date"]
        assert dates.notna().all()
        assert pd.Timestamp("2024-11-03T15:49:57.515Z") in set(dates)
        assert pd.Timestamp("2024-11-03T15:49:58Z") in set(dates)

    def test_leader_numeric_zero_interval_becomes_text_zero(
        self, records: dict[str, list[dict[str, Any]]], built: dict[str, pd.DataFrame]
    ) -> None:
        zeros = sum(1 for r in records["intervals"] if r.get("interval") == 0.0)
        assert zeros > 0
        assert int((built["intervals"]["interval"] == "0.0").sum()) == zeros
        assert "+1 LAP" in set(built["intervals"]["interval"].dropna())

    def test_null_lap_time_and_start_kept(self, built: dict[str, pd.DataFrame]) -> None:
        laps = built["laps"]
        assert int(laps["lap_time_s"].isna().sum()) == 5
        assert int(laps["date_start"].isna().sum()) == 1

    def test_intermediate_normalised(
        self, records: dict[str, list[dict[str, Any]]], built: dict[str, pd.DataFrame]
    ) -> None:
        assert "INTERMEDIATE" in {r["compound"] for r in records["stints"]}
        assert set(built["stints"]["compound"]) <= {"INTER", "WET"}
        assert set(built["stints"]["compound_raw"]) == {r["compound"] for r in records["stints"]}


def test_ingest_to_clean_round_trip(built: dict[str, pd.DataFrame]) -> None:
    data = RoundData(**{t: validate_raw(t, df) for t, df in built.items()})
    laps, report = apply_cleaning_rules(data, Settings(), structlog.get_logger("test"))
    assert len(laps) == len(built["laps"])
    assert laps["flag_non_dry"].all()  # intermediates + rain
    assert report.race_excluded
    assert laps.loc[laps["lap_time_s"].isna(), "flag_missing_data"].all()
