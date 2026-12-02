"""Unit tests for the pandera data contracts (src/tyresim/data/schemas.py)."""

from __future__ import annotations

import pandas as pd
import pandera.errors
import pytest
import structlog

from tests.synthetic import build
from tyresim.config import Settings
from tyresim.data.clean import apply_cleaning_rules
from tyresim.data.schemas import (
    ALL_COMPOUNDS,
    FLAG_COLUMNS,
    OPENF1_COMPOUND_MAP,
    WET_COMPOUNDS,
    validate_clean_laps,
    validate_raw,
)


def raw() -> dict[str, pd.DataFrame]:
    data = build()
    return {name: getattr(data, name).copy() for name in data.__dataclass_fields__}


class TestVocabulary:
    def test_openf1_intermediate_maps_to_wet_compound(self) -> None:
        assert OPENF1_COMPOUND_MAP["INTERMEDIATE"] in WET_COMPOUNDS

    def test_every_mapped_label_is_known(self) -> None:
        assert {v for v in OPENF1_COMPOUND_MAP.values() if v} <= ALL_COMPOUNDS

    def test_flag_order_matches_spec(self) -> None:
        assert FLAG_COLUMNS[0] == "flag_inlap"
        assert FLAG_COLUMNS[-1] == "flag_outlier"
        assert len(set(FLAG_COLUMNS)) == len(FLAG_COLUMNS)


class TestRawSchemas:
    @pytest.mark.parametrize(
        "table", ["laps", "stints", "pits", "intervals", "race_control", "weather"]
    )
    def test_valid_tables_pass(self, table: str) -> None:
        validate_raw(table, raw()[table])

    def test_duplicate_lap_key_fails(self) -> None:
        laps = raw()["laps"]
        with pytest.raises(pandera.errors.SchemaErrors):
            validate_raw("laps", pd.concat([laps, laps.iloc[:1]], ignore_index=True))

    def test_non_positive_lap_time_fails(self) -> None:
        laps = raw()["laps"]
        laps.loc[0, "lap_time_s"] = 0.0
        with pytest.raises(pandera.errors.SchemaErrors):
            validate_raw("laps", laps)

    def test_null_lap_time_allowed(self) -> None:
        laps = raw()["laps"]
        laps.loc[0, "lap_time_s"] = float("nan")
        validate_raw("laps", laps)

    def test_extra_column_fails_strict_schema(self) -> None:
        laps = raw()["laps"].assign(surprise=1)
        with pytest.raises(pandera.errors.SchemaErrors):
            validate_raw("laps", laps)

    def test_pre_race_notice_at_lap_zero_allowed(self) -> None:
        # OpenF1 logs pre-race notices at lap 0 (2026 Australia).
        rc = raw()["race_control"]
        rc["lap_number"] = rc["lap_number"].astype("Int64")
        rc.loc[0, "lap_number"] = 0
        validate_raw("race_control", rc)

    def test_negative_race_control_lap_fails(self) -> None:
        rc = raw()["race_control"]
        rc["lap_number"] = rc["lap_number"].astype("Int64")
        rc.loc[0, "lap_number"] = -1
        with pytest.raises(pandera.errors.SchemaErrors):
            validate_raw("race_control", rc)

    def test_stint_end_before_start_fails(self) -> None:
        stints = raw()["stints"]
        stints.loc[3, "lap_end"] = int(stints.loc[3, "lap_start"]) - 2
        with pytest.raises(pandera.errors.SchemaErrors):
            validate_raw("stints", stints)

    def test_zero_lap_stint_allowed(self) -> None:
        # Monaco 2024: tyres changed under the lap-1 red flag -> lap_start=1, lap_end=0.
        stints = raw()["stints"]
        extra = stints.iloc[[0]].assign(stint=99, lap_start=1, lap_end=0)
        validate_raw("stints", pd.concat([stints, extra], ignore_index=True))

    def test_unknown_compound_fails(self) -> None:
        stints = raw()["stints"]
        stints.loc[0, "compound"] = "INTERMEDIATE"  # must be normalised to INTER first
        with pytest.raises(pandera.errors.SchemaErrors):
            validate_raw("stints", stints)

    def test_long_red_flag_pit_duration_allowed(self) -> None:
        pits = raw()["pits"]
        pits.loc[0, "pit_duration_s"] = 1425.7  # observed at 2024 São Paulo (red flag)
        validate_raw("pits", pits)

    def test_lazy_validation_reports_every_problem(self) -> None:
        laps = raw()["laps"]
        laps.loc[0, "lap_number"] = 0
        laps.loc[1, "driver_number"] = -1
        with pytest.raises(pandera.errors.SchemaErrors) as info:
            validate_raw("laps", laps)
        assert {"lap_number", "driver_number"} <= set(info.value.failure_cases["column"])


class TestCleanSchema:
    def _clean(self) -> pd.DataFrame:
        laps, _ = apply_cleaning_rules(build(), Settings(), structlog.get_logger("test"))
        return laps

    def test_cleaned_laps_pass(self) -> None:
        validate_clean_laps(self._clean())

    def test_inconsistent_is_clean_fails(self) -> None:
        laps = self._clean()
        laps.loc[laps["flag_inlap"], "is_clean"] = True
        with pytest.raises(pandera.errors.SchemaErrors):
            validate_clean_laps(laps)

    def test_missing_flag_column_fails(self) -> None:
        with pytest.raises(pandera.errors.SchemaErrors):
            validate_clean_laps(self._clean().drop(columns=["flag_traffic"]))
