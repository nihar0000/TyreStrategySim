"""
Pandera schemas for every table produced by the data pipeline.

Call validate_*(df) at write time to catch schema violations early.
Validation is intentionally NOT called on every read — only at layer boundaries.

Compounds we recognise. Jolpica/f1db may use different naming conventions;
the ingest layer normalises to these values before writing parquet.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import pandera.pandas as pa

if TYPE_CHECKING:
    import pandas as pd

VALID_COMPOUNDS = {
    "C1",
    "C2",
    "C3",
    "C4",
    "C5",
    "HARD",
    "MEDIUM",
    "SOFT",
    "INTER",
    "WET",
    "UNKNOWN",
}

RawLapsSchema = pa.DataFrameSchema(
    {
        "season": pa.Column(int, pa.Check.ge(2000)),
        "round": pa.Column(int, pa.Check.ge(1)),
        "race_name": pa.Column(str),
        "lap_number": pa.Column(int, pa.Check.ge(1)),
        "driver_id": pa.Column(str),
        "lap_time_s": pa.Column(float, pa.Check.gt(0)),
        # position is not available from OpenF1 laps; stored as pandas nullable Int64
        "position": pa.Column("Int64", [pa.Check.ge(1), pa.Check.le(30)], nullable=True),
    },
    strict=False,  # allow extra columns (e.g. added during processing)
    name="RawLaps",
)

RawPitStopsSchema = pa.DataFrameSchema(
    {
        "season": pa.Column(int, pa.Check.ge(2000)),
        "round": pa.Column(int, pa.Check.ge(1)),
        "driver_id": pa.Column(str),
        "stop": pa.Column(int, pa.Check.ge(1)),
        "lap": pa.Column(int, pa.Check.ge(1)),
        "duration_s": pa.Column(float, [pa.Check.gt(0), pa.Check.le(600)], nullable=True),
    },
    strict=False,
    name="RawPitStops",
)

RawCompoundsSchema = pa.DataFrameSchema(
    {
        "season": pa.Column(int, pa.Check.ge(2000)),
        "round": pa.Column(int, pa.Check.ge(1)),
        "driver_id": pa.Column(str),
        "stint": pa.Column(int, pa.Check.ge(1)),
        "compound": pa.Column(str, pa.Check.isin(VALID_COMPOUNDS)),
    },
    strict=False,
    name="RawCompounds",
)

# Flag columns added by the cleaner (8 rules + is_clean derived column).
_FLAG_COLUMNS = {
    "flag_inlap": pa.Column(bool),
    "flag_outlap": pa.Column(bool),
    "flag_lap1": pa.Column(bool),
    "flag_sc_heuristic": pa.Column(bool),
    "flag_deleted": pa.Column(bool),
    "flag_traffic": pa.Column(bool),
    "flag_non_dry": pa.Column(bool),
    "flag_outlier": pa.Column(bool),
    "is_clean": pa.Column(bool),
}

CleanLapsSchema = pa.DataFrameSchema(
    {
        # core columns from RawLaps
        "season": pa.Column(int, pa.Check.ge(2000)),
        "round": pa.Column(int, pa.Check.ge(1)),
        "race_name": pa.Column(str),
        "lap_number": pa.Column(int, pa.Check.ge(1)),
        "driver_id": pa.Column(str),
        "lap_time_s": pa.Column(float, pa.Check.gt(0)),
        "position": pa.Column("Int64", [pa.Check.ge(1), pa.Check.le(30)], nullable=True),
        # flag columns
        **_FLAG_COLUMNS,
    },
    strict=False,
    name="CleanLaps",
)


def validate_raw_laps(df: pd.DataFrame) -> pd.DataFrame:
    return RawLapsSchema.validate(df)


def validate_raw_pitstops(df: pd.DataFrame) -> pd.DataFrame:
    return RawPitStopsSchema.validate(df)


def validate_raw_compounds(df: pd.DataFrame) -> pd.DataFrame:
    return RawCompoundsSchema.validate(df)


def validate_clean_laps(df: pd.DataFrame) -> pd.DataFrame:
    return CleanLapsSchema.validate(df)
