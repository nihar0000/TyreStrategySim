"""
Pandera schemas (data contracts) for every table produced by the data pipeline.

Validation runs at layer boundaries (before writing raw parquet, before writing
clean parquet) and a failure stops that round from being written. Schemas are
lazy, so one run reports every violation, not just the first.

Conventions
  - `driver_number` (int) is the only driver key in every table. It is what
    OpenF1 uses, and having one key means joins can never silently miss.
  - Times are seconds (float); timestamps are timezone-aware UTC.
  - Column names and value sets were checked against real OpenF1 responses
    (2024 Bahrain, Saudi Arabia, São Paulo); see docs/data_dictionary.md.
"""

from __future__ import annotations

from enum import StrEnum
from types import MappingProxyType
from typing import TYPE_CHECKING

import pandera.pandas as pa

if TYPE_CHECKING:
    from collections.abc import Mapping

    import pandas as pd


class Compound(StrEnum):
    """Tyre compound labels used inside tyresim.

    OpenF1 reports the event-relative label (SOFT/MEDIUM/HARD), not Pirelli's
    C-number. Mapping S/M/H to C1–C5 per event is a Phase 2 feature.
    """

    SOFT = "SOFT"
    MEDIUM = "MEDIUM"
    HARD = "HARD"
    INTER = "INTER"
    WET = "WET"


DRY_COMPOUNDS: frozenset[Compound] = frozenset({Compound.SOFT, Compound.MEDIUM, Compound.HARD})
WET_COMPOUNDS: frozenset[Compound] = frozenset({Compound.INTER, Compound.WET})
ALL_COMPOUNDS: frozenset[Compound] = DRY_COMPOUNDS | WET_COMPOUNDS

# OpenF1 label → tyresim label. OpenF1 spells intermediates "INTERMEDIATE"
# (observed in the 2024 São Paulo GP). Labels mapped to None mean "compound
# not known"; those laps are flagged flag_missing_data during cleaning.
# Any label not listed here makes ingest fail, so a new spelling can never
# silently turn wet laps into dry ones.
OPENF1_COMPOUND_MAP: Mapping[str, Compound | None] = MappingProxyType(
    {
        "SOFT": Compound.SOFT,
        "MEDIUM": Compound.MEDIUM,
        "HARD": Compound.HARD,
        "INTERMEDIATE": Compound.INTER,
        "INTER": Compound.INTER,
        "WET": Compound.WET,
        "UNKNOWN": None,
        "TEST_UNKNOWN": None,
    }
)

# Cleaning flags in the order the rules are applied (PROJECT_SPEC §5).
# The order matters for CleaningReport.first_rule_counts.
FLAG_COLUMNS: tuple[str, ...] = (
    "flag_inlap",
    "flag_outlap",
    "flag_lap1",
    "flag_track_status",
    "flag_deleted",
    "flag_missing_data",
    "flag_traffic",
    "flag_non_dry",
    "flag_outlier",
)

# Flags that mean the race itself was disrupted (rather than one lap being
# unrepresentative). Only these count towards race exclusion: a processional
# race with lots of traffic still has usable free-air laps (docs/adr/0002).
DISRUPTION_FLAGS: tuple[str, ...] = ("flag_track_status", "flag_missing_data", "flag_non_dry")
if not set(DISRUPTION_FLAGS) <= set(FLAG_COLUMNS):  # a typo here would only fail per round
    _bad = sorted(set(DISRUPTION_FLAGS) - set(FLAG_COLUMNS))
    raise RuntimeError(f"DISRUPTION_FLAGS not in FLAG_COLUMNS: {_bad}")

# OpenF1 interval / gap text: a number of seconds (Python's str() of a float,
# so an exponent is possible for tiny values) or "+N LAP(S)". Anything else is
# a format we have never seen and must fail ingest rather than be read as
# "no car ahead" (the same reasoning as unknown compound labels).
INTERVAL_TEXT_PATTERN = r"^([-+]?\d+(\.\d+)?([eE][-+]?\d+)?|\+\d+ LAPS?)$"

_UTC = "datetime64[ns, UTC]"
_SEASON = pa.Column(int, pa.Check.ge(2000))
_ROUND = pa.Column(int, pa.Check.ge(1))
_DRIVER = pa.Column(int, pa.Check.gt(0))

# ---------------------------------------------------------------------------
# Raw layer (one file per table per round: data/raw/{season}/r{NN}/{table}.parquet)
# ---------------------------------------------------------------------------

RawLapsSchema = pa.DataFrameSchema(
    {
        "season": _SEASON,
        "round": _ROUND,
        "race_name": pa.Column(str),
        "session_key": pa.Column(int, pa.Check.gt(0)),
        "driver_number": _DRIVER,
        "lap_number": pa.Column(int, pa.Check.ge(1)),
        # Null when OpenF1 has no lap time (kept, then flagged in clean).
        "lap_time_s": pa.Column(float, pa.Check.gt(0), nullable=True),
        # Approximate lap start time (OpenF1 docs). Used to place laps in time
        # against race-control windows, intervals and weather.
        "date_start": pa.Column(_UTC, nullable=True),
        "is_pit_out_lap": pa.Column(bool),
        "duration_sector_1": pa.Column(float, nullable=True),
        "duration_sector_2": pa.Column(float, nullable=True),
        "duration_sector_3": pa.Column(float, nullable=True),
        "st_speed": pa.Column(float, nullable=True),
    },
    unique=["season", "round", "driver_number", "lap_number"],
    strict=True,
    name="RawLaps",
)

RawStintsSchema = pa.DataFrameSchema(
    {
        "season": _SEASON,
        "round": _ROUND,
        "driver_number": _DRIVER,
        "stint": pa.Column(int, pa.Check.ge(1)),
        # tyresim label (see OPENF1_COMPOUND_MAP); null = compound unknown.
        "compound": pa.Column(str, pa.Check.isin(sorted(ALL_COMPOUNDS)), nullable=True),
        # Exactly what OpenF1 sent, kept for audit.
        "compound_raw": pa.Column(str, nullable=True),
        "lap_start": pa.Column(int, pa.Check.ge(1)),
        # lap_end = lap_start - 1 is a zero-lap stint: a set fitted and removed
        # before completing a lap (observed at Monaco 2024, where teams changed
        # tyres under the lap-1 red flag; OpenF1 sends lap_start=1, lap_end=0).
        "lap_end": pa.Column(int, pa.Check.ge(0)),
        # True when OpenF1 had no lap_end and ingest filled it with the
        # driver's last recorded lap.
        "lap_end_imputed": pa.Column(bool),
        # Laps already on the set at the start of the stint (used tyres from
        # qualifying start the race with age > 0). Null when OpenF1 omits it.
        "tyre_age_at_start": pa.Column("Int64", pa.Check.ge(0), nullable=True),
    },
    checks=[pa.Check(lambda df: df["lap_end"] >= df["lap_start"] - 1, name="stint_bounds")],
    unique=["season", "round", "driver_number", "stint"],
    strict=True,
    name="RawStints",
)

RawPitsSchema = pa.DataFrameSchema(
    {
        "season": _SEASON,
        "round": _ROUND,
        "driver_number": _DRIVER,
        # The in-lap: the lap at whose end the car entered the pit lane.
        # Verified: lap_number + 1 is always an OpenF1 is_pit_out_lap.
        "lap_number": pa.Column(int, pa.Check.ge(1)),
        "date": pa.Column(_UTC),
        # Pit-lane time from entry to exit, stationary time included
        # (observed 20–75 s; red-flag stoppages can exceed 20 minutes,
        # so there is deliberately no upper bound here).
        "pit_duration_s": pa.Column(float, pa.Check.gt(0), nullable=True),
        "lane_duration_s": pa.Column(float, pa.Check.gt(0), nullable=True),
        "stop_duration_s": pa.Column(float, pa.Check.gt(0), nullable=True),
    },
    unique=["season", "round", "driver_number", "date"],
    strict=True,
    name="RawPits",
)

RawIntervalsSchema = pa.DataFrameSchema(
    {
        "season": _SEASON,
        "round": _ROUND,
        "driver_number": _DRIVER,
        "date": pa.Column(_UTC),
        # Stored as the original text because OpenF1 mixes numbers with
        # strings such as "+1 LAP"; parsed during cleaning.
        "interval": pa.Column(str, pa.Check.str_matches(INTERVAL_TEXT_PATTERN), nullable=True),
        "gap_to_leader": pa.Column(str, pa.Check.str_matches(INTERVAL_TEXT_PATTERN), nullable=True),
    },
    strict=True,
    name="RawIntervals",
)

RawRaceControlSchema = pa.DataFrameSchema(
    {
        "season": _SEASON,
        "round": _ROUND,
        "date": pa.Column(_UTC),
        # Leader's lap. 0 = before the start: OpenF1 logs pre-race notices at
        # lap 0 (observed 2026 Australia: "PINK HEAD PADDING MATERIAL MUST BE
        # USED"). Cleaning never reads this column (it uses timestamps).
        "lap_number": pa.Column("Int64", pa.Check.ge(0), nullable=True),
        "category": pa.Column(str),
        "flag": pa.Column(str, nullable=True),
        "scope": pa.Column(str, nullable=True),
        "sector": pa.Column("Int64", pa.Check.ge(1), nullable=True),
        "driver_number": pa.Column("Int64", pa.Check.gt(0), nullable=True),
        "message": pa.Column(str),
    },
    strict=True,
    name="RawRaceControl",
)

RawWeatherSchema = pa.DataFrameSchema(
    {
        "season": _SEASON,
        "round": _ROUND,
        "date": pa.Column(_UTC),
        "rainfall": pa.Column(bool),
        "air_temperature": pa.Column(float, nullable=True),
        "track_temperature": pa.Column(float, nullable=True),
    },
    strict=True,
    name="RawWeather",
)

RAW_SCHEMAS: Mapping[str, pa.DataFrameSchema] = MappingProxyType(
    {
        "laps": RawLapsSchema,
        "stints": RawStintsSchema,
        "pits": RawPitsSchema,
        "intervals": RawIntervalsSchema,
        "race_control": RawRaceControlSchema,
        "weather": RawWeatherSchema,
    }
)
RAW_TABLES: tuple[str, ...] = tuple(RAW_SCHEMAS)

# Official classification from Jolpica (data/raw/{season}/r{NN}/results.parquet).
# An auxiliary table: it isn't one of the six OpenF1 tables that make a round
# complete, so older rounds without it stay valid and are backfilled with
# `tyresim ingest --results-only`. Verified against real data (2024 R1, R21,
# 2026 R7): `number` is the car number raced, equal to OpenF1 driver_number
# (not permanentNumber: Verstappen raced #1 in 2024; Jolpica's current permanentNumber is 3).
RawResultsSchema = pa.DataFrameSchema(
    {
        "season": _SEASON,
        "round": _ROUND,
        "driver_number": _DRIVER,
        # Jolpica gives every car a position, retirements included.
        "position": pa.Column(int, pa.Check.ge(1)),
        # The classification: a number for a classified car, else R (retired),
        # D (disqualified), W (withdrawn/did not start), N (not classified), E (excluded),
        # F (failed to qualify).
        "position_text": pa.Column(str, pa.Check.str_matches(r"^(\d+|[RDWNEF])$")),
        "status": pa.Column(str),  # e.g. Finished, Lapped, Retired, Did not start
        "laps": pa.Column(int, pa.Check.ge(0)),
        "grid": pa.Column(int, pa.Check.ge(0)),  # 0 = pit-lane start
    },
    unique=["season", "round", "driver_number"],
    strict=True,
    name="RawResults",
)

AUX_SCHEMAS: Mapping[str, pa.DataFrameSchema] = MappingProxyType({"results": RawResultsSchema})
AUX_TABLES: tuple[str, ...] = tuple(AUX_SCHEMAS)

# ---------------------------------------------------------------------------
# Clean layer (data/clean/{season}/r{NN}/laps.parquet)
# ---------------------------------------------------------------------------


def _is_clean_consistent(df: pd.DataFrame) -> pd.Series:
    removed = df[list(FLAG_COLUMNS)].any(axis=1) | df["race_excluded"]
    return df["is_clean"] == ~removed


CleanLapsSchema = pa.DataFrameSchema(
    {
        **RawLapsSchema.columns,
        # From the stints table; null when no stint covers the lap.
        "stint": pa.Column("Int64", pa.Check.ge(1), nullable=True),
        "compound": pa.Column(str, pa.Check.isin(sorted(ALL_COMPOUNDS)), nullable=True),
        **{flag: pa.Column(bool) for flag in FLAG_COLUMNS},
        # True for every lap of a race where more than max_lap_removal_fraction
        # of laps carry a DISRUPTION_FLAGS flag (ADR 0002); never clean.
        "race_excluded": pa.Column(bool),
        "is_clean": pa.Column(bool),
    },
    checks=[pa.Check(_is_clean_consistent, name="is_clean_consistent")],
    unique=["season", "round", "driver_number", "lap_number"],
    strict=True,
    name="CleanLaps",
)


# ---------------------------------------------------------------------------
# Features layer (data/features/{season}/r{NN}/laps.parquet)
# ---------------------------------------------------------------------------


def _model_ready_complete(df: pd.DataFrame) -> pd.Series:
    """A model-ready lap has everything the degradation model reads."""
    needed = ["lap_time_s", "stint", "stint_id", "laps_in_stint", "tyre_age", "compound"]
    complete = df[needed].notna().all(axis=1)
    return ~df["model_ready"] | (complete & df["is_clean"])


def _tyre_age_consistent(df: pd.DataFrame) -> pd.Series:
    """Tyre age is never below laps run in the stint (a set can't get younger)."""
    both = df["tyre_age"].notna() & df["laps_in_stint"].notna()
    return ~both | (df["tyre_age"] >= df["laps_in_stint"])


FeatureLapsSchema = pa.DataFrameSchema(
    {
        "season": _SEASON,
        "round": _ROUND,
        "race_name": pa.Column(str),
        "driver_number": _DRIVER,
        # Race lap n: drives the race-progress term (fuel burn + track evolution).
        "lap_number": pa.Column(int, pa.Check.ge(1)),
        "lap_time_s": pa.Column(float, pa.Check.gt(0), nullable=True),
        "stint": pa.Column("Int64", pa.Check.ge(1), nullable=True),
        # "{driver_number}-{stint}": the block for bootstrap and grouped CV.
        "stint_id": pa.Column(str, nullable=True),
        "compound": pa.Column(str, pa.Check.isin(sorted(ALL_COMPOUNDS)), nullable=True),
        # Pirelli C-number (1 = hardest); null when the race isn't in
        # configs/compound_nominations.yaml or the tyre isn't a dry compound.
        "c_number": pa.Column("Int64", pa.Check.in_range(1, 6), nullable=True),
        # Laps since this stint's first lap (0 = the out-lap / first lap).
        "laps_in_stint": pa.Column("Int64", pa.Check.ge(0), nullable=True),
        # Laps on the set: tyre_age_at_start (used sets from qualifying) +
        # laps_in_stint. The x-axis of every degradation curve.
        "tyre_age": pa.Column("Int64", pa.Check.ge(0), nullable=True),
        "is_clean": pa.Column(bool),
        # Clean, dry, and every model input present.
        "model_ready": pa.Column(bool),
    },
    checks=[
        pa.Check(_model_ready_complete, name="model_ready_complete"),
        pa.Check(_tyre_age_consistent, name="tyre_age_consistent"),
    ],
    unique=["season", "round", "driver_number", "lap_number"],
    strict=True,
    name="FeatureLaps",
)


def validate_raw(table: str, df: pd.DataFrame) -> pd.DataFrame:
    """Validate one raw table (OpenF1 or auxiliary). Raises
    pandera.errors.SchemaErrors listing every problem."""
    schema = RAW_SCHEMAS.get(table) or AUX_SCHEMAS[table]
    return schema.validate(df, lazy=True)


def validate_clean_laps(df: pd.DataFrame) -> pd.DataFrame:
    """Validate clean laps. Raises pandera.errors.SchemaErrors listing every problem."""
    return CleanLapsSchema.validate(df, lazy=True)


def validate_feature_laps(df: pd.DataFrame) -> pd.DataFrame:
    """Validate a features table (all errors reported at once)."""
    return FeatureLapsSchema.validate(df, lazy=True)
