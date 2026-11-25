"""
Lap-cleaning rules (PROJECT_SPEC §5): flag every lap that does not show a
car's true, representative racing pace on its tyres.

Rows are NEVER dropped. Each rule adds a boolean flag column, so later phases
can still use the removed laps (in/out-laps feed pit-loss estimation) and the
cleaning report can say exactly what each rule removed.

Rules, in the spec's order (plain-language "why" for each):

  1. flag_inlap / flag_outlap: the lap into the pits and the lap out of them
     include driving through the pit lane, so they are ~20 s slower for
     reasons unrelated to the tyres. Source: OpenF1 /pit (in-lap) and the
     laps' is_pit_out_lap.
  2. flag_lap1: the race starts from a standstill, so lap 1 is not
     comparable with flying laps.
  3. flag_track_status: under a Safety Car, Virtual Safety Car or red flag
     the whole field drives slowly on purpose; under a local yellow flag
     drivers must slow in that sector. Windows come from official OpenF1
     race-control messages; a lap is flagged if it overlaps any window. The
     first lap after a neutralisation (cold tyres, restart from a queue) is
     flagged too (track_status_laps_after).
  4. flag_deleted: lap times the stewards deleted for track limits (the
     driver gained time by leaving the track). flag_missing_data: laps with
     no lap time, no start time, no known compound, or no gap data (so
     traffic can't be ruled out) cannot be used.
  5. flag_traffic: a car close behind another loses downforce in its "dirty
     air", so its lap understates the car's pace. Flagged when the average
     gap to the car ahead (OpenF1 /intervals) over the lap is below
     traffic_gap_threshold_s.
  6. flag_non_dry: wet or intermediate tyres behave completely differently,
     and a drying track speeds up for reasons unrelated to tyre wear. The
     spec only models fully dry races, so if any lap is on a wet compound, or
     rain was recorded in at least rain_min_samples weather samples during
     the race, every lap is flagged.
  7. flag_outlier: a robust check for one-off *slow* laps (a lock-up, a
     moment off track) that the rules above didn't explain. See
     _flag_outliers for why it uses a rolling median.
  8. race_excluded: if more than max_lap_removal_fraction of a race's laps
     are lost to *disruption* (track status, missing data, wet conditions),
     the race is too disrupted to fit reliably and all its laps are marked
     not clean. Traffic, pit, lap-1, deleted and outlier laps are removed
     lap by lap but do not count towards exclusion (docs/adr/0002).

Each flag records whether *that rule* applies to a lap, independently of the
others, except flag_outlier, which is only evaluated on laps no other rule
flagged (so a pit lap can't distort the outlier statistics). `is_clean` is
True only when no flag is set and the race is not excluded. The report also
attributes each removed lap to the *first* rule that removed it, which is the
"share removed per rule" the spec asks for.
"""

from __future__ import annotations

import json
import math
import re
import unicodedata
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd
import pandera.errors
import pyarrow as pa

from tyresim.data.ingest import IngestError, Manifest
from tyresim.data.io import (
    clean_laps_path,
    clean_season_dir,
    cleaning_report_path,
    manifest_path,
    raw_table_path,
    read_parquet,
    write_parquet,
    write_text,
)
from tyresim.data.schemas import (
    DISRUPTION_FLAGS,
    FLAG_COLUMNS,
    RAW_TABLES,
    WET_COMPOUNDS,
    validate_clean_laps,
    validate_raw,
)

if TYPE_CHECKING:
    from collections.abc import Mapping
    from pathlib import Path

    import structlog

    from tyresim.config import Settings

# Scales the median absolute deviation to a standard deviation for normally
# distributed noise (1 / Φ⁻¹(0.75)). With it, outlier_mad_k is in σ units.
MAD_TO_SIGMA = 1.4826

_DELETED_RE = re.compile(r"^CAR (\d+) \([^)]*\) TIME (?:(\d+):)?(\d+(?:\.\d+)?) DELETED")
_LAP_RE = re.compile(r"\bLAP (\d+)\b")
_YELLOW_FLAGS = frozenset({"YELLOW", "DOUBLE YELLOW"})
_TRACK_CLEAR_FLAGS = frozenset({"CLEAR", "GREEN"})

# Kinds of neutralisation, least to most severe. A period that escalates
# (VSC -> SC, SC -> red flag) takes the most severe kind it reached.
NEUTRAL_SC = "SC"
NEUTRAL_VSC = "VSC"
NEUTRAL_RED = "RED"
NEUTRAL_SEVERITY: Mapping[str, int] = MappingProxyType(
    {NEUTRAL_VSC: 1, NEUTRAL_SC: 2, NEUTRAL_RED: 3}
)


@dataclass(frozen=True)
class Neutralisation:
    """One Safety Car, Virtual Safety Car or red-flag period of a race.

    start/end are the race-control timestamps that open and close it (the
    same window cleaning rule 3 uses). start_lap/end_lap are race control's
    lap numbers on those messages, i.e. the leader's lap; end_lap is None
    when the race finished under the neutralisation (no closing message
    before the data ends) or the message had no lap number.
    """

    kind: str
    start: pd.Timestamp
    end: pd.Timestamp
    start_lap: int | None
    end_lap: int | None


# Diagnostics that point at a data-quality problem (non-zero = worth a look).
# Shown on each race's summary line and logged as warnings. The others are
# informational (window counts, rain samples, skipped short stints).
DATA_QUALITY_KEYS: tuple[str, ...] = (
    "pit_record_mismatches",
    "deleted_messages_unmatched",
    "laps_without_gap_data",
    "unclosed_neutralisations",
    "unclosed_yellows",
    "orphan_sc_endings",
)


class CleaningError(RuntimeError):
    """A round's raw data is inconsistent and cannot be cleaned."""


# ---------------------------------------------------------------------------
# Inputs and report
# ---------------------------------------------------------------------------


@dataclass(frozen=True, eq=False)
class RoundData:
    """The six raw tables for one race.

    Checked on construction: laps is non-empty and every table describes the
    same single (season, round). The DataFrames themselves are not copied, so
    treat them as read-only (apply_cleaning_rules never modifies them).
    eq=False: comparing DataFrames with == is ambiguous, so RoundData uses
    identity equality.
    """

    laps: pd.DataFrame
    stints: pd.DataFrame
    pits: pd.DataFrame
    intervals: pd.DataFrame
    race_control: pd.DataFrame
    weather: pd.DataFrame

    def __post_init__(self) -> None:
        if self.laps.empty:
            msg = "laps table is empty"
            raise CleaningError(msg)
        keys = set(zip(self.laps["season"], self.laps["round"], strict=True))
        if len(keys) != 1:
            msg = f"laps must cover exactly one (season, round), got {sorted(keys)}"
            raise CleaningError(msg)
        for name in ("stints", "pits", "intervals", "race_control", "weather"):
            table = getattr(self, name)
            other = set(zip(table["season"], table["round"], strict=True))
            if other - keys:
                msg = f"{name} has rows for {sorted(other - keys)}, laps are {sorted(keys)}"
                raise CleaningError(msg)

    @property
    def season(self) -> int:
        return int(self.laps["season"].iloc[0])

    @property
    def round_num(self) -> int:
        return int(self.laps["round"].iloc[0])

    @classmethod
    def load(cls, data_dir: Path, season: int, round_num: int) -> RoundData:
        """Read and schema-validate one round's raw parquet files.

        Raises OSError (missing or corrupt file) or pandera SchemaErrors.
        """
        tables = {
            name: validate_raw(
                name, read_parquet(raw_table_path(data_dir, season, round_num, name))
            )
            for name in RAW_TABLES
        }
        return cls(**tables)


@dataclass(frozen=True)
class CleaningReport:
    """What cleaning removed from one race, with derived figures as properties.

    removed_counts:     laps each rule flags (a lap can count under several rules).
    first_rule_counts:  each removed lap counted once, under the first rule (in
                        FLAG_COLUMNS order) that flags it; sums to total_removed.
    disruption_removed: laps with any DISRUPTION_FLAGS flag; this alone decides
                        race exclusion.
    diagnostics:        data-quality counters (e.g. pit stops with no matching
                        out-lap, deleted-lap messages that matched no lap).
    """

    season: int
    round_num: int
    race_name: str
    total_laps: int
    removed_counts: Mapping[str, int]
    first_rule_counts: Mapping[str, int]
    total_removed: int
    disruption_removed: int
    exclusion_threshold: float
    diagnostics: Mapping[str, int] = field(default_factory=dict)
    # Smallest count of a DATA_QUALITY_KEYS diagnostic that counts as a
    # warning (default 1). Lets a few expected laps without gap data pass.
    warn_min_counts: Mapping[str, int] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.total_laps < 1:
            msg = "total_laps must be >= 1"
            raise ValueError(msg)
        if not 0 < self.exclusion_threshold <= 1:
            msg = f"exclusion_threshold must be in (0, 1], got {self.exclusion_threshold}"
            raise ValueError(msg)
        for name in ("removed_counts", "first_rule_counts"):
            counts = getattr(self, name)
            if tuple(counts) != FLAG_COLUMNS:
                msg = f"{name} keys must be FLAG_COLUMNS in order, got {tuple(counts)}"
                raise ValueError(msg)
            if any(not 0 <= v <= self.total_laps for v in counts.values()):
                msg = f"{name} values must be within [0, total_laps]"
                raise ValueError(msg)
        if not 0 <= self.total_removed <= self.total_laps:
            msg = "total_removed must be within [0, total_laps]"
            raise ValueError(msg)
        if not 0 <= self.disruption_removed <= self.total_removed:
            msg = "disruption_removed must be within [0, total_removed]"
            raise ValueError(msg)
        if sum(self.first_rule_counts.values()) != self.total_removed:
            msg = "first_rule_counts must sum to total_removed"
            raise ValueError(msg)
        over = [k for k in FLAG_COLUMNS if self.first_rule_counts[k] > self.removed_counts[k]]
        if over:
            msg = f"first_rule_counts exceeds removed_counts for {over}"
            raise ValueError(msg)
        if any(v < 0 for v in self.diagnostics.values()):
            msg = "diagnostics must be non-negative"
            raise ValueError(msg)
        for name in ("removed_counts", "first_rule_counts", "diagnostics", "warn_min_counts"):
            object.__setattr__(self, name, MappingProxyType(dict(getattr(self, name))))

    @property
    def total_removed_pct(self) -> float:
        return self.total_removed / self.total_laps if self.total_laps else 0.0

    @property
    def disruption_pct(self) -> float:
        return self.disruption_removed / self.total_laps if self.total_laps else 0.0

    @property
    def race_excluded(self) -> bool:
        return self.disruption_pct > self.exclusion_threshold

    @property
    def removed_pcts(self) -> dict[str, float]:
        n = self.total_laps or 1
        return {k: v / n for k, v in self.removed_counts.items()}

    @property
    def first_rule_pcts(self) -> dict[str, float]:
        n = self.total_laps or 1
        return {k: v / n for k, v in self.first_rule_counts.items()}

    def to_dict(self) -> dict[str, Any]:
        return {
            "season": self.season,
            "round": self.round_num,
            "race_name": self.race_name,
            "total_laps": self.total_laps,
            "total_removed": self.total_removed,
            "total_removed_pct": round(self.total_removed_pct, 4),
            "disruption_removed": self.disruption_removed,
            "disruption_pct": round(self.disruption_pct, 4),
            "race_excluded": self.race_excluded,
            "exclusion_threshold": self.exclusion_threshold,
            "removed_counts": dict(self.removed_counts),
            "first_rule_counts": dict(self.first_rule_counts),
            "first_rule_pcts": {k: round(v, 4) for k, v in self.first_rule_pcts.items()},
            "diagnostics": dict(self.diagnostics),
        }

    def data_quality_warnings(self) -> dict[str, int]:
        """Non-zero data-quality diagnostics (see DATA_QUALITY_KEYS)."""
        return {
            k: self.diagnostics[k]
            for k in DATA_QUALITY_KEYS
            if self.diagnostics.get(k, 0) >= self.warn_min_counts.get(k, 1)
        }

    def summary_line(self) -> str:
        """One ASCII line per race (ASCII so it prints on any Windows console),
        ending with any data-quality warnings so they can't go unnoticed."""
        status = "EXCLUDED" if self.race_excluded else "ok"
        per_rule = " ".join(
            f"{k.removeprefix('flag_')}={v:.0%}" for k, v in self.first_rule_pcts.items() if v > 0
        )
        name = unicodedata.normalize("NFKD", self.race_name).encode("ascii", "ignore").decode()
        warnings = " ".join(f"{k}={v}" for k, v in self.data_quality_warnings().items())
        return (
            f"[{self.season} R{self.round_num:02d}] {name[:26]:<26} "
            f"laps={self.total_laps:<5} removed={self.total_removed_pct:6.1%} "
            f"disrupted={self.disruption_pct:6.1%}  {status:<8}  {per_rule}"
            + (f"  WARN: {warnings}" if warnings else "")
        )


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _attach_stints(laps: pd.DataFrame, stints: pd.DataFrame) -> pd.DataFrame:
    """Add `stint` and `compound` to each lap from the stints table.

    Raises CleaningError if two stints of one driver cover the same lap.
    """
    lengths = (stints["lap_end"] - stints["lap_start"] + 1).to_numpy()
    expanded = pd.DataFrame(
        {
            "driver_number": np.repeat(stints["driver_number"].to_numpy(), lengths),
            "lap_number": np.concatenate(
                [
                    np.arange(a, b + 1)
                    for a, b in zip(stints["lap_start"], stints["lap_end"], strict=True)
                ]
            )
            if len(stints)
            else np.array([], dtype="int64"),
            "stint": np.repeat(stints["stint"].to_numpy(), lengths),
            "compound": np.repeat(stints["compound"].to_numpy(dtype=object), lengths),
        }
    )
    dupes = expanded.duplicated(["driver_number", "lap_number"])
    if dupes.any():
        bad = expanded.loc[dupes, ["driver_number", "lap_number"]].head(5).to_dict("records")
        msg = f"overlapping stints cover the same lap(s): {bad}"
        raise CleaningError(msg)
    out = laps.merge(expanded, on=["driver_number", "lap_number"], how="left", validate="1:1")
    out["stint"] = out["stint"].astype("Int64")
    compound = out["compound"].astype(object)
    compound[compound.isna()] = None
    out["compound"] = compound
    return out


def _lap_times_window(laps: pd.DataFrame) -> tuple[pd.Series, pd.Series]:
    """Each lap's start and end timestamps (NaT where unknown)."""
    t0 = laps["date_start"]
    t1 = t0 + pd.to_timedelta(laps["lap_time_s"], unit="s")
    return t0, t1


# ---------------------------------------------------------------------------
# Rules
# ---------------------------------------------------------------------------


def _flag_in_out(laps: pd.DataFrame, pits: pd.DataFrame) -> tuple[pd.Series, pd.Series, int]:
    """Rule 1: in-laps and out-laps.

    In-lap = OpenF1 /pit lap, or the lap before an out-lap.
    Out-lap = OpenF1 is_pit_out_lap, or the lap after a /pit lap.
    Using both sources means one missing record can't leave a pit lap in the
    clean data. Disagreements between them are counted, not hidden.
    """
    keys = list(zip(laps["driver_number"], laps["lap_number"], strict=True))
    key_set = set(keys)
    pit_keys = set(zip(pits["driver_number"], pits["lap_number"], strict=True))
    out_keys = {k for k, out in zip(keys, laps["is_pit_out_lap"], strict=True) if out}

    after_pit = {(d, lap + 1) for d, lap in pit_keys}
    before_out = {(d, lap - 1) for d, lap in out_keys}
    outlap = pd.Series([k in out_keys or k in after_pit for k in keys], index=laps.index)
    inlap = pd.Series([k in pit_keys or k in before_out for k in keys], index=laps.index)

    mismatches = sum(1 for k in after_pit if k in key_set and k not in out_keys) + sum(
        1 for k in before_out if k in key_set and k not in pit_keys
    )
    return inlap, outlap, mismatches


def _neutral_kind(message: str, flag: str | None) -> str:
    """SC, VSC or RED for a message that opens (or escalates) a neutralisation.

    VSC messages read "VIRTUAL SAFETY CAR DEPLOYED" in 2024-2025 and
    "VSC DEPLOYED" / "VSC ENDING" in 2026 (both observed in OpenF1 data).
    """
    if flag == "RED":
        return NEUTRAL_RED
    if "VIRTUAL" in message or message.startswith("VSC"):
        return NEUTRAL_VSC
    return NEUTRAL_SC


def _worse(current: str, new: str) -> str:
    return new if NEUTRAL_SEVERITY[new] > NEUTRAL_SEVERITY[current] else current


def _is_red_flag(category: object, flag: str | None, message: str) -> bool:
    """Does this message stop the race?

    2024-2025 send a Flag message with flag RED ("RED FLAG"). 2026 sends no
    RED flag at all: only category Other "RED FLAG - RACE SUSPENDED" next to
    SessionStatus "SESSION ABORTED" (all four 2026 red flags: Monaco,
    Zandvoort, Monza, Mexico City). Messages that merely mention a red flag
    ("... NOTED - RED FLAG INFRINGEMENT") don't start with it, so don't count.
    """
    if flag == "RED" or message.startswith("RED FLAG"):
        return True
    return category == "SessionStatus" and "ABORTED" in message


# Race control's message at the moment a race (re)starts. "... START PROCEDURE"
# messages are announcements sent while the cars are stopped, so they don't count.
_RESTART_MESSAGES = frozenset({"STANDING START", "ROLLING START"})


def _track_status_windows(
    race_control: pd.DataFrame,
    session_end: pd.Timestamp,
    *,
    include_yellow: bool,
    restart_link: pd.Timedelta,
) -> tuple[
    list[tuple[pd.Timestamp, pd.Timestamp]],
    list[pd.Timestamp],
    dict[str, int],
    list[Neutralisation],
]:
    """Time windows of non-green track status from race-control messages.

    Returns (windows, neutralisation_end_times, diagnostics, neutralisations).
    The last item types each SC / VSC / red-flag window (yellows aren't
    neutralisations); it is what the Safety Car model and pit-loss
    classification use, so they see exactly the windows cleaning removed.

    OpenF1 message patterns (observed in 2024 Bahrain, Saudi Arabia, São Paulo,
    except where marked defensive):
      - Neutralisation starts: category SafetyCar with "...SAFETY CAR DEPLOYED"
        (SC and VSC; 2026 sends "VSC DEPLOYED"), or a red flag (flag RED, a
        message starting "RED FLAG", or SessionStatus "... ABORTED" in 2026).
      - Neutralisation ends: the next track-wide clear (scope Track, flag
        CLEAR "TRACK CLEAR" or GREEN). It comes after "SAFETY CAR IN THIS
        LAP" / "VIRTUAL SAFETY CAR ENDING", so the last slow lap is included.
      - Red flags: OpenF1 sends "TRACK CLEAR" while the cars are still stopped
        (São Paulo 2024: 17:01:15, restart 17:02:00). After a RED, track
        clears are ignored and the window closes at the next "SESSION STARTED".
      - Defensive (0 occurrences in the 2024 season): a "SAFETY CAR IN THIS
        LAP" / "...ENDING" with no open window (an SC leading a restart
        without its own DEPLOYED message) opens a window
        from the restart if the restart was within `restart_link`
        (track_status_restart_link_laps median laps), otherwise from the
        message itself, and is counted.
      - Local yellows: scope Sector, flag YELLOW or DOUBLE YELLOW, closed by
        "CLEAR IN TRACK SECTOR n" for the same sector or a track-wide clear.
    A window still open at the end of the data is closed at session_end. It is
    counted as unclosed in the diagnostics only if no CHEQUERED flag was shown:
    a race can legitimately finish under a VSC (2024 Australia, Azerbaijan),
    with the TRACK CLEAR sent after the chequered flag.
    """
    windows: list[tuple[pd.Timestamp, pd.Timestamp]] = []
    neutral_ends: list[pd.Timestamp] = []
    typed: list[Neutralisation] = []
    neutral_since: pd.Timestamp | None = None
    neutral_kind = NEUTRAL_SC
    since_lap: int | None = None
    awaiting_restart = False
    restart_at: pd.Timestamp | None = None
    restart_lap: int | None = None
    orphan_endings = 0
    yellow_since: dict[int, pd.Timestamp] = {}
    chequered = False

    rc = race_control.sort_values("date", kind="stable")
    for when, category, raw_flag, raw_scope, raw_sector, raw_message, raw_lap in zip(
        rc["date"].tolist(),
        rc["category"].tolist(),
        rc["flag"].tolist(),
        rc["scope"].tolist(),
        rc["sector"].tolist(),
        rc["message"].tolist(),
        rc["lap_number"].tolist(),
        strict=True,
    ):
        date = pd.Timestamp(when)
        flag = raw_flag if isinstance(raw_flag, str) else None
        scope = raw_scope if isinstance(raw_scope, str) else None
        message = str(raw_message).upper()
        lap = None if pd.isna(raw_lap) else int(raw_lap)
        track_clear = scope == "Track" and flag in _TRACK_CLEAR_FLAGS
        sc_message = category == "SafetyCar"
        chequered = chequered or flag == "CHEQUERED"

        red = _is_red_flag(category, flag, message)
        if (sc_message and "DEPLOYED" in message) or red:
            kind = NEUTRAL_RED if red else _neutral_kind(message, flag)
            if neutral_since is None:
                neutral_since, neutral_kind, since_lap = date, kind, lap
            else:  # escalation within one period, e.g. VSC -> SC or SC -> red
                neutral_kind = _worse(neutral_kind, kind)
            if red:
                awaiting_restart = True
        elif category == "SessionStatus" and "STARTED" in message:
            if awaiting_restart and neutral_since is not None:
                windows.append((neutral_since, date))
                neutral_ends.append(date)
                typed.append(Neutralisation(neutral_kind, neutral_since, date, since_lap, lap))
                neutral_since = None
                restart_at, restart_lap = date, lap
            awaiting_restart = False
        elif sc_message and ("IN THIS LAP" in message or "ENDING" in message):
            if neutral_since is None:
                orphan_endings += 1
                recent = restart_at is not None and date - restart_at <= restart_link
                if recent and restart_at is not None:
                    neutral_since, since_lap = restart_at, restart_lap
                else:
                    neutral_since, since_lap = date, lap
                neutral_kind = _neutral_kind(message, flag)
                restart_at = restart_lap = None
        elif track_clear and neutral_since is not None and not awaiting_restart:
            windows.append((neutral_since, date))
            neutral_ends.append(date)
            typed.append(Neutralisation(neutral_kind, neutral_since, date, since_lap, lap))
            neutral_since = None
            restart_at = restart_lap = None

        if include_yellow:
            sector = None if pd.isna(raw_sector) else int(raw_sector)
            if scope == "Sector" and flag in _YELLOW_FLAGS and sector is not None:
                yellow_since.setdefault(sector, date)
            elif scope == "Sector" and flag == "CLEAR" and sector in yellow_since:
                windows.append((yellow_since.pop(sector), date))
            elif track_clear:
                windows.extend((start, date) for start in yellow_since.values())
                yellow_since.clear()

    diagnostics = {
        "track_status_windows": len(windows),
        "unclosed_neutralisations": int(neutral_since is not None and not chequered),
        "unclosed_yellows": 0 if chequered else len(yellow_since),
        "orphan_sc_endings": orphan_endings,
    }
    if neutral_since is not None:
        windows.append((neutral_since, session_end))
        typed.append(Neutralisation(neutral_kind, neutral_since, session_end, since_lap, None))
    windows.extend((start, session_end) for start in yellow_since.values())
    return windows, neutral_ends, diagnostics, typed


def _race_messages(
    laps: pd.DataFrame, race_control: pd.DataFrame, restart_link_laps: int
) -> tuple[pd.DataFrame, pd.Timestamp, pd.Timedelta]:
    """Race-control messages sent during the race, the session end, and the
    restart-link duration (track_status_restart_link_laps median laps)."""
    t0, t1 = _lap_times_window(laps)
    session_end = t1.max() if t1.notna().any() else race_control["date"].max()
    # Race start: the earlier of the first "SESSION STARTED" and the first lap
    # start, so a lap-1 Safety Car survives even if lap-1 start times are null.
    started = race_control.loc[
        (race_control["category"] == "SessionStatus")
        & race_control["message"].astype(str).str.upper().str.contains("STARTED"),
        "date",
    ]
    candidates = [ts.min() for ts in (t0, started) if ts.notna().any()]
    race_start = min(candidates) if candidates else race_control["date"].min()
    # Only messages during the race matter: pre-start and post-finish flags
    # can't affect a racing lap and would only add noise to the diagnostics.
    during = race_control[
        (race_control["date"] >= race_start) & (race_control["date"] <= session_end)
    ]
    median_lap = laps["lap_time_s"].median()
    lap_s = float(median_lap) if pd.notna(median_lap) else 120.0
    restart_link = pd.Timedelta(restart_link_laps * lap_s, unit="s")
    return during, session_end, restart_link


def neutralisations(
    laps: pd.DataFrame, race_control: pd.DataFrame, *, restart_link_laps: int
) -> list[Neutralisation]:
    """Typed SC / VSC / red-flag periods of one race.

    The same windows cleaning rule 3 removes (yellow flags excluded), with
    their kind and race-control lap numbers, for the Safety Car model and
    for classifying pit stops made under a neutralisation. `laps` is the
    race's laps table (raw or clean: it needs date_start and lap_time_s).
    """
    during, session_end, restart_link = _race_messages(laps, race_control, restart_link_laps)
    *_, typed = _track_status_windows(
        during, session_end, include_yellow=False, restart_link=restart_link
    )
    return typed


def lap_neutral_kind(
    laps: pd.DataFrame, periods: list[Neutralisation], *, end_pad_s: float
) -> pd.Series:
    """Per lap: the most severe neutralisation its time span overlaps, else None.

    Uses the same overlap test as cleaning rule 3 (a lap overlaps a window if
    it starts before the window ends, plus the pad, and ends after it
    starts). Laps without a start time or lap time can't be placed: None.
    """
    t0, t1 = _lap_times_window(laps)
    pad = pd.Timedelta(end_pad_s, unit="s")
    out = pd.Series([None] * len(laps), index=laps.index, dtype=object)
    level = pd.Series(0, index=laps.index)
    for period in periods:
        hit = ((t0 < period.end + pad) & (t1 > period.start)).fillna(False).astype(bool)
        severity = NEUTRAL_SEVERITY[period.kind]
        worse = hit & (level < severity)
        out[worse] = period.kind
        level[worse] = severity
    return out


def _flag_track_status(
    laps: pd.DataFrame,
    race_control: pd.DataFrame,
    *,
    include_yellow: bool,
    end_pad_s: float,
    laps_after: int,
    restart_link_laps: int,
) -> tuple[pd.Series, dict[str, int]]:
    """Rule 3: laps overlapping any SC / VSC / red-flag / yellow window, plus
    each driver's first `laps_after` laps starting after a neutralisation
    ends, plus the lap in which a standing or rolling restart begins.

    Why the lap after? It is a restart: tyres have cooled behind the Safety
    Car and the field is bunched, so it is slower than a normal lap even
    though the track is green (2024 Saudi Arabia: the leader's restart lap,
    95.0 s, was 1.4-1.9 s slower than each of his next three laps).

    Why the restart-start lap too? After a red flag the field may do a
    formation lap first, so the "lap after" is the formation lap and the
    standing start comes one lap later: at 2026 Monaco that lap took
    143-167 s against a 78 s median and was otherwise left clean.
    """
    t0, t1 = _lap_times_window(laps)
    during, session_end, restart_link = _race_messages(laps, race_control, restart_link_laps)
    windows, neutral_ends, diagnostics, _ = _track_status_windows(
        during, session_end, include_yellow=include_yellow, restart_link=restart_link
    )
    pad = pd.Timedelta(end_pad_s, unit="s")
    mask = pd.Series(False, index=laps.index)
    for start, end in windows:
        mask |= (t0 < end + pad) & (t1 > start)
    starts = pd.DataFrame({"driver": laps["driver_number"], "t0": t0})
    if laps_after:
        for end in neutral_ends:
            after = starts[starts["t0"] >= end + pad].sort_values("t0", kind="stable")
            mask.loc[after.groupby("driver").head(laps_after).index] = True
    restart_msgs = during.loc[
        during["message"].astype(str).str.strip().str.upper().isin(_RESTART_MESSAGES), "date"
    ]
    for when in restart_msgs:
        mask |= _restart_lap(starts, t0, t1, pd.Timestamp(when))
    return mask.fillna(False).astype(bool), diagnostics


def _restart_lap(
    starts: pd.DataFrame, t0: pd.Series, t1: pd.Series, when: pd.Timestamp
) -> pd.Series:
    """Each driver's lap in progress at `when`, or (if none, e.g. a car still
    in the pit lane) the first lap they start after it."""
    inside = ((t0 <= when) & (t1 > when)).fillna(False).astype(bool)
    hit = inside.copy()
    without = set(starts["driver"]) - set(starts.loc[inside, "driver"])
    later = starts[starts["driver"].isin(without) & (starts["t0"] > when)]
    first = later.sort_values("t0", kind="stable").groupby("driver").head(1).index
    hit.loc[first] = True
    return hit


def _flag_deleted(
    laps: pd.DataFrame, race_control: pd.DataFrame, tolerance_s: float
) -> tuple[pd.Series, int]:
    """Rule 4a: laps deleted by the stewards.

    Messages look like "CAR 4 (NOR) TIME 1:37.787 DELETED - TRACK LIMITS AT
    TURN 15 LAP 3 18:08:35", or "... (NEXT LAP)" with no lap number. The
    deleted time is matched to the driver's lap with that lap time, which
    handles both forms. One lap is flagged per message: if several laps have
    the same time (to the millisecond), the stated "LAP n" wins, otherwise
    the latest lap that ended before the message. With no time match the
    stated lap is the fallback; otherwise the message counts as unmatched.
    """
    _, t1 = _lap_times_window(laps)
    lap_numbers: dict[Any, int] = laps["lap_number"].to_dict()
    mask = pd.Series(False, index=laps.index)
    unmatched = 0
    for when, message in zip(race_control["date"], race_control["message"], strict=True):
        m = _DELETED_RE.match(str(message))
        if not m:
            continue
        car = int(m.group(1))
        seconds = int(m.group(2) or 0) * 60 + float(m.group(3))
        lap_match = _LAP_RE.search(str(message))
        stated_lap = int(lap_match.group(1)) if lap_match else None
        driver_laps = laps["driver_number"] == car
        candidates = list(
            laps.index[driver_laps & ((laps["lap_time_s"] - seconds).abs() <= tolerance_s)]
        )
        if len(candidates) > 1:
            stated = [i for i in candidates if laps.at[i, "lap_number"] == stated_lap]
            before = [i for i in candidates if t1.at[i] <= when]
            pool = stated or before or candidates
            candidates = [max(pool, key=lap_numbers.__getitem__)]
        if not candidates and stated_lap is not None:
            candidates = list(laps.index[driver_laps & (laps["lap_number"] == stated_lap)])
        if candidates:
            mask.loc[candidates] = True
        else:
            unmatched += 1
    return mask, unmatched


def _flag_missing_data(laps: pd.DataFrame, no_gap_data: pd.Series) -> pd.Series:
    """Rule 4b: no lap time, no start time, no known compound, or no gap data.

    Why no gap data? Without any interval sample we can't tell whether the car
    was in clean air, so the lap can't be trusted as representative pace.
    Treating it as clean air would let an outage in the gap feed slip traffic
    laps into the fit.
    """
    return (
        laps["lap_time_s"].isna()
        | laps["date_start"].isna()
        | laps["compound"].isna()
        | no_gap_data
    )


def _flag_traffic(
    laps: pd.DataFrame, intervals: pd.DataFrame, threshold_s: float
) -> tuple[pd.Series, pd.Series]:
    """Rule 5: mean gap to the car ahead during the lap is below threshold_s.

    Each interval sample is one of:
      - a positive number: the gap to the car ahead, used in the mean;
      - 0 or less, or "+N LAP(S)": a known "no car close ahead" (OpenF1
        reports the race leader's interval as 0.0, observed in 2024 Bahrain
        and Saudi Arabia; "+1 LAP" means the car ahead is a lap up the road);
      - null: unknown.
    A lap is traffic if the mean of its positive gaps is below threshold_s.

    Returns (traffic, no_gap_data). no_gap_data marks laps whose time window
    holds no known sample at all (none, or only nulls); those laps go to
    flag_missing_data instead of silently counting as clean air.

    Implementation: per driver, cumulative sums over the time-sorted samples
    give each lap's sample counts and sum, located with searchsorted.
    """
    t0, t1 = _lap_times_window(laps)
    text = intervals["interval"]
    gap = pd.to_numeric(text, errors="coerce")
    known_sample = (gap.notna() | text.astype(str).str.startswith("+")).to_numpy()
    mask = np.zeros(len(laps), dtype=bool)
    no_gap = np.zeros(len(laps), dtype=bool)
    positions = pd.Series(np.arange(len(laps)), index=laps.index)

    for driver, lap_idx in laps.groupby("driver_number").groups.items():
        sel = intervals["driver_number"] == driver
        order = np.argsort(intervals.loc[sel, "date"].to_numpy(), kind="stable")
        times = intervals.loc[sel, "date"].to_numpy()[order]
        values = gap[sel].to_numpy(dtype=float)[order]
        values[~(values > 0)] = np.nan  # leader (0.0), null, "+1 LAP": no gap to average
        valid = ~np.isnan(values)
        csum = np.concatenate([[0.0], np.cumsum(np.where(valid, values, 0.0))])
        ccount = np.concatenate([[0], np.cumsum(valid)])
        cknown = np.concatenate([[0], np.cumsum(known_sample[sel.to_numpy()][order])])

        starts, ends = t0.loc[lap_idx], t1.loc[lap_idx]
        known = (starts.notna() & ends.notna()).to_numpy()
        if not known.any():
            continue
        i0 = np.searchsorted(times, starts.to_numpy()[known], side="left")
        i1 = np.searchsorted(times, ends.to_numpy()[known], side="left")
        n_valid = ccount[i1] - ccount[i0]
        mean_gap = np.divide(
            csum[i1] - csum[i0], n_valid, out=np.full(len(i0), np.inf), where=n_valid > 0
        )
        rows = positions.loc[lap_idx].to_numpy()[known]
        mask[rows] = mean_gap < threshold_s
        no_gap[rows] = (cknown[i1] - cknown[i0]) == 0

    return pd.Series(mask, index=laps.index), pd.Series(no_gap, index=laps.index)


def _flag_non_dry(
    laps: pd.DataFrame, weather: pd.DataFrame, rain_min_samples: int
) -> tuple[pd.Series, bool, int]:
    """Rule 6: flag the whole race if it was not fully dry.

    Wet if any lap is on INTER/WET tyres, or rainfall was recorded in at
    least `rain_min_samples` weather samples (one per minute) during the race.

    Why a minimum? The weather feed has isolated blips: 2024 Spain had a
    single rainfall sample (1 of the 90 taken during the race, track at
    38.7 C) and nobody fitted intermediates. Real wet races (Canada, Britain, São Paulo 2024)
    had wet tyres in use, so they are caught either way.

    Raises CleaningError if no weather sample falls inside the race: without
    one, "no rain recorded" would really mean "nothing recorded".

    Returns (mask, any_wet_compound, rain_samples_during_race).
    """
    wet_compound = bool(laps["compound"].isin(WET_COMPOUNDS).any())
    t0, t1 = _lap_times_window(laps)
    if not t0.notna().any():
        msg = "no lap start times, so the race window for the weather check is unknown"
        raise CleaningError(msg)
    start, end = t0.min(), t1.max() if t1.notna().any() else t0.max()
    during = weather[(weather["date"] >= start) & (weather["date"] <= end)]
    if during.empty:
        msg = "no weather samples during the race; cannot confirm it was dry"
        raise CleaningError(msg)
    rain_samples = int(during["rainfall"].sum())
    wet = wet_compound or rain_samples >= rain_min_samples
    return pd.Series(wet, index=laps.index), wet_compound, rain_samples


def _neighbour_median(values: np.ndarray, window: int) -> np.ndarray:
    """Median of each element's neighbours within window // 2 positions, excluding itself."""
    half = window // 2
    padded = np.concatenate([np.full(half, np.nan), values, np.full(half, np.nan)])
    windows = np.lib.stride_tricks.sliding_window_view(padded, 2 * half + 1).copy()
    windows[:, half] = np.nan
    return np.asarray(np.nanmedian(windows, axis=1))


def _flag_outliers(
    laps: pd.DataFrame,
    already_removed: pd.Series,
    *,
    k: float,
    window: int,
    min_laps: int,
) -> tuple[pd.Series, int]:
    """Rule 7: robust *slow* outliers per driver-stint.

    For each driver-stint, using only laps no earlier rule removed:
      reference = median of the lap's neighbours (window // 2 laps on each
                  side, the lap itself excluded)
      residual  = lap time − reference
      σ̂ = 1.4826 × median(|residual − median(residual)|)
      outlier if residual − median(residual) > k × σ̂   (slower laps only)

    Why only slow laps? What spoils a lap (a lock-up, a trip over a kerb, a
    missed apex) makes it slower. A lap faster than its neighbours is real
    pace: on 2024 data many "fast outliers" were the first flying lap on
    fresh tyres, exactly what the warm-up and degradation terms need.

    Why a rolling median and not one median for the whole stint? Lap times
    rise through a stint as the tyres wear. A single stint median sits in the
    middle, so the slow late laps (and any cliff) would look like outliers and
    be removed, biasing the degradation estimate low. A short rolling median
    follows that trend and only flags laps that jump away from their
    neighbours.

    Why exclude the lap from its own reference? If it is included, the lap is
    often its own median, so many residuals are exactly zero and σ̂ is badly
    underestimated: on pure noise about 1 lap in 10 was flagged. With the lap
    excluded, the residual is a fair comparison with its neighbours.

    Why only laps not already removed? An in-lap or Safety Car lap would
    inflate the spread estimate and hide real outliers.

    Returns (mask, stints_skipped): stints shorter than min_laps, or with zero
    spread, are not checked and are counted.
    """
    mask = pd.Series(False, index=laps.index)
    candidates = laps[~already_removed & laps["lap_time_s"].notna() & laps["stint"].notna()]
    skipped = 0
    for _, group in candidates.groupby(["driver_number", "stint"], sort=False):
        if len(group) < min_laps:
            skipped += 1
            continue
        times = group.sort_values("lap_number")["lap_time_s"]
        residual = times - _neighbour_median(times.to_numpy(dtype=float), window)
        centred = residual - residual.median()
        sigma = float(centred.abs().median()) * MAD_TO_SIGMA
        if not sigma > 0:
            skipped += 1
            continue
        mask.loc[centred.index[centred > k * sigma]] = True
    return mask, skipped


# ---------------------------------------------------------------------------
# Apply all rules to one race
# ---------------------------------------------------------------------------


def apply_cleaning_rules(
    data: RoundData, cfg: Settings, log: structlog.BoundLogger
) -> tuple[pd.DataFrame, CleaningReport]:
    """Apply every cleaning rule to one race.

    Returns:
        (laps, report): laps has the raw columns plus stint, compound, one
        column per flag, race_excluded and is_clean. No rows are dropped.

    Raises:
        CleaningError: the raw tables are inconsistent (e.g. overlapping stints)
            or the laps table is empty.
    """
    # RoundData guarantees a non-empty, single-race laps table.
    laps = data.laps.sort_values(["driver_number", "lap_number"], ignore_index=True)
    laps = _attach_stints(laps, data.stints)
    season, round_num = data.season, data.round_num
    race_name = str(laps["race_name"].iloc[0])

    inlap, outlap, pit_mismatches = _flag_in_out(laps, data.pits)
    track_status, ts_diag = _flag_track_status(
        laps,
        data.race_control,
        include_yellow=cfg.track_status_include_yellow,
        end_pad_s=cfg.track_status_end_pad_s,
        laps_after=cfg.track_status_laps_after,
        restart_link_laps=cfg.track_status_restart_link_laps,
    )
    deleted, deleted_unmatched = _flag_deleted(
        laps, data.race_control, cfg.deleted_lap_time_tolerance_s
    )
    traffic, no_gap_data = _flag_traffic(laps, data.intervals, cfg.traffic_gap_threshold_s)
    non_dry, wet_compound, rain_samples = _flag_non_dry(laps, data.weather, cfg.rain_min_samples)

    flags: dict[str, pd.Series] = {
        "flag_inlap": inlap,
        "flag_outlap": outlap,
        "flag_lap1": laps["lap_number"] == 1,
        "flag_track_status": track_status,
        "flag_deleted": deleted,
        "flag_missing_data": _flag_missing_data(laps, no_gap_data),
        "flag_traffic": traffic,
        "flag_non_dry": non_dry,
    }
    already_removed = pd.concat(flags, axis=1).any(axis=1)
    flags["flag_outlier"], outlier_skipped = _flag_outliers(
        laps,
        already_removed,
        k=cfg.outlier_mad_k,
        window=cfg.outlier_rolling_window_laps,
        min_laps=cfg.outlier_min_laps,
    )
    for name in FLAG_COLUMNS:
        laps[name] = flags[name].to_numpy(dtype=bool)

    flag_matrix = laps[list(FLAG_COLUMNS)].to_numpy()
    removed = flag_matrix.any(axis=1)
    disrupted = laps[list(DISRUPTION_FLAGS)].to_numpy().any(axis=1)
    first_rule = np.where(removed, flag_matrix.argmax(axis=1), -1)
    report = CleaningReport(
        season=season,
        round_num=round_num,
        race_name=race_name,
        total_laps=len(laps),
        removed_counts={n: int(flag_matrix[:, i].sum()) for i, n in enumerate(FLAG_COLUMNS)},
        first_rule_counts={n: int((first_rule == i).sum()) for i, n in enumerate(FLAG_COLUMNS)},
        total_removed=int(removed.sum()),
        disruption_removed=int(disrupted.sum()),
        exclusion_threshold=cfg.max_lap_removal_fraction,
        diagnostics={
            "pit_record_mismatches": pit_mismatches,
            "deleted_messages_unmatched": deleted_unmatched,
            "laps_without_gap_data": int(no_gap_data.sum()),
            "outlier_stints_skipped": outlier_skipped,
            "wet_compound_used": int(wet_compound),
            "rain_samples_during_race": rain_samples,
            **ts_diag,
        },
        warn_min_counts={
            "laps_without_gap_data": max(1, math.ceil(cfg.gap_data_warn_fraction * len(laps)))
        },
    )
    laps["race_excluded"] = report.race_excluded
    laps["is_clean"] = ~removed & ~laps["race_excluded"]

    log.info("cleaning_report", **report.to_dict())
    if report.race_excluded:
        log.warning(
            "race_excluded",
            round=round_num,
            race=race_name,
            disruption_pct=round(report.disruption_pct, 4),
        )
    for key, count in report.data_quality_warnings().items():
        log.warning("cleaning_data_quality", round=round_num, issue=key, count=count)
    return laps, report


# ---------------------------------------------------------------------------
# Season-level orchestrator
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class CleanResult:
    """Outcome of clean_season.

    reports:      one per cleaned round.
    failed:       rounds that were ingested but could not be cleaned (reason).
    not_ingested: manifest rounds whose ingest status is not ok (status: reason);
                  they have no raw data to clean.
    older_data:   ok rounds whose latest re-ingest failed, so they were cleaned
                  from the previous files (the recorded error).
    """

    reports: tuple[CleaningReport, ...]
    failed: Mapping[int, str]
    not_ingested: Mapping[int, str] = field(default_factory=dict)
    older_data: Mapping[int, str] = field(default_factory=dict)


def clean_season(season: int, cfg: Settings, log: structlog.BoundLogger) -> CleanResult:
    """Clean every successfully ingested round of a season.

    Reads the raw manifest and cleans only rounds whose ingest status is ok.
    Writes data/clean/{season}/r{NN}/laps.parquet per round and
    data/clean/{season}/cleaning_report.json. Clean files for rounds that are
    no longer cleanable are deleted, so stale data can't reach model fitting.
    The report contains no timestamps, so re-runs produce identical bytes.

    Raises:
        CleaningError: no manifest, an unreadable manifest, or no ok rounds.
    """
    if not manifest_path(cfg.data_dir, season).exists():
        msg = f"no raw manifest for {season}; run `tyresim ingest --season {season}` first"
        raise CleaningError(msg)
    try:
        manifest = Manifest.load(cfg.data_dir, season)
    except IngestError as exc:
        raise CleaningError(str(exc)) from exc
    ok_rounds = manifest.ok_rounds()
    if not ok_rounds:
        msg = f"no successfully ingested rounds for {season}"
        raise CleaningError(msg)

    reports: list[CleaningReport] = []
    failed: dict[int, str] = {}
    for round_num in ok_rounds:
        out_path = clean_laps_path(cfg.data_dir, season, round_num)
        log.info("cleaning_round", season=season, round=round_num)
        try:
            data = RoundData.load(cfg.data_dir, season, round_num)
            flagged, report = apply_cleaning_rules(data, cfg, log)
            validated = validate_clean_laps(flagged)
        except pandera.errors.SchemaErrors as exc:
            cases = exc.failure_cases
            checks = sorted(
                {f"{c}:{k}" for c, k in zip(cases["column"], cases["check"], strict=False)}
            )
            failed[round_num] = f"schema validation failed ({len(cases)} cases): {checks[:5]}"
        except (CleaningError, OSError, pa.ArrowException) as exc:
            # Data problems only: inconsistent tables, a missing or corrupt
            # parquet. Anything else is a bug and propagates with its traceback.
            failed[round_num] = f"{type(exc).__name__}: {exc}"
        else:
            write_parquet(validated, out_path)
            reports.append(report)
            continue
        log.error("clean_round_failed", season=season, round=round_num, reason=failed[round_num])
        out_path.unlink(missing_ok=True)

    cleaned = {r.round_num for r in reports}
    for stale in sorted(clean_season_dir(cfg.data_dir, season).glob("r??/laps.parquet")):
        if int(stale.parent.name[1:]) not in cleaned:
            log.warning("removing_stale_clean_file", path=str(stale))
            stale.unlink()

    summary = {
        "season": season,
        "config_hash": cfg.config_hash(),
        "raw_manifest_content_hash": manifest.content_hash,
        "rounds": [r.to_dict() for r in reports],
        "failed_rounds": {str(k): v for k, v in sorted(failed.items())},
    }
    write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n",
        cleaning_report_path(cfg.data_dir, season),
    )
    not_ingested = {r.round: f"{r.status}: {r.reason}" for r in manifest.rounds if r.status != "ok"}
    older_data = {
        r.round: r.last_error for r in manifest.rounds if r.status == "ok" and r.last_error
    }
    return CleanResult(
        reports=tuple(reports),
        failed=MappingProxyType(failed),
        not_ingested=MappingProxyType(not_ingested),
        older_data=MappingProxyType(older_data),
    )
