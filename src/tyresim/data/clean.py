"""
Lap-cleaning rules for the tyresim pipeline (PROJECT_SPEC §5).

Each rule adds a boolean flag column to the laps DataFrame — rows are NEVER
dropped, so downstream code can study the removed laps (e.g. in-laps are
needed for pit-loss estimation in Phase 3).

The 8 rules are applied in order. `is_clean` is True iff all flags are False.

Rule summary:
  1. flag_inlap       — lap where the driver pits at the end (from pitstop lap number)
  2. flag_outlap      — lap immediately after a pit stop (pitstop lap + 1)
  3. flag_lap1        — the standing-start lap (lap_number == 1)
  4. flag_sc_heuristic— heuristic Safety Car / VSC detection (see docstring below)
  5. flag_deleted     — set False always; track-limits deletions unavailable from OpenF1
  6. flag_traffic     — best-effort: laps where the driver's time is unusually close
                        to the lap ahead (approximated without gap telemetry)
  7. flag_non_dry     — compound is INTER or WET, or most laps in the round are wet
  8. flag_outlier     — per driver-stint, laps beyond k × MAD from the rolling median
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

if TYPE_CHECKING:
    import structlog

    from tyresim.config import Settings
from tyresim.data.io import (
    clean_laps_path,
    raw_compounds_path,
    raw_laps_path,
    raw_pitstops_path,
    read_parquet,
    write_parquet,
)
from tyresim.data.schemas import validate_clean_laps

WET_COMPOUNDS = {"INTER", "WET"}
_FLAG_COLS = [
    "flag_inlap",
    "flag_outlap",
    "flag_lap1",
    "flag_sc_heuristic",
    "flag_deleted",
    "flag_traffic",
    "flag_non_dry",
    "flag_outlier",
]


# ---------------------------------------------------------------------------
# Cleaning report
# ---------------------------------------------------------------------------


@dataclass
class CleaningReport:
    season: int
    round_num: int
    race_name: str
    total_laps: int
    removed_counts: dict[str, int]
    removed_pcts: dict[str, float]
    total_removed_pct: float
    flagged_exclude: bool  # True if total_removed_pct > max_lap_removal_fraction

    def summary_line(self) -> str:
        exc = "⚠ EXCLUDED" if self.flagged_exclude else "ok"
        pct = f"{self.total_removed_pct:.1%}"
        per_rule = " | ".join(
            f"{k.replace('flag_', '')}={v}" for k, v in self.removed_counts.items() if v > 0
        )
        return (
            f"[{self.season} R{self.round_num:02d}] {self.race_name[:25]:<25}"
            f"  total={self.total_laps}  removed={pct}  [{per_rule}]  {exc}"
        )


# ---------------------------------------------------------------------------
# Individual rules
# ---------------------------------------------------------------------------


def _flag_in_out_laps(laps: pd.DataFrame, pitstops: pd.DataFrame) -> pd.DataFrame:
    """Rules 1 + 2: flag in-laps and out-laps using pitstop lap numbers."""
    laps = laps.copy()
    laps["flag_inlap"] = False
    laps["flag_outlap"] = False

    if pitstops.empty:
        return laps

    # Normalise driver identifier — pitstops may carry driver_number (int) or driver_id (str)
    join_col = "driver_number" if "driver_number" in pitstops.columns else "driver_id"

    pit_laps: set[tuple[object, int]] = set()
    for _, row in pitstops.iterrows():
        key = (row[join_col], int(row["lap"]))
        pit_laps.add(key)

    if join_col in laps.columns:
        lap_key = laps[[join_col, "lap_number"]].apply(
            lambda r: (r[join_col], int(r["lap_number"])), axis=1
        )
        laps["flag_inlap"] = lap_key.isin(pit_laps)
        # Out-lap: the lap immediately after each pitstop
        out_laps: set[tuple[object, int]] = {(d, lap + 1) for d, lap in pit_laps}
        laps["flag_outlap"] = lap_key.isin(out_laps)

    return laps


def _flag_lap1(laps: pd.DataFrame) -> pd.DataFrame:
    laps = laps.copy()
    laps["flag_lap1"] = laps["lap_number"] == 1
    return laps


def _flag_sc_heuristic(laps: pd.DataFrame, threshold: float) -> pd.DataFrame:
    """
    Rule 4: Safety Car / VSC heuristic.

    For each lap number, compute the median lap time across all drivers.
    Then compute a 5-lap rolling median of that per-lap median series.
    Flag all laps on a given lap number where the per-lap median exceeds
    the rolling reference by more than `threshold` (e.g. 0.20 = 20%).

    Why: Under a Safety Car, all drivers slow to roughly the same pace,
    so the cross-driver median spikes above the typical race pace. Using
    the median (not mean) makes this robust to outliers and driver variation.
    The rolling window smooths transient fast/slow laps at circuit type extremes.
    """
    laps = laps.copy()
    per_lap_median = laps.groupby("lap_number")["lap_time_s"].median()
    rolling_ref = per_lap_median.rolling(window=5, min_periods=1, center=True).median()
    sc_laps = per_lap_median[per_lap_median > rolling_ref * (1 + threshold)].index
    laps["flag_sc_heuristic"] = laps["lap_number"].isin(sc_laps)
    return laps


def _flag_deleted(laps: pd.DataFrame) -> pd.DataFrame:
    """Rule 5: track-limits deletions — not available; set to False."""
    laps = laps.copy()
    laps["flag_deleted"] = False
    return laps


def _flag_traffic(laps: pd.DataFrame, threshold_s: float) -> pd.DataFrame:
    """
    Rule 6: best-effort traffic detection.

    Without gap telemetry we approximate: on each lap, sort drivers by
    lap time (proxy for proximity). Flag the driver whose lap time is
    within `threshold_s` of the driver immediately ahead of them in the
    sorted order. This is a rough heuristic; it will produce false
    positives for tight racing and false negatives for lapped traffic.

    Documented limitation: flagged_traffic is marked 'best-effort' in
    docs/data_dictionary.md. Phase 2 may improve this with position data
    from Jolpica.
    """
    laps = laps.copy()
    flags = pd.Series(False, index=laps.index)

    for _lap_num, group in laps.groupby("lap_number"):
        sorted_times = group["lap_time_s"].sort_values()
        if len(sorted_times) < 2:  # noqa: PLR2004
            continue
        diffs = sorted_times.diff().abs()
        # Flag the slower car in any pair that's within threshold
        close_pairs = diffs[diffs <= threshold_s].index
        flags.loc[close_pairs] = True

    laps["flag_traffic"] = flags
    return laps


def _flag_non_dry(laps: pd.DataFrame, compounds: pd.DataFrame, round_num: int) -> pd.DataFrame:
    """
    Rule 7: flag laps on wet/intermediate compounds.

    Uses the compounds table (from OpenF1 stints) to determine compound per lap.
    If compounds are unavailable, falls back to False (no flags set).
    If more than half the laps in the round are on wet compounds, flag everything
    in the round as non-dry (the whole session is likely wet).
    """
    laps = laps.copy()
    laps["flag_non_dry"] = False

    if compounds.empty:
        return laps

    round_compounds = compounds[compounds["round"] == round_num]
    if round_compounds.empty:
        return laps

    # Build (driver_number, lap_number) → compound map from stint ranges
    compound_map: dict[tuple[int, int], str] = {}
    for _, row in round_compounds.iterrows():
        for lap in range(int(row["lap_start"]), int(row["lap_end"]) + 1):
            compound_map[(int(row["driver_number"]), lap)] = str(row["compound"]).upper()

    def get_compound(r: pd.Series) -> str:
        return compound_map.get((int(r["driver_number"]), int(r["lap_number"])), "UNKNOWN")

    if "driver_number" in laps.columns:
        lap_compounds = laps.apply(get_compound, axis=1)
        wet_flags = lap_compounds.isin(WET_COMPOUNDS)

        # If majority of laps are wet, flag the entire round
        if wet_flags.sum() > len(laps) / 2:
            laps["flag_non_dry"] = True
        else:
            laps["flag_non_dry"] = wet_flags

    return laps


def _flag_outliers(laps: pd.DataFrame, k: float) -> pd.DataFrame:
    """
    Rule 8: per driver-stint robust outlier removal using MAD.

    Within each (driver, stint) group, compute the rolling median and
    median absolute deviation (MAD). Flag laps where the residual from
    the median exceeds k × MAD.

    Block-based (driver-stint) rather than by driver alone, because a
    driver's pace changes substantially between stints (new tyres).
    """
    laps = laps.copy()
    laps["flag_outlier"] = False

    if "stint" not in laps.columns:
        # Derive stint from pitstop data if available; otherwise use a simple stint counter
        laps = _add_stint_column(laps)

    group_cols = ["driver_number"] if "driver_number" in laps.columns else ["driver_id"]
    group_cols.append("stint")

    for _, group in laps.groupby(group_cols, observed=True):
        if len(group) < 3:  # noqa: PLR2004
            continue
        times = group["lap_time_s"]
        med = times.median()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            mad = float(np.median(np.abs(times - med)))
        if mad == 0:
            continue
        outlier_mask = (times - med).abs() > k * mad
        laps.loc[group.index[outlier_mask], "flag_outlier"] = True

    return laps


def _add_stint_column(laps: pd.DataFrame) -> pd.DataFrame:
    """
    Derive a stint number from `is_pit_out_lap` if the column exists,
    or from monotone lap ordering otherwise.

    Stint increments each time is_pit_out_lap is True (meaning the driver
    just came out of the pits on this lap).
    """
    laps = laps.copy()
    laps["stint"] = 1

    if "is_pit_out_lap" not in laps.columns:
        return laps

    driver_col = "driver_number" if "driver_number" in laps.columns else "driver_id"
    for _driver, grp in laps.groupby(driver_col, observed=True):
        sorted_grp = grp.sort_values("lap_number")
        stint = 1
        stint_vals: list[int] = []
        for pit_out in sorted_grp["is_pit_out_lap"]:
            if pit_out and stint_vals:  # don't increment on the very first lap
                stint += 1
            stint_vals.append(stint)
        laps.loc[sorted_grp.index, "stint"] = stint_vals

    return laps


# ---------------------------------------------------------------------------
# Top-level apply function
# ---------------------------------------------------------------------------


def apply_cleaning_rules(
    laps: pd.DataFrame,
    pitstops: pd.DataFrame,
    compounds: pd.DataFrame,
    cfg: Settings,
    log: structlog.BoundLogger,
) -> tuple[pd.DataFrame, CleaningReport]:
    """
    Apply all 8 cleaning rules to a single race's laps.

    Returns:
        (flagged_laps, report) — flagged_laps has 8 flag columns + is_clean.
        All rows are retained; use laps[laps.is_clean] for model fitting.
    """
    round_num = int(laps["round"].iloc[0])
    race_name = str(laps["race_name"].iloc[0])

    laps = _flag_in_out_laps(laps, pitstops)
    laps = _flag_lap1(laps)
    laps = _flag_sc_heuristic(laps, cfg.sc_lap_time_pct_threshold)
    laps = _flag_deleted(laps)
    laps = _flag_traffic(laps, cfg.traffic_gap_threshold_s)
    laps = _flag_non_dry(laps, compounds, round_num)
    laps = _flag_outliers(laps, cfg.outlier_mad_k)

    laps["is_clean"] = ~laps[_FLAG_COLS].any(axis=1)

    # Build report
    removed_counts = {col: int(laps[col].sum()) for col in _FLAG_COLS}
    total = len(laps)
    total_removed = int((~laps["is_clean"]).sum())
    total_pct = total_removed / total if total > 0 else 0.0
    removed_pcts = {k: v / total for k, v in removed_counts.items()}

    report = CleaningReport(
        season=int(laps["season"].iloc[0]),
        round_num=round_num,
        race_name=race_name,
        total_laps=total,
        removed_counts=removed_counts,
        removed_pcts=removed_pcts,
        total_removed_pct=total_pct,
        flagged_exclude=total_pct > cfg.max_lap_removal_fraction,
    )

    if report.flagged_exclude:
        log.warning(
            "race_flagged_too_many_removed",
            round=round_num,
            race=race_name,
            removed_pct=f"{total_pct:.1%}",
        )

    return laps, report


# ---------------------------------------------------------------------------
# Season-level orchestrator
# ---------------------------------------------------------------------------


def clean_season(
    season: int,
    cfg: Settings,
    log: structlog.BoundLogger,
) -> list[CleaningReport]:
    """
    Apply cleaning rules to all ingested rounds for a season.

    Reads raw parquet files, applies rules, writes clean parquet files,
    returns one CleaningReport per round.
    """
    raw_base = cfg.data_dir / "raw" / str(season)
    if not raw_base.exists():
        log.error("raw_data_not_found", season=season, path=str(raw_base))
        return []

    # Load season-level compounds (one consolidated file)
    comp_path = raw_compounds_path(cfg.data_dir, season)
    compounds = read_parquet(comp_path) if comp_path.exists() else pd.DataFrame()

    reports: list[CleaningReport] = []
    round_dirs = sorted(raw_base.glob("r??"))

    for round_dir in round_dirs:
        round_num = int(round_dir.name[1:])
        laps_path = raw_laps_path(cfg.data_dir, season, round_num)
        pits_path = raw_pitstops_path(cfg.data_dir, season, round_num)

        if not laps_path.exists():
            log.warning("laps_file_missing", season=season, round=round_num)
            continue

        laps = read_parquet(laps_path)
        pitstops = read_parquet(pits_path) if pits_path.exists() else pd.DataFrame()

        log.info("cleaning_round", season=season, round=round_num)
        flagged, report = apply_cleaning_rules(laps, pitstops, compounds, cfg, log)

        try:
            validated = validate_clean_laps(flagged)
        except Exception as exc:  # noqa: BLE001
            log.warning("clean_schema_warning", season=season, round=round_num, error=str(exc))
            validated = flagged

        out_path = clean_laps_path(cfg.data_dir, season, round_num)
        write_parquet(validated, out_path)
        n_clean = int(flagged["is_clean"].sum())
        log.info("clean_written", season=season, round=round_num, is_clean=n_clean)

        reports.append(report)

    return reports
