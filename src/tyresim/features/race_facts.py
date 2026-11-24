"""
Race facts: what happened at a race, in the form the strategy models need.

One RaceFacts per ingested race (wet races included), built from the clean
laps and the raw stints and race-control tables only (no fitted model):

  - the race distance and whether the race was dry;
  - every driver's real tyre strategy, and the **baseline**: the plan most
    finishers actually ran. The optimiser reports how often each
    recommended plan beats it ("P(beats baseline)"), and the Phase 4
    backtest compares recommendations with these real strategies;
  - the longest stint the optimiser may plan on each compound (see
    stint_cap);
  - the Safety Car / VSC / red-flag periods, the green laps at risk of one
    (exposure), and how much slower laps under each kind were. The Safety
    Car model pools these across races and seasons.

Why a separate artifact: the Streamlit app and the backtest must never read
the data layer, so everything the simulator needs about a race is saved
next to the fitted models.
"""

from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

from tyresim.data.clean import (
    NEUTRAL_RED,
    NEUTRAL_SC,
    NEUTRAL_VSC,
    Neutralisation,
    lap_neutral_kind,
    neutralisations,
)
from tyresim.data.schemas import DRY_COMPOUNDS

if TYPE_CHECKING:
    from tyresim.config import Settings

RACE_FACTS_VERSION = "race-facts-1"


class RaceFactsError(ValueError):
    """The race's tables can't be turned into race facts."""


@dataclass(frozen=True)
class RealStint:
    """One stint as run: compound (None if unknown), first and last lap."""

    compound: str | None
    lap_start: int
    lap_end: int
    tyre_age_at_start: int  # laps already on the set (0 for a new set)

    @property
    def laps(self) -> int:
        return self.lap_end - self.lap_start + 1

    @property
    def tyre_life(self) -> int:
        """Laps on the set when the stint ended."""
        return self.tyre_age_at_start + self.laps


@dataclass(frozen=True)
class RealStrategy:
    """One driver's race: stints in order, laps completed, finisher or not."""

    driver_number: int
    stints: tuple[RealStint, ...]
    laps_completed: int
    finisher: bool

    @property
    def compounds(self) -> tuple[str | None, ...]:
        return tuple(s.compound for s in self.stints)

    @property
    def pit_laps(self) -> tuple[int, ...]:
        """In-laps: the last lap of every stint but the final one."""
        return tuple(s.lap_end for s in self.stints[:-1])

    @property
    def all_dry(self) -> bool:
        return all(c in DRY_COMPOUNDS for c in self.compounds)


@dataclass(frozen=True)
class Baseline:
    """The most common real plan among finishers, with median pit laps."""

    compounds: tuple[str, ...]
    pit_laps: tuple[int, ...]
    n_drivers: int  # finishers who ran this compound sequence
    n_finishers: int  # finishers with an all-dry strategy (the denominator)


@dataclass(frozen=True)
class ScEvent:
    """A Safety Car / VSC / red-flag period in leader laps (inclusive)."""

    kind: str
    start_lap: int
    end_lap: int

    @property
    def laps(self) -> int:
        return self.end_lap - self.start_lap + 1


@dataclass(frozen=True)
class RaceFacts:
    season: int
    round: int
    race_name: str
    venue: str | None
    n_laps: int
    dry: bool
    excluded: bool  # cleaning excluded the race from fitting (wet or disrupted)
    strategies: tuple[RealStrategy, ...]
    baseline: Baseline | None
    # (compound, longest stint the optimiser may plan), dry compounds run here
    stint_caps: tuple[tuple[str, int], ...]
    # (compound, the observed tyre-life quantile the cap came from)
    tyre_life_quantiles: tuple[tuple[str, float], ...]
    sc_events: tuple[ScEvent, ...]
    exposure_laps: int  # green laps from lap 2 on: when a new SC/VSC could start
    # Lap time / race median clean lap, for every racing lap under a SC or VSC
    sc_lap_ratios: tuple[float, ...]
    vsc_lap_ratios: tuple[float, ...]
    notes: tuple[str, ...] = ()
    version: str = RACE_FACTS_VERSION

    def stint_cap(self, compound: str) -> int | None:
        return dict(self.stint_caps).get(compound)


# ---------------------------------------------------------------------------
# Building
# ---------------------------------------------------------------------------


def _int_or(value: object, default: int) -> int:
    return default if value is None or pd.isna(value) else int(value)  # type: ignore[call-overload]


def real_strategies(
    laps: pd.DataFrame, stints: pd.DataFrame, n_laps: int, finisher_fraction: float
) -> tuple[RealStrategy, ...]:
    """Every driver's stints in order. Zero-lap stints (tyres changed before
    a lap was completed, e.g. under a lap-1 red flag) are skipped."""
    completed = laps.groupby("driver_number")["lap_number"].max()
    out: list[RealStrategy] = []
    for driver, rows in stints.sort_values(["driver_number", "stint"]).groupby("driver_number"):
        runs = tuple(
            RealStint(
                compound=c if isinstance(c, str) else None,
                lap_start=int(a),
                lap_end=int(b),
                tyre_age_at_start=_int_or(age, 0),
            )
            for c, a, b, age in zip(
                rows["compound"],
                rows["lap_start"],
                rows["lap_end"],
                rows["tyre_age_at_start"],
                strict=True,
            )
            if int(b) >= int(a)
        )
        if not runs:
            continue
        done = int(completed.get(driver, runs[-1].lap_end))
        out.append(
            RealStrategy(
                driver_number=int(str(driver)),
                stints=runs,
                laps_completed=done,
                finisher=done >= finisher_fraction * n_laps,
            )
        )
    return tuple(out)


def _round_half_up(x: float) -> int:
    return int(math.floor(x + 0.5))


def baseline_strategy(strategies: tuple[RealStrategy, ...]) -> Baseline | None:
    """The compound sequence most finishers ran, with each stop's median lap.

    Only finishers with an all-dry plan that obeys the two-compound rule
    count: a retirement's plan was cut short, so it isn't what the team
    meant to do. Ties go to the plan with fewer stops, then alphabetical
    order, so the choice never depends on dict ordering.
    """
    candidates = [s for s in strategies if s.finisher and s.all_dry and len(set(s.compounds)) >= 2]
    if not candidates:
        return None
    counts = Counter(tuple(str(c) for c in s.compounds) for s in candidates)
    best = min(counts, key=lambda seq: (-counts[seq], len(seq), seq))
    runs = [s for s in candidates if tuple(str(c) for c in s.compounds) == best]
    laps = np.array([s.pit_laps for s in runs], dtype=np.float64)
    pit_laps: list[int] = []
    for col in laps.T:
        lap = _round_half_up(float(np.median(col)))
        # Rounded medians of different stops can't coincide or cross.
        pit_laps.append(max(lap, pit_laps[-1] + 1) if pit_laps else lap)
    return Baseline(best, tuple(pit_laps), len(runs), len(candidates))


def stint_caps(
    strategies: tuple[RealStrategy, ...], cfg: Settings
) -> tuple[tuple[tuple[str, int], ...], tuple[tuple[str, float], ...]]:
    """Longest stint the optimiser may plan, per dry compound run at the race.

    cap = min(stint_max_laps_cap, floor(stint_length_margin x the
    stint_length_quantile of observed tyre life)). Why from the data: the
    degradation curve was only measured up to the ages teams actually ran,
    so a much longer stint would extrapolate it, and a cliff out there
    would go unseen. Every stint counts (final stints too: they show the
    tyre lasted at least that long).
    """
    lives: dict[str, list[int]] = {}
    for strategy in strategies:
        for stint in strategy.stints:
            if stint.compound in DRY_COMPOUNDS:
                lives.setdefault(str(stint.compound), []).append(stint.tyre_life)
    caps: list[tuple[str, int]] = []
    quantiles: list[tuple[str, float]] = []
    for compound in sorted(lives):
        observed = np.array(lives[compound], dtype=np.float64)
        q = float(np.quantile(observed, cfg.stint_length_quantile))
        caps.append(
            (compound, min(cfg.stint_max_laps_cap, int(math.floor(cfg.stint_length_margin * q))))
        )
        quantiles.append((compound, round(q, 6)))
    return tuple(caps), tuple(quantiles)


def _leader_lap_at(laps: pd.DataFrame, when: pd.Timestamp) -> int:
    """The highest lap any car had started by `when` (the leader's lap)."""
    started = laps.loc[laps["date_start"] <= when, "lap_number"]
    return int(started.max()) if len(started) else 1


def sc_events(
    laps: pd.DataFrame, periods: list[Neutralisation], n_laps: int
) -> tuple[ScEvent, ...]:
    """Periods in leader laps. A missing lap number is read off the lap
    start times; a race that finished under the period ends on the last lap."""
    out: list[ScEvent] = []
    for p in periods:
        start = p.start_lap if p.start_lap is not None else _leader_lap_at(laps, p.start)
        end = p.end_lap if p.end_lap is not None else _leader_lap_at(laps, p.end)
        start = min(max(start, 1), n_laps)
        end = min(max(end, start), n_laps)
        out.append(ScEvent(p.kind, start, end))
    return tuple(out)


def exposure_laps(events: tuple[ScEvent, ...], n_laps: int) -> int:
    """Green laps from lap 2 on: the laps on which a new SC/VSC could start.

    Lap 1 is modelled separately (start crashes); laps already under a
    neutralisation can't see a new one begin.
    """
    covered: set[int] = set()
    for e in events:
        covered.update(range(e.start_lap, e.end_lap + 1))
    return sum(1 for lap in range(2, n_laps + 1) if lap not in covered)


def neutral_lap_ratios(
    clean: pd.DataFrame, periods: list[Neutralisation], end_pad_s: float
) -> dict[str, tuple[float, ...]]:
    """Lap time / the race's median clean lap, for racing laps under SC / VSC.

    Pit laps and lap 1 are left out (they are slow for other reasons), and
    red-flag laps too (cars are stopped, so the "lap time" is meaningless).
    The simulator multiplies a normal lap by the season median of these.
    """
    clean_median = clean.loc[clean["is_clean"], "lap_time_s"].median()
    kinds = lap_neutral_kind(clean, periods, end_pad_s=end_pad_s)
    racing = (
        ~clean["flag_inlap"]
        & ~clean["flag_outlap"]
        & ~clean["flag_lap1"]
        & clean["lap_time_s"].notna()
    )
    out: dict[str, tuple[float, ...]] = {}
    for kind in (NEUTRAL_SC, NEUTRAL_VSC):
        times = clean.loc[racing & (kinds == kind), "lap_time_s"].to_numpy(dtype=np.float64)
        if pd.isna(clean_median) or times.size == 0:
            out[kind] = ()
        else:
            out[kind] = tuple(round(float(t / clean_median), 6) for t in np.sort(times))
    return out


def build_race_facts(
    clean: pd.DataFrame,
    stints: pd.DataFrame,
    race_control: pd.DataFrame,
    *,
    venue: str | None,
    cfg: Settings,
) -> RaceFacts:
    """Race facts for one race from its clean laps and raw stints / race control."""
    if clean.empty:
        msg = "no laps"
        raise RaceFactsError(msg)
    season = int(clean["season"].iloc[0])
    round_num = int(clean["round"].iloc[0])
    race_name = str(clean["race_name"].iloc[0])
    n_laps = int(clean["lap_number"].max())

    strategies = real_strategies(clean, stints, n_laps, cfg.finisher_min_lap_fraction)
    caps, quantiles = stint_caps(strategies, cfg)
    periods = neutralisations(
        clean, race_control, restart_link_laps=cfg.track_status_restart_link_laps
    )
    events = sc_events(clean, periods, n_laps)
    ratios = neutral_lap_ratios(clean, periods, cfg.track_status_end_pad_s)
    baseline = baseline_strategy(strategies)

    notes: list[str] = []
    if venue is None:
        notes.append("venue_unknown: race missing from the circuits file")
    if baseline is None:
        notes.append("no_baseline: no finisher ran an all-dry, two-compound plan")
    if any(e.kind == NEUTRAL_RED for e in events):
        notes.append("red_flag: simulated as a Safety Car (free tyre change not modelled)")
    return RaceFacts(
        season=season,
        round=round_num,
        race_name=race_name,
        venue=venue,
        n_laps=n_laps,
        dry=not bool(clean["flag_non_dry"].any()),
        excluded=bool(clean["race_excluded"].any()),
        strategies=strategies,
        baseline=baseline,
        stint_caps=caps,
        tyre_life_quantiles=quantiles,
        sc_events=events,
        exposure_laps=exposure_laps(events, n_laps),
        sc_lap_ratios=ratios[NEUTRAL_SC],
        vsc_lap_ratios=ratios[NEUTRAL_VSC],
        notes=tuple(notes),
    )
