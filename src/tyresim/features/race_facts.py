"""
Race facts: what happened at a race, in the form the strategy models need.

One RaceFacts per ingested race (wet races included), built from the clean
laps and the raw stints and race-control tables only (no fitted model):

  - the race distance and whether the race was dry;
  - every driver's real tyre strategy, and the **baseline**: the most
    common plan among finishers. The optimiser reports how often each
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

Where a pit stop happened: OpenF1's three sources disagree at some races.
The laps feed's out-lap marker (`is_pit_out_lap`) is consistently right;
the stint table can put a boundary a lap early (2024 and 2026 Australia),
splits one set into 1-lap "stints" when cars are sent through the pit lane
(2025 Canada, finishing under the Safety Car), and /pit can miss stops
(2026 Australia). So real strategies merge "stints" that just continue the
same set and snap each boundary to the nearest out-lap marker; tyre_stops
lists those boundaries, marking unconfirmed the ones no marker sits near.
"""

from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass, replace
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

# race-facts-2: the baseline uses confirmed stops only (Baseline.confirmed_only).
# race-facts-3: classified finishing positions from the official results.
RACE_FACTS_VERSION = "race-facts-3"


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
    # Per stop (parallel to pit_laps): did an out-lap marker confirm the lap?
    # False means the stint table's boundary had no out-lap marker nearby, so
    # the lap may be wrong (2025 Miami's stint table is ~6 laps off).
    confirmed: tuple[bool, ...] = ()
    # Official classified position; None when the car wasn't classified
    # (retired, disqualified) or the race has no results file.
    position: int | None = None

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
    n_finishers: int  # finishers with an all-dry, two-compound plan (the denominator)
    # True: only finishers whose every stop an out-lap marker confirmed were
    # used. False: no such finisher, so every finisher was used (laps may be off).
    confirmed_only: bool = True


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
    has_results: bool = False  # official classification joined to the strategies

    def top_finishers(self, n: int) -> tuple[RealStrategy, ...]:
        """Classified cars in positions 1..n with a strategy, in finishing order.

        Can hold fewer than n cars (a classified car with no stint data) and a
        classified car that didn't reach the finisher threshold; callers
        check both (the backtest reports them). Empty without results.
        """
        ranked = sorted(
            (s for s in self.strategies if s.position is not None and s.position <= n),
            key=lambda s: s.position or 0,
        )
        return tuple(ranked)

    def stint_cap(self, compound: str) -> int | None:
        return dict(self.stint_caps).get(compound)


# ---------------------------------------------------------------------------
# Building
# ---------------------------------------------------------------------------


def _int_or(value: object, default: int) -> int:
    return default if value is None or pd.isna(value) else int(value)  # type: ignore[call-overload]


def _driver_stints(rows: pd.DataFrame) -> list[RealStint]:
    """A driver's stints in order, zero-lap stints (tyres changed before a
    lap was completed, e.g. under a lap-1 red flag) skipped."""
    rows = rows.sort_values("stint")
    return [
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
    ]


def _continues(prev: RealStint, nxt: RealStint) -> bool:
    """Is `nxt` the same set as `prev` (same compound, age carried on)?

    A one-lap tolerance on the age covers stint boundaries that are a lap off.
    """
    return (
        prev.compound is not None
        and prev.compound == nxt.compound
        and nxt.tyre_age_at_start >= prev.tyre_life - 1
    )


def out_laps(laps: pd.DataFrame) -> dict[int, list[int]]:
    """Per driver: laps OpenF1 marks as pit out-laps, from lap 2 (a lap-1
    "out-lap" is a pit-lane start, not a stop)."""
    marked = laps[laps["is_pit_out_lap"].astype(bool) & (laps["lap_number"] >= 2)]
    return {
        int(str(d)): sorted(int(n) for n in rows["lap_number"])
        for d, rows in marked.groupby("driver_number")
    }


def real_strategies(
    laps: pd.DataFrame,
    stints: pd.DataFrame,
    n_laps: int,
    finisher_fraction: float,
    snap_laps: int = 0,
) -> tuple[RealStrategy, ...]:
    """Every driver's real tyre strategy.

    Stints that only continue the same set are merged (2025 Canada: cars
    sent through the pit lane under the Safety Car became 1-lap stints).
    Each remaining boundary moves to the in-lap of the nearest out-lap
    marker within `snap_laps` laps, because the stint table can put it a
    lap early (see the module docstring).
    """
    completed = laps.groupby("driver_number")["lap_number"].max()
    outs = out_laps(laps)
    result: list[RealStrategy] = []
    for driver_raw, rows in stints.groupby("driver_number"):
        driver = int(str(driver_raw))
        merged: list[RealStint] = []
        for stint in _driver_stints(rows):
            if merged and _continues(merged[-1], stint):
                prev = merged[-1]
                merged[-1] = RealStint(
                    prev.compound, prev.lap_start, stint.lap_end, prev.tyre_age_at_start
                )
            else:
                merged.append(stint)
        if not merged:
            continue
        in_laps = [m - 1 for m in outs.get(driver, [])]
        confirmed: list[bool] = []
        for i in range(len(merged) - 1):
            boundary = merged[i].lap_end
            near = [n for n in in_laps if abs(n - boundary) <= snap_laps]
            new = min(near, key=lambda n: (abs(n - boundary), n)) if near else None
            if new is not None and merged[i].lap_start <= new < merged[i + 1].lap_end:
                merged[i] = replace(merged[i], lap_end=new)
                merged[i + 1] = replace(merged[i + 1], lap_start=new + 1)
                confirmed.append(True)
            else:
                confirmed.append(False)
        done = int(completed.get(driver, merged[-1].lap_end))
        result.append(
            RealStrategy(
                driver_number=driver,
                stints=tuple(merged),
                laps_completed=done,
                finisher=done >= finisher_fraction * n_laps,
                confirmed=tuple(confirmed),
            )
        )
    return tuple(result)


@dataclass(frozen=True)
class TyreStop:
    """A pit stop with a tyre change: in-lap, and the sets before and after."""

    driver_number: int
    in_lap: int
    old: RealStint
    old_index: int  # 1 = the starting set
    new: RealStint
    confirmed: bool  # an out-lap marker sits right after the in-lap

    @property
    def new_index(self) -> int:
        return self.old_index + 1


def tyre_stops(strategies: tuple[RealStrategy, ...]) -> list[TyreStop]:
    """Every tyre-change stop of a race: the stint boundaries of the real
    strategies (same set carried on already merged, laps already snapped to
    the out-lap marker)."""
    stops: list[TyreStop] = []
    for s in strategies:
        flags = s.confirmed or (False,) * (len(s.stints) - 1)
        for i, (old, new) in enumerate(zip(s.stints, s.stints[1:], strict=False)):
            stops.append(TyreStop(s.driver_number, old.lap_end, old, i + 1, new, flags[i]))
    return stops


def _round_half_up(x: float) -> int:
    return int(math.floor(x + 0.5))


def baseline_strategy(strategies: tuple[RealStrategy, ...]) -> Baseline | None:
    """The most common compound sequence among finishers, with each stop's median lap.

    Only finishers with an all-dry plan that obeys the two-compound rule
    count: a retirement's plan was cut short, so it isn't what the team
    meant to do. Of those, only drivers whose every stop an out-lap marker
    confirmed are used when there are any, so a stint table that is laps
    off (2025 Miami) can't move the baseline's pit laps. Ties go to the plan
    with fewer stops, then alphabetical order, so the choice never depends
    on dict ordering.
    """
    legal = [s for s in strategies if s.finisher and s.all_dry and len(set(s.compounds)) >= 2]
    confirmed = [s for s in legal if len(s.confirmed) == len(s.pit_laps) and all(s.confirmed)]
    candidates = confirmed or legal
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
    return Baseline(best, tuple(pit_laps), len(runs), len(candidates), bool(confirmed))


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


def classified_positions(results: pd.DataFrame) -> dict[int, int]:
    """Car number -> official position, for classified cars only.

    A retired, disqualified or non-starting car still has a Jolpica
    `position` (it orders the field), but its `position_text` is a letter,
    and it isn't a finisher whose strategy we'd compare with.
    """
    classified = results[results["position_text"].astype(str).str.fullmatch(r"\d+")]
    return {
        int(d): int(p)
        for d, p in zip(classified["driver_number"], classified["position"], strict=True)
    }


def with_positions(
    strategies: tuple[RealStrategy, ...], results: pd.DataFrame
) -> tuple[tuple[RealStrategy, ...], list[str]]:
    """Strategies with their classified position, plus notes on cars that
    can't be matched (never silently: a missing car keeps position None)."""
    positions = classified_positions(results)
    known = set(results["driver_number"].astype(int))
    missing = sorted(s.driver_number for s in strategies if s.driver_number not in known)
    notes = [f"results_missing_cars: {missing} have no official result"] if missing else []
    return tuple(replace(s, position=positions.get(s.driver_number)) for s in strategies), notes


def build_race_facts(
    clean: pd.DataFrame,
    stints: pd.DataFrame,
    race_control: pd.DataFrame,
    *,
    venue: str | None,
    cfg: Settings,
    results: pd.DataFrame | None = None,
) -> RaceFacts:
    """Race facts for one race from its clean laps, raw stints / race control
    and, when ingested, the official results (None: positions unknown)."""
    if clean.empty:
        msg = "no laps"
        raise RaceFactsError(msg)
    season = int(clean["season"].iloc[0])
    round_num = int(clean["round"].iloc[0])
    race_name = str(clean["race_name"].iloc[0])
    n_laps = int(clean["lap_number"].max())

    strategies = real_strategies(
        clean, stints, n_laps, cfg.finisher_min_lap_fraction, cfg.stint_boundary_snap_laps
    )
    caps, quantiles = stint_caps(strategies, cfg)
    periods = neutralisations(
        clean, race_control, restart_link_laps=cfg.track_status_restart_link_laps
    )
    events = sc_events(clean, periods, n_laps)
    ratios = neutral_lap_ratios(clean, periods, cfg.track_status_end_pad_s)
    baseline = baseline_strategy(strategies)

    notes: list[str] = []
    if results is None:
        notes.append("no_results: official classification not ingested (ingest --results-only)")
    else:
        keys = set(zip(results["season"], results["round"], strict=True))
        if keys and keys != {(season, round_num)}:
            msg = f"results are for {sorted(keys)}, not {season} R{round_num}"
            raise RaceFactsError(msg)
        strategies, position_notes = with_positions(strategies, results)
        notes.extend(position_notes)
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
        has_results=results is not None,
    )
