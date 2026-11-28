"""
Safety Car / Virtual Safety Car risk for a race (PROJECT_SPEC §7.3).

Plain-language why: a Safety Car (SC) or Virtual Safety Car (VSC) slows the
whole field, which makes a pit stop much cheaper. A plan that looks best
when nothing happens can be the wrong call if a Safety Car is likely, so
the simulator draws random neutralisations in every simulated race.

The model, estimated from the race facts of every ingested season:

  - Per-lap risk on laps 2+, per kind (SC, VSC): deployments that started
    on lap 2 or later divided by the green laps at risk ("exposure"), over
    the target race's season. Per season because the regime changed: 2026
    saw 24 VSCs in 21 races against 7 in 24 in 2024.
  - Venue risk: Safety Cars come from the track layout (walls, run-off,
    where a stopped car can be recovered), so a venue's own history is
    pooled across seasons (ADR 0008). Its relative risk is

        RR = (s + O) / (s + E)

    with O the deployments seen at this venue, E what the season rates
    would have predicted for those same races, and s
    (sc_venue_prior_events) the prior strength. This is the Gamma-Poisson
    form of the spec's Beta-Binomial shrinkage (identical at small per-lap
    rates): a venue keeps the season rate until its history holds a couple
    of expected deployments, then moves towards its own record. Venues
    with a quiet record get a lower risk (2026 Monza x0.60, Marina Bay
    x0.56), busy ones a higher one (2026 Las Vegas x1.25).
  - Lap 1 (start crashes) has its own probability, pooled over every other
    dry race.
  - Durations: the observed lap counts of each kind, pooled over every other
    dry race.
  - Lap time under SC / VSC: the season median of neutralised lap time over
    a normal lap.

The race being simulated is always left out of every count, so a
recommendation never peeks at its own race's Safety Car luck. Red flags are
counted (and simulated) as Safety Cars: the field is neutralised and a stop
is cheap. The free tyre change under a red flag is not modelled.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import numpy as np
import numpy.typing as npt

from tyresim.data.clean import NEUTRAL_RED, NEUTRAL_SC, NEUTRAL_VSC
from tyresim.models.degradation import PhysicsFlag

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from tyresim.config import Settings
    from tyresim.features.race_facts import RaceFacts, ScEvent

IntArray = npt.NDArray[np.int64]
StateArray = npt.NDArray[np.int8]

KINDS: tuple[str, ...] = (NEUTRAL_SC, NEUTRAL_VSC)
# Lap states in a simulated race. A higher number overrides a lower one.
GREEN_STATE, VSC_STATE, SC_STATE = 0, 1, 2
STATE_OF: Mapping[str, int] = {NEUTRAL_VSC: VSC_STATE, NEUTRAL_SC: SC_STATE}

SC_MODES: tuple[str, ...] = ("model", "off", "forced", "replay")


def event_kind(event: ScEvent) -> str:
    """SC or VSC: red flags count as Safety Cars (field neutralised, cheap stop)."""
    return NEUTRAL_SC if event.kind == NEUTRAL_RED else event.kind


@dataclass(frozen=True)
class ScHazard:
    """Neutralisation risk and behaviour for one target race."""

    season: int
    round: int
    venue: str | None
    rate: Mapping[str, float]  # per-lap start probability on laps 2+, venue-adjusted
    season_rate: Mapping[str, float]
    venue_rr: float
    venue_observed: int
    venue_expected: float
    venue_races: int  # other races at this venue that the risk is based on
    p_lap1: float  # probability a Safety Car starts on lap 1
    durations: Mapping[str, tuple[int, ...]]  # observed lengths in laps, by kind
    lap_factor: Mapping[str, float]  # neutralised lap time / normal lap, by kind
    sources: Mapping[str, str]  # where each piece came from (data, fallback)
    flags: tuple[PhysicsFlag, ...] = field(default=())

    def p_any(self, n_laps: int) -> float:
        """P(at least one SC or VSC in a race of n_laps), ignoring overlaps."""
        per_lap = sum(self.rate[k] for k in KINDS)
        return 1.0 - (1.0 - self.p_lap1) * (1.0 - per_lap) ** max(n_laps - 1, 0)

    def expected_events(self, n_laps: int) -> float:
        """Mean number of deployments in a race of n_laps (ignoring overlaps)."""
        return self.p_lap1 + sum(self.rate[k] for k in KINDS) * max(n_laps - 1, 0)


def _rate(races: Sequence[RaceFacts], kind: str) -> tuple[float, int, int]:
    """(per-lap rate on laps 2+, deployments, exposure laps)."""
    events = sum(
        1 for f in races for e in f.sc_events if event_kind(e) == kind and e.start_lap >= 2
    )
    exposure = sum(f.exposure_laps for f in races)
    return (events / exposure if exposure else math.nan), events, exposure


def estimate_hazard(
    history: Sequence[RaceFacts],
    *,
    season: int,
    round_num: int,
    venue: str | None,
    cfg: Settings,
) -> ScHazard:
    """Neutralisation risk for one race from every other dry race in `history`.

    `history` is every season's race facts; the target race and wet races
    are left out here.
    """
    target = (season, round_num)
    dry = [f for f in history if f.dry and (f.season, f.round) != target]
    sources: dict[str, str] = {}
    flags: list[PhysicsFlag] = []

    def season_rates(s: int) -> dict[str, float]:
        races = [f for f in dry if f.season == s]
        out: dict[str, float] = {}
        for kind in KINDS:
            r, _, _ = _rate(races, kind)
            out[kind] = r if not math.isnan(r) else _rate(dry, kind)[0]
        return out

    season_rate = season_rates(season)
    in_season = [f for f in dry if f.season == season]
    for kind in KINDS:
        r, n_events, exposure = _rate(in_season, kind)
        sources[f"rate:{kind}"] = (
            f"{season}: {n_events} deployments in {exposure} laps ({len(in_season)} races)"
            if not math.isnan(r)
            else f"no other {season} race; all seasons pooled"
        )
    if any(math.isnan(season_rate[k]) for k in KINDS):
        season_rate = {k: (0.0 if math.isnan(v) else v) for k, v in season_rate.items()}
        flags.append(PhysicsFlag("sc_no_history", "no dry race to estimate Safety Car risk from"))

    at_venue = [f for f in dry if venue is not None and f.venue == venue]
    observed = sum(1 for f in at_venue for e in f.sc_events if e.start_lap >= 2)
    expected = 0.0
    for f in at_venue:
        rates = season_rates(f.season)
        expected += sum(rates[k] for k in KINDS if not math.isnan(rates[k])) * f.exposure_laps
    s = cfg.sc_venue_prior_events
    rr = (s + observed) / (s + expected)
    sources["venue"] = (
        f"{venue}: {observed} deployments vs {expected:.2f} expected in "
        f"{len(at_venue)} other race(s)"
        if venue is not None
        else "venue unknown: season rate"
    )
    if venue is None:
        flags.append(PhysicsFlag("sc_venue_unknown", "race missing from the circuits file"))

    lap1 = sum(1 for f in dry if any(e.start_lap == 1 for e in f.sc_events))
    p_lap1 = lap1 / len(dry) if dry else 0.0
    sources["lap1"] = f"{lap1} of {len(dry)} races had a lap-1 deployment"

    durations: dict[str, tuple[int, ...]] = {}
    for kind in KINDS:
        durations[kind] = tuple(
            sorted(e.laps for f in dry for e in f.sc_events if event_kind(e) == kind)
        )
        if not durations[kind]:
            flags.append(PhysicsFlag(f"sc_no_durations:{kind}", f"no observed {kind} periods"))

    lap_factor: dict[str, float] = {}
    fallback = {
        NEUTRAL_SC: cfg.sc_lap_time_factor_fallback,
        NEUTRAL_VSC: cfg.vsc_lap_time_factor_fallback,
    }
    lo, hi = cfg.sc_lap_factor_plausible_range
    for kind in KINDS:
        ratios = [
            r
            for f in in_season
            for r in (f.sc_lap_ratios if kind == NEUTRAL_SC else f.vsc_lap_ratios)
        ]
        measured = float(np.median(ratios)) if ratios else math.nan
        if len(ratios) >= cfg.sc_lap_factor_min_laps and lo <= measured <= hi:
            lap_factor[kind] = measured
            sources[f"lap_factor:{kind}"] = f"data ({len(ratios)} laps)"
        elif len(ratios) >= cfg.sc_lap_factor_min_laps:
            # Implausible measurement: flag it and don't use it.
            lap_factor[kind] = fallback[kind]
            sources[f"lap_factor:{kind}"] = (
                f"config (measured {measured:.2f} outside [{lo}, {hi}], {len(ratios)} laps)"
            )
            flags.append(
                PhysicsFlag(
                    f"sc_lap_factor_out_of_range:{kind}",
                    f"{kind} lap = {measured:.2f} x a normal lap, outside [{lo}, {hi}]; "
                    f"config {fallback[kind]:g} used",
                )
            )
        else:
            lap_factor[kind] = fallback[kind]
            sources[f"lap_factor:{kind}"] = (
                f"config (only {len(ratios)} laps; need {cfg.sc_lap_factor_min_laps})"
            )

    # A missing duration list makes that kind impossible to simulate: its
    # risk is set to 0 (and flagged above) rather than sampled from nothing.
    rate = {k: (season_rate[k] * rr if durations[k] else 0.0) for k in KINDS}
    return ScHazard(
        season=season,
        round=round_num,
        venue=venue,
        rate=rate,
        season_rate=season_rate,
        venue_rr=rr,
        venue_observed=observed,
        venue_expected=expected,
        venue_races=len(at_venue),
        p_lap1=p_lap1 if durations[NEUTRAL_SC] else 0.0,
        durations=durations,
        lap_factor=lap_factor,
        sources=sources,
        flags=tuple(flags),
    )


# ---------------------------------------------------------------------------
# Simulated timelines (vectorised across sims and laps; shared by all strategies)
# ---------------------------------------------------------------------------


def _active(starts: npt.NDArray[np.bool_], lengths: IntArray) -> npt.NDArray[np.bool_]:
    """Laps covered by periods that start where `starts` is True.

    end = start lap + length - 1 at each start (else -1); a lap is covered
    when the latest end seen so far is at or beyond it. A cumulative maximum
    along the laps does it without a loop. A period that starts while
    another is running extends it if it lasts longer.
    """
    laps = np.arange(starts.shape[1], dtype=np.int64)
    ends = np.where(starts, laps + lengths - 1, -1)
    covered: npt.NDArray[np.bool_] = np.maximum.accumulate(ends, axis=1) >= laps
    return covered


def replay_timeline(events: Sequence[ScEvent], n_laps: int, n_sims: int) -> StateArray:
    """The race's real neutralisations, the same in every simulated race.

    Each event covers leader laps start_lap..end_lap (inclusive), clipped to
    the race distance. A red flag counts as a Safety Car (event_kind), and a
    Safety Car overrides a VSC on a lap both cover.

    Why: real teams timed stops to the Safety Cars that actually happened.
    Scoring both the recommendation and the real plans on the race as it
    really unfolded separates "the team got lucky with the Safety Car" from
    "the plan was slow" (Phase 4 backtest, ADR 0011).
    """
    state = np.zeros((n_sims, n_laps), dtype=np.int8)
    for wanted in (NEUTRAL_VSC, NEUTRAL_SC):  # SC last: it overrides a VSC
        for e in events:
            if event_kind(e) != wanted:
                continue
            first, last = max(e.start_lap, 1), min(e.end_lap, n_laps)
            if first <= last:
                state[:, first - 1 : last] = STATE_OF[wanted]
    return state


def sample_timeline(
    hazard: ScHazard,
    n_laps: int,
    n_sims: int,
    rng: np.random.Generator,
    mode: str = "model",
    events: Sequence[ScEvent] = (),
) -> StateArray:
    """Lap states (0 green, 1 VSC, 2 SC) for n_sims races, shape (n_sims, n_laps).

    model:  random deployments from the hazard (lap-1 bump + per-lap risk);
    off:    no neutralisations at all;
    forced: exactly one Safety Car per race, starting on a lap drawn
            uniformly from 2 to n_laps - 1, with an observed SC length;
    replay: the race's real SC / VSC / red-flag periods (`events`) in every
            simulated race (see replay_timeline); rng is not used.
    model / off / forced give the "SC sensitivity" columns of the optimiser.
    """
    if mode not in SC_MODES:
        msg = f"unknown Safety Car mode {mode!r}; expected one of {SC_MODES}"
        raise ValueError(msg)
    if mode == "replay":
        return replay_timeline(events, n_laps, n_sims)
    state = np.zeros((n_sims, n_laps), dtype=np.int8)
    if mode == "off" or n_laps < 2:
        return state
    sc_lengths = np.array(hazard.durations[NEUTRAL_SC] or (1,), dtype=np.int64)
    if mode == "forced":
        first = rng.integers(1, max(n_laps - 1, 2), size=n_sims)  # index 1 = lap 2
        starts = np.zeros((n_sims, n_laps), dtype=bool)
        starts[np.arange(n_sims), first] = True
        lengths = rng.choice(sc_lengths, size=(n_sims, n_laps))
        state[_active(starts, lengths)] = SC_STATE
        return state
    for kind in (NEUTRAL_VSC, NEUTRAL_SC):  # SC last: it overrides a VSC
        observed = hazard.durations[kind]
        u = rng.random((n_sims, n_laps))
        lengths = rng.choice(np.array(observed or (1,), dtype=np.int64), size=(n_sims, n_laps))
        p = np.full(n_laps, hazard.rate[kind])
        p[0] = hazard.p_lap1 if kind == NEUTRAL_SC else 0.0
        starts = u < p
        state[_active(starts, lengths)] = STATE_OF[kind]
    return state
