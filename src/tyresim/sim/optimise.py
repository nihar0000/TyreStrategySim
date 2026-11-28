"""
Two-stage strategy optimiser (PROJECT_SPEC §8, ADR 0007).

Stage 1, deterministic screen: every legal plan (often half a million) is
scored with expected values (mean parameters, no noise, no Safety Car),
which takes a fraction of a second. The best n_top_strategies survive, with
at most stage1_max_per_family per compound sequence, so the Monte Carlo
stage compares genuinely different plans (MEDIUM-HARD against SOFT-HARD-
HARD) rather than fifty copies of one plan with pit laps a lap apart.

Stage 2, Monte Carlo: the survivors (plus the baseline, the most common
real plan among finishers) are simulated n_sims times with common random numbers, in
three Safety Car modes: the fitted risk ("model"), no SC/VSC at all ("off")
and exactly one Safety Car at a random lap ("forced"). The table has one row
per compound sequence (its best plan by mean time) with:

  mean, std, P10/P50/P90     spread of race time over the simulated races
  CVaR-90                    mean of the worst 10 % (the bad-luck case)
  P(beats baseline)          share of simulated races where this plan
                             finishes ahead of the baseline (same draws)
  rank if no SC / forced SC  how the ranking moves with Safety Car luck
  pit window                 per stop, the pit laps whose expected time is
                             within pit_window_tolerance_s of the plan's best

Race times are "model race time": the sum of modelled laps. They leave out
the standing start (the same for every plan), so differences between plans
are what matter, not the absolute value.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Any

import numpy as np
import numpy.typing as npt

from tyresim.sim.engine import draw_race, expected_times, simulate
from tyresim.sim.strategy import Strategy, StrategySet, generate

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from tyresim.sim.race import RaceModel

FloatArray = npt.NDArray[np.float64]
IntArray = npt.NDArray[np.int64]

OPTIMISE_VERSION = "optimise-1"
MODES = ("model", "off", "forced")


class OptimiseError(RuntimeError):
    """No legal plan, or bad settings."""


@dataclass(frozen=True)
class PlanStats:
    """Monte Carlo summary of one plan (seconds of model race time)."""

    strategy: Strategy
    expected: float  # stage-1 deterministic time
    mean: float
    std: float
    p10: float
    p50: float
    p90: float
    cvar90: float
    p_beats_baseline: float | None
    mean_no_sc: float
    mean_forced_sc: float
    gap_p10: float  # P10 of (this plan - the best plan), same simulated races
    gap_p90: float
    p_beats_best: float  # share of races where this plan beats the best plan
    # Rank among the table's rows with Safety Cars off / one forced; None for
    # a plan that isn't a table row (the baseline, when it isn't the best of
    # its compound sequence).
    rank_no_sc: int | None = None
    rank_forced_sc: int | None = None


@dataclass(frozen=True)
class PitWindow:
    family: str
    stop: int  # 1-based
    first: int
    last: int


@dataclass(frozen=True)
class OptimiseResult:
    season: int
    round: int
    race_name: str
    n_laps: int
    seed: int
    n_sims: int
    n_candidates: int  # legal plans scored in stage 1
    n_simulated: int  # plans run through the Monte Carlo stage
    rows: tuple[PlanStats, ...]  # best plan per compound sequence, by mean
    baseline: PlanStats | None
    baseline_note: str
    windows: tuple[PitWindow, ...]
    # The search settings that produced it (with CLI overrides applied)
    search: Mapping[str, Any] = field(default_factory=dict)
    context: Mapping[str, Any] = field(default_factory=dict)  # model inputs and provenance

    def windows_for(self, family: str) -> tuple[PitWindow, ...]:
        return tuple(w for w in self.windows if w.family == family)

    def to_dict(self) -> dict[str, Any]:
        def plan(s: PlanStats) -> dict[str, Any]:
            return {
                "plan": s.strategy.label,
                "family": s.strategy.family,
                "stops": s.strategy.n_stops,
                "expected_s": _r(s.expected),
                "mean_s": _r(s.mean),
                "std_s": _r(s.std),
                "p10_s": _r(s.p10),
                "p50_s": _r(s.p50),
                "p90_s": _r(s.p90),
                "cvar90_s": _r(s.cvar90),
                "p_beats_baseline": None if s.p_beats_baseline is None else _r(s.p_beats_baseline),
                "mean_no_sc_s": _r(s.mean_no_sc),
                "mean_forced_sc_s": _r(s.mean_forced_sc),
                "rank_no_sc": s.rank_no_sc,
                "rank_forced_sc": s.rank_forced_sc,
                "gap_to_best_p10_s": _r(s.gap_p10),
                "gap_to_best_p90_s": _r(s.gap_p90),
                "p_beats_best": _r(s.p_beats_best),
                "windows": [[w.stop, w.first, w.last] for w in self.windows_for(s.strategy.family)],
            }

        return {
            "version": OPTIMISE_VERSION,
            "season": self.season,
            "round": self.round,
            "race_name": self.race_name,
            "n_laps": self.n_laps,
            "seed": self.seed,
            "n_sims": self.n_sims,
            "n_candidates": self.n_candidates,
            "n_simulated": self.n_simulated,
            "search": dict(self.search),
            "ranking": [plan(r) for r in self.rows],
            "baseline": None if self.baseline is None else plan(self.baseline),
            "baseline_note": self.baseline_note,
            "context": dict(self.context),
        }

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), indent=2, sort_keys=True, allow_nan=False) + "\n"


def _r(x: float) -> float:
    return round(float(x), 3)


def _family_ids(seq: IntArray) -> IntArray:
    """An integer per compound sequence (base-4 code of the padded row)."""
    weights = 4 ** np.arange(seq.shape[1], dtype=np.int64)
    out: IntArray = ((seq + 1) * weights).sum(axis=1)
    return out


def screen(expected: FloatArray, family: IntArray, keep: int, per_family: int) -> IntArray:
    """Indices of the best `keep` plans, at most `per_family` per family."""
    order = np.argsort(expected, kind="stable")
    taken: dict[int, int] = {}
    out: list[int] = []
    for i in order.tolist():
        f = int(family[i])
        if taken.get(f, 0) < per_family:
            taken[f] = taken.get(f, 0) + 1
            out.append(i)
            if len(out) == keep:
                break
    return np.array(out, dtype=np.int64)


def pit_windows(
    plans: StrategySet,
    expected: FloatArray,
    family: IntArray,
    families: Sequence[int],
    tolerance: float,
) -> dict[int, list[tuple[int, int, int]]]:
    """Per family: (stop, first lap, last lap) of plans within `tolerance` of its best."""
    pits = plans.pit_laps
    out: dict[int, list[tuple[int, int, int]]] = {}
    for f in families:
        members = np.flatnonzero(family == f)
        near = members[expected[members] <= expected[members].min() + tolerance]
        n_stops = int(plans.n_stops[members[0]])
        out[f] = [
            (k + 1, int(pits[near, k].min()), int(pits[near, k].max())) for k in range(n_stops)
        ]
    return out


def _ranks(values: FloatArray) -> IntArray:
    order = np.argsort(values, kind="stable")
    ranks = np.empty_like(order)
    ranks[order] = np.arange(1, values.size + 1)
    return ranks


def optimise(
    race: RaceModel,
    *,
    n_sims: int,
    seed: int,
    max_stops: int,
    min_stint: int,
    n_top: int,
    per_family: int,
    window_tolerance_s: float,
    table_rows: int,
    context: Mapping[str, Any] | None = None,
) -> OptimiseResult:
    """Rank plans for one race. See the module docstring."""
    if n_sims < 2:
        msg = "n_sims must be at least 2"
        raise OptimiseError(msg)
    plans = generate(
        race.n_laps, race.compounds, max_stops=max_stops, min_stint=min_stint, caps=race.caps
    )
    if len(plans) == 0:
        msg = (
            f"no legal plan: compounds {list(race.compounds)} with caps {dict(race.caps)} can't "
            f"cover {race.n_laps} laps in {max_stops} stops"
        )
        raise OptimiseError(msg)
    expected = expected_times(race, plans)
    family = _family_ids(plans.seq)
    chosen = screen(expected, family, n_top, per_family)
    candidates = [plans.strategy(int(i)) for i in chosen]
    cand_expected = [float(expected[i]) for i in chosen]

    base_idx: int | None = None
    if race.baseline is not None:
        if race.baseline in candidates:
            base_idx = candidates.index(race.baseline)
        else:
            candidates.append(race.baseline)
            base_set = StrategySet.from_strategies([race.baseline], race.compounds, race.n_laps)
            cand_expected.append(float(expected_times(race, base_set)[0]))
            base_idx = len(candidates) - 1
    cand_set = StrategySet.from_strategies(candidates, race.compounds, race.n_laps)

    totals = {m: simulate(race, cand_set, draw_race(race, n_sims, seed, m)) for m in MODES}
    t = totals["model"]
    mean, std = t.mean(axis=1), t.std(axis=1)
    p10, p50, p90 = np.quantile(t, [0.1, 0.5, 0.9], axis=1)
    worst = np.where(t >= p90[:, None], t, np.nan)
    cvar = np.nanmean(worst, axis=1)
    beats = (t < t[base_idx][None, :]).mean(axis=1) if base_idx is not None else None
    # The best screened plan by mean; every plan's paired gap is measured
    # against it, race by race (same draws): the uncertainty that matters
    # for the choice, without the Safety Car swing every plan shares.
    best_i = min(range(len(chosen)), key=lambda i: (mean[i], candidates[i].label))
    gaps = t - t[best_i][None, :]

    stats = [
        PlanStats(
            strategy=candidates[i],
            expected=cand_expected[i],
            mean=float(mean[i]),
            std=float(std[i]),
            p10=float(p10[i]),
            p50=float(p50[i]),
            p90=float(p90[i]),
            cvar90=float(cvar[i]),
            p_beats_baseline=None if beats is None else float(beats[i]),
            mean_no_sc=float(totals["off"][i].mean()),
            mean_forced_sc=float(totals["forced"][i].mean()),
            gap_p10=float(np.quantile(gaps[i], 0.1)),
            gap_p90=float(np.quantile(gaps[i], 0.9)),
            p_beats_best=float((gaps[i] < 0).mean()),
        )
        for i in range(len(candidates))
    ]
    # One row per compound sequence: its best plan by mean time.
    screened = stats[: len(chosen)]
    best: dict[str, PlanStats] = {}
    for s in screened:
        if s.strategy.family not in best or s.mean < best[s.strategy.family].mean:
            best[s.strategy.family] = s
    rows = sorted(best.values(), key=lambda s: (s.mean, s.strategy.label))[:table_rows]
    no_sc = _ranks(np.array([s.mean_no_sc for s in rows]))
    forced = _ranks(np.array([s.mean_forced_sc for s in rows]))
    rows = [
        replace(s, rank_no_sc=int(a), rank_forced_sc=int(b))
        for s, a, b in zip(rows, no_sc, forced, strict=True)
    ]

    id_of = {s.strategy.family: int(family[chosen[k]]) for k, s in enumerate(screened)}
    fam_of = {s.strategy.family: id_of[s.strategy.family] for s in rows}
    raw = pit_windows(plans, expected, family, list(fam_of.values()), window_tolerance_s)
    windows = tuple(
        PitWindow(name, stop, first, last)
        for name, f in fam_of.items()
        for stop, first, last in raw[f]
    )
    baseline = None
    if base_idx is not None:
        same = [r for r in rows if r.strategy == candidates[base_idx]]
        baseline = same[0] if same else stats[base_idx]
    note = race.baseline_note
    if race.baseline is not None:
        problems = race.baseline.problems(race.n_laps, min_stint, race.caps)
        if problems:
            note = "outside the search space: " + "; ".join(problems)
    return OptimiseResult(
        season=race.season,
        round=race.round,
        race_name=race.race_name,
        n_laps=race.n_laps,
        seed=seed,
        n_sims=n_sims,
        n_candidates=len(plans),
        n_simulated=len(candidates),
        rows=tuple(rows),
        baseline=baseline,
        baseline_note=note,
        windows=windows,
        search={
            "max_stops": max_stops,
            "min_stint_laps": min_stint,
            "n_top_strategies": n_top,
            "per_family": per_family,
            "window_tolerance_s": window_tolerance_s,
            "table_rows": table_rows,
        },
        context=dict(context or {}),
    )


def race_context(race: RaceModel) -> dict[str, Any]:
    """What the result was computed from (goes into the JSON)."""
    h, p = race.hazard, race.pit

    def fin(x: float) -> float | None:
        return round(x, 6) if math.isfinite(x) else None

    return {
        "venue": race.venue,
        "driver": race.driver,
        "compounds": list(race.compounds),
        "excluded_compounds": dict(race.excluded_compounds),
        "stint_caps": dict(race.caps),
        "beta_source": race.beta_source,
        "offset_source": race.offset_source,
        "offset_guard_share": {k: round(v, 4) for k, v in race.offset_guard.items()},
        "pit": {
            "median_s": fin(p.median_s),
            "median_se_s": fin(p.median_se_s),
            "sigma_s": fin(p.sigma_s),
            "p_slow": fin(p.p_slow),
            "slow_mean_excess_s": fin(p.slow_mean_excess_s),
            "multiplier": {k: fin(v) for k, v in p.multiplier.items()},
            "sources": dict(p.sources),
        },
        "safety_car": {
            "per_lap": {k: fin(v) for k, v in h.rate.items()},
            "p_lap1": fin(h.p_lap1),
            "venue_rr": fin(h.venue_rr),
            "lap_factor": {k: fin(v) for k, v in h.lap_factor.items()},
            "sources": dict(h.sources),
        },
        "flags": list(race.flags),
        "provenance": dict(race.provenance),
    }
