"""
Strategy backtest: the optimiser's recommendation against what teams actually did.

For every dry race with an official classification, the optimiser runs as it
does for `tyresim optimise`. Its best plan is then compared with the real
plans of the top-10 classified finishers.

This is a **hindsight** backtest, and the report says so. The tyre model is
fitted on the same race's laps, so the backtest tests the optimiser and the
simulator: given the tyre behaviour seen that day, was the teams' plan close
to optimal? It does not test whether the tyre behaviour could have been
forecast before the race. That is Phase 6 (fitting on Friday practice). The
pit-loss tail and the Safety Car risk already leave the race out.

What is measured, per race (spec section 9):
  - regret: simulated race time of a real plan minus that of the
    recommendation, on the **same** simulated races (common random numbers),
    so the difference is the plans' and not the dice's. Positive means the
    team's plan was slower in our model. It is scored twice:
      * model: random Safety Cars from the hazard model (the spec's
        definition, and what the optimiser planned against);
      * replay: the race's real SC / VSC / red-flag periods in every
        simulated race. A team that pitted under a real Safety Car gets the
        cheap stop it really got, so "the team got lucky" and "the plan was
        slow" can be told apart.
  - timing (window hit): did a driver stop inside the optimiser's pit
    window for the compound sequence *that driver ran*? Judging an M-H
    driver against an H-M recommendation's window would mix "wrong
    sequence" with "wrong timing" (QA), so sequence and timing are separate:
    the window comes from the same optimiser run (its table has one row per
    sequence). Drivers whose sequence isn't in the table, or whose stop laps
    no out-lap marker confirmed, aren't judged. Per race: whether the
    baseline (most common real plan, median pit laps) is inside its window.
  - stop-count and compound-sequence agreement: the recommendation matches
    the top 10's single most common choice (a tie is "no clear majority",
    not agreement), plus the share of the top 10 on the recommended choice.
  - Regret is scored on draws independent of the ones that chose the
    recommendation (seed + SCORING_SEED_OFFSET): scoring on the same draws
    would favour the recommendation slightly (it won on exactly those
    draws: a winner's curse).

Caveats every reader should keep in mind:
  - Teams optimise finishing position (track position, traffic, rivals),
    not their own race time. A plan that is slower in a vacuum can be right
    on the day.
  - Real plans that started a stint on a used set are scored as if the set
    were new (the simulator assumes new sets), so they look a little better
    than they were. They are counted per race (n_used_sets), as are plans
    outside the optimiser's search space (a stint shorter than the minimum or
    longer than the cap: n_outside_search) and classified cars that didn't
    run the full distance (lapped: n_partial_distance; they are simulated to
    the full distance, and their stop laps are their own laps while replayed
    Safety Cars are in leader laps, so a lapped car can miss a cheap stop by
    a lap).
  - A red flag is simulated as a Safety Car; the free tyre change it gives
    every car is not modelled. Races with a red flag are flagged.
"""

from __future__ import annotations

import json
from collections import Counter
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import TYPE_CHECKING, Any

import numpy as np
import numpy.typing as npt

from tyresim.data.clean import NEUTRAL_RED
from tyresim.features.race_facts import RACE_FACTS_VERSION, RaceFacts, RealStrategy
from tyresim.models.registry import ArtifactError, load_artifact
from tyresim.models.season import (
    KIND_SEASON,
    SEASON_DEG_VERSION,
    SeasonDeg,
    season_artifact_path,
)
from tyresim.models.season_strategy import KIND_RACE_FACTS, race_facts_path
from tyresim.sim.engine import SimulationError, draw_race, simulate
from tyresim.sim.optimise import (
    OptimiseError,
    OptimiseResult,
    PitWindow,
    optimise,
    race_context,
)
from tyresim.sim.race import RaceModelError, load_race_model
from tyresim.sim.strategy import MAX_STOPS, Strategy, StrategyError, StrategySet

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    import structlog

    from tyresim.config import Settings
    from tyresim.sim.race import RaceModel

FloatArray = npt.NDArray[np.float64]

# backtest-3: season_gaps, results notes in flags, races with nothing to score skipped.
BACKTEST_VERSION = "backtest-3"
SC_SCORING = ("model", "replay")
# Regret is scored on the draws of seed + this offset, independent of the
# draws that chose the recommendation (no winner's curse).
SCORING_SEED_OFFSET = 1


def _r(x: float) -> float:
    return round(float(x), 3)


# ---------------------------------------------------------------------------
# Real plans -> simulator plans
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class RealPlan:
    """A top finisher's plan as the simulator can run it, or why it can't."""

    driver: int
    position: int | None
    n_stops: int
    family: str  # compound letters, e.g. "M-H" ("?" for an unknown compound)
    strategy: Strategy | None
    reason: str = ""  # why it can't be scored ("" if it can)
    used_sets: bool = False  # a stint started on a used set (simulated as new)
    unconfirmed_stops: bool = False  # a stop lap no out-lap marker confirmed
    partial_distance: bool = False  # classified, fewer laps than the winner (lapped or late DNF)
    problems: tuple[str, ...] = ()  # search-space rules the plan breaks (still scored)


_LETTER = {"HARD": "H", "MEDIUM": "M", "SOFT": "S"}


def real_plan(s: RealStrategy, race: RaceModel, min_stint: int = 1) -> RealPlan:
    """Turn a real strategy into a simulator plan, or say why it can't be one.

    A plan outside the optimiser's search space (a stint shorter than
    `min_stint` or longer than the cap) is still scored, with the rules it
    breaks in `problems`: it can then beat the recommendation.
    """
    family = "-".join(_LETTER.get(str(c), "?") for c in s.compounds)
    base = {
        "driver": s.driver_number,
        "position": s.position,
        "n_stops": len(s.pit_laps),
        "family": family,
        "used_sets": any(st.tyre_age_at_start > 0 for st in s.stints),
        "unconfirmed_stops": len(s.confirmed) == len(s.pit_laps) and not all(s.confirmed),
        "partial_distance": s.laps_completed < race.n_laps,
    }

    def no(reason: str) -> RealPlan:
        return RealPlan(strategy=None, reason=reason, **base)  # type: ignore[arg-type]

    if not s.finisher:
        return no(f"completed {s.laps_completed} of {race.n_laps} laps")
    if not s.all_dry:
        return no(f"ran a wet or unknown compound ({family})")
    if len(set(s.compounds)) < 2:
        return no("one dry compound only (a red-flag tyre change can allow it)")
    missing = sorted({str(c) for c in s.compounds} - set(race.compounds))
    if missing:
        return no(f"used {missing}, which the model couldn't fit at this race")
    if len(s.pit_laps) > MAX_STOPS:
        return no(f"{len(s.pit_laps)} stops (the simulator runs up to {MAX_STOPS})")
    if s.pit_laps and s.pit_laps[-1] >= race.n_laps:
        return no(f"stop on lap {s.pit_laps[-1]} of {race.n_laps}")
    try:
        plan = Strategy(tuple(str(c) for c in s.compounds), s.pit_laps)
    except StrategyError as exc:
        return no(str(exc))
    problems = tuple(plan.problems(race.n_laps, min_stint, race.caps))
    return RealPlan(strategy=plan, problems=problems, **base)  # type: ignore[arg-type]


def in_window(plan: Strategy, windows: Sequence[PitWindow]) -> bool | None:
    """Every stop inside the window for that stop.

    None when there is no window (the sequence isn't in the optimiser's
    table) or the stop counts differ.
    """
    if plan.n_stops != len(windows):
        return None
    by_stop = {w.stop: w for w in windows}
    return all(
        by_stop[k + 1].first <= lap <= by_stop[k + 1].last for k, lap in enumerate(plan.pit_laps)
    )


def agreement(value: Any, values: Sequence[Any]) -> bool | None:
    """Is `value` the single most common of `values`?

    None when there is nothing to compare or the most common choice is tied
    (no clear majority: counting a tie as agreement would let 2 of 10
    drivers "agree" when the other 8 all differ).
    """
    counts = Counter(values)
    if not counts:
        return None
    top = max(counts.values())
    modes = [v for v, n in counts.items() if n == top]
    if len(modes) > 1:
        return None
    return bool(modes[0] == value)


def share_of(value: Any, values: Sequence[Any]) -> float | None:
    return sum(v == value for v in values) / len(values) if values else None


# ---------------------------------------------------------------------------
# One race
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Regret:
    """Paired difference (plan - recommendation) over the simulated races, seconds."""

    mean: float
    p10: float
    p90: float

    @classmethod
    def of(cls, diff: FloatArray) -> Regret:
        if diff.size == 0 or not np.isfinite(diff).all():
            msg = "regret needs at least one simulated race and finite race times"
            raise BacktestError(msg)
        p10, p90 = np.quantile(diff, [0.1, 0.9])
        return cls(float(diff.mean()), float(p10), float(p90))

    def to_dict(self) -> dict[str, float]:
        return {"mean_s": _r(self.mean), "p10_s": _r(self.p10), "p90_s": _r(self.p90)}


@dataclass(frozen=True)
class ScoredPlan:
    plan: RealPlan
    regret: dict[str, Regret]  # by SC scoring mode
    window_hit: bool | None


@dataclass(frozen=True)
class RaceBacktest:
    season: int
    round: int
    race_name: str
    n_laps: int
    recommended: Strategy
    windows: tuple[PitWindow, ...]
    scored: tuple[ScoredPlan, ...]
    unscored: tuple[RealPlan, ...]
    baseline: Strategy | None
    baseline_regret: dict[str, Regret] | None
    baseline_in_window: bool | None
    n_top: int  # classified cars asked for
    sc_events: tuple[tuple[str, int, int], ...]
    flags: tuple[str, ...]
    offset_source: str
    optimise: OptimiseResult = field(repr=False)

    @property
    def top_stops(self) -> list[int]:
        return [p.plan.n_stops for p in self.scored] + [p.n_stops for p in self.unscored]

    @property
    def top_families(self) -> list[str]:
        return [p.plan.family for p in self.scored] + [p.family for p in self.unscored]

    @property
    def stop_agreement(self) -> bool | None:
        return agreement(self.recommended.n_stops, self.top_stops)

    @property
    def sequence_agreement(self) -> bool | None:
        return agreement(self.recommended.family, self.top_families)

    def counts(self) -> dict[str, int]:
        """Top-10 plans with a known bias (see the module docstring)."""
        plans = [p.plan for p in self.scored]
        return {
            "n_used_sets": sum(p.used_sets for p in plans),
            "n_unconfirmed": sum(p.unconfirmed_stops for p in plans),
            "n_partial_distance": sum(p.partial_distance for p in plans),
            "n_outside_search": sum(bool(p.problems) for p in plans),
        }

    def median_regret(self, mode: str) -> float | None:
        vals = [p.regret[mode].mean for p in self.scored]
        return float(np.median(vals)) if vals else None

    @property
    def driver_window_hits(self) -> tuple[int, int]:
        """(drivers inside their own sequence's window, drivers judged)."""
        judged = [p.window_hit for p in self.scored if p.window_hit is not None]
        return sum(judged), len(judged)

    def to_dict(self) -> dict[str, Any]:
        hits, judged = self.driver_window_hits

        def opt(x: float | None) -> float | None:
            return None if x is None else _r(x)

        return {
            "round": self.round,
            "race_name": self.race_name,
            "n_laps": self.n_laps,
            "recommended": self.recommended.label,
            "recommended_stops": self.recommended.n_stops,
            "windows": [[w.stop, w.first, w.last] for w in self.windows],
            "baseline": None if self.baseline is None else self.baseline.label,
            "baseline_regret": None
            if self.baseline_regret is None
            else {m: r.to_dict() for m, r in self.baseline_regret.items()},
            "baseline_in_window": self.baseline_in_window,
            "median_regret_s": {m: opt(self.median_regret(m)) for m in SC_SCORING},
            "stop_agreement": self.stop_agreement,
            "sequence_agreement": self.sequence_agreement,
            "stop_share": opt(share_of(self.recommended.n_stops, self.top_stops)),
            "sequence_share": opt(share_of(self.recommended.family, self.top_families)),
            **self.counts(),
            "window_hits": hits,
            "window_judged": judged,
            "n_top": self.n_top,
            "n_scored": len(self.scored),
            "top": [
                {
                    "driver": p.plan.driver,
                    "position": p.plan.position,
                    "plan": p.plan.strategy.label if p.plan.strategy else None,
                    "stops": p.plan.n_stops,
                    "regret": {m: r.to_dict() for m, r in p.regret.items()},
                    "window_hit": p.window_hit,
                    "used_sets": p.plan.used_sets,
                    "unconfirmed_stops": p.plan.unconfirmed_stops,
                    "partial_distance": p.plan.partial_distance,
                    "problems": list(p.plan.problems),
                }
                for p in self.scored
            ],
            "unscored": [
                {
                    "driver": p.driver,
                    "position": p.position,
                    "family": p.family,
                    "stops": p.n_stops,
                    "reason": p.reason,
                }
                for p in self.unscored
            ],
            "sc_events": [list(e) for e in self.sc_events],
            "flags": list(self.flags),
            "offset_source": self.offset_source,
        }


class BacktestError(RuntimeError):
    """A race can't be backtested (no recommendation, no scorable top-finisher plan)."""


def backtest_race(
    race: RaceModel, facts: RaceFacts, cfg: Settings, *, n_sims: int, seed: int
) -> RaceBacktest:
    """Recommend a plan for one race and score the top finishers' real plans against it."""
    if (race.season, race.round) != (facts.season, facts.round):
        msg = (
            f"race model is {race.season} R{race.round} but the race facts are "
            f"{facts.season} R{facts.round}"
        )
        raise BacktestError(msg)
    if not facts.has_results:
        msg = (
            f"R{facts.round} {facts.race_name}: no official classification (ingest --results-only)"
        )
        raise BacktestError(msg)
    result = optimise(
        race,
        n_sims=n_sims,
        seed=seed,
        max_stops=cfg.max_stops,
        min_stint=cfg.sim_min_stint_laps,
        n_top=cfg.n_top_strategies,
        per_family=cfg.stage1_max_per_family,
        window_tolerance_s=cfg.pit_window_tolerance_s,
        table_rows=cfg.optimise_table_rows,
        context={**race_context(race), "config_hash": cfg.config_hash()},
    )
    if not result.rows:
        msg = f"R{facts.round} {facts.race_name}: the optimiser returned no plan"
        raise BacktestError(msg)
    rec = result.rows[0].strategy
    windows = result.windows_for(rec.family)

    top = facts.top_finishers(cfg.backtest_top_n)
    flags = list(race.flags)
    if len(top) < cfg.backtest_top_n:
        flags.append(f"top_finishers_short:{len(top)}/{cfg.backtest_top_n}")
    if any(e.kind == NEUTRAL_RED for e in facts.sc_events):
        flags.append("red_flag: free tyre change not modelled")
    flags.extend(facts.notes)  # e.g. cars missing from the official classification
    plans = [real_plan(s, race, cfg.sim_min_stint_laps) for s in top]
    scorable = [p for p in plans if p.strategy is not None]
    unscored = tuple(p for p in plans if p.strategy is None)
    if not scorable:
        # A race with nothing to score would count as "backtested" while
        # adding nothing to the regret medians: skip it with the reason.
        why = "; ".join(f"#{p.driver}: {p.reason}" for p in unscored) or "no classified cars"
        msg = f"R{facts.round} {facts.race_name}: no top-finisher plan can be scored ({why})"
        raise BacktestError(msg)

    # One set of plans, deduplicated, simulated on common draws per mode.
    unique: list[Strategy] = [rec]
    for s in [*(p.strategy for p in scorable), race.baseline]:
        if s is not None and s not in unique:
            unique.append(s)
    pset = StrategySet.from_strategies(unique, race.compounds, race.n_laps)
    score_seed = seed + SCORING_SEED_OFFSET
    times = {m: simulate(race, pset, draw_race(race, n_sims, score_seed, m)) for m in SC_SCORING}

    def regret(s: Strategy) -> dict[str, Regret]:
        i = unique.index(s)
        try:
            return {m: Regret.of(times[m][i] - times[m][0]) for m in SC_SCORING}
        except BacktestError as exc:
            msg = f"R{facts.round} {facts.race_name}, plan {s.label}: {exc}"
            raise BacktestError(msg) from exc

    def timing(p: RealPlan) -> bool | None:
        # The window of the sequence the driver ran (None if it isn't in the
        # table); stop laps no out-lap marker confirmed aren't judged.
        if p.strategy is None or p.unconfirmed_stops:
            return None
        return in_window(p.strategy, result.windows_for(p.strategy.family))

    scored = tuple(
        ScoredPlan(p, regret(p.strategy), timing(p)) for p in scorable if p.strategy is not None
    )
    base = race.baseline
    return RaceBacktest(
        season=race.season,
        round=race.round,
        race_name=race.race_name,
        n_laps=race.n_laps,
        recommended=rec,
        windows=windows,
        scored=scored,
        unscored=unscored,
        baseline=base,
        baseline_regret=None if base is None else regret(base),
        baseline_in_window=None
        if base is None
        else in_window(base, result.windows_for(base.family)),
        n_top=cfg.backtest_top_n,
        sc_events=tuple((e.kind, e.start_lap, e.end_lap) for e in facts.sc_events),
        flags=tuple(dict.fromkeys(flags)),
        offset_source=race.offset_source,
        optimise=result,
    )


# ---------------------------------------------------------------------------
# Season summary
# ---------------------------------------------------------------------------


def summarise(races: Sequence[RaceBacktest], tolerance_s: float) -> dict[str, Any]:
    """Season-level numbers for one variant (all computed from the per-race rows)."""

    def share(flags: Sequence[bool | None]) -> dict[str, Any]:
        judged = [f for f in flags if f is not None]
        return {
            "hits": sum(judged),
            "judged": len(judged),
            "rate": _r(sum(judged) / len(judged)) if judged else None,
        }

    out: dict[str, Any] = {"n_races": len(races)}
    for mode in SC_SCORING:
        med = [m for r in races if (m := r.median_regret(mode)) is not None]
        out[f"regret_{mode}"] = {
            "races": len(med),
            "median_s": _r(float(np.median(med))) if med else None,
            "mean_s": _r(float(np.mean(med))) if med else None,
            "within_tolerance": share([m <= tolerance_s for m in med]),
        }
    hits = sum(r.driver_window_hits[0] for r in races)
    judged = sum(r.driver_window_hits[1] for r in races)
    out["window_hit_drivers"] = {
        "hits": hits,
        "judged": judged,
        "rate": _r(hits / judged) if judged else None,
    }
    out["window_hit_baseline"] = share([r.baseline_in_window for r in races])
    out["stop_agreement"] = share([r.stop_agreement for r in races])
    out["sequence_agreement"] = share([r.sequence_agreement for r in races])
    out["stop_ties"] = sum(r.stop_agreement is None and bool(r.top_stops) for r in races)
    out["sequence_ties"] = sum(r.sequence_agreement is None and bool(r.top_families) for r in races)
    totals = Counter[str]()
    for r in races:
        totals.update(r.counts())
    out["biased_plans"] = dict(sorted(totals.items()))
    out["recommended_stops"] = dict(
        sorted(Counter(str(r.recommended.n_stops) for r in races).items())
    )
    out["tolerance_s"] = tolerance_s
    return out


def backtest_json(payload: dict[str, Any]) -> str:
    """Canonical JSON (sorted keys, no NaN): a re-run must be byte-identical."""
    return json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n"


# ---------------------------------------------------------------------------
# A whole season, with and without the soft-bias fix
# ---------------------------------------------------------------------------

# The two variants the report compares (ADR 0010): the optimiser with the
# pooled fresh-tyre gaps and the order guard, and with the race's raw offsets.
VARIANTS: Mapping[str, Mapping[str, bool]] = MappingProxyType(
    {
        "fix_on": MappingProxyType({"sim_pool_offsets": True, "sim_offset_order_guard": True}),
        "fix_off": MappingProxyType({"sim_pool_offsets": False, "sim_offset_order_guard": False}),
    }
)


def _check_variant_keys() -> None:
    # Settings ignores unknown keys, so a misspelt switch would make the two
    # variants identical without any error: check the names once, at import.
    from tyresim.config import Settings

    unknown = {k for o in VARIANTS.values() for k in o} - set(Settings.model_fields)
    if unknown:
        msg = f"backtest VARIANTS name unknown settings: {sorted(unknown)}"
        raise RuntimeError(msg)


_check_variant_keys()


def default_variant(cfg: Settings) -> str:
    """The variant whose switches match the current config (what `optimise` runs)."""
    for name, switches in VARIANTS.items():
        if all(getattr(cfg, k) == v for k, v in switches.items()):
            return name
    msg = (
        "sim_pool_offsets and sim_offset_order_guard must be both on or both off to name the "
        "default backtest variant"
    )
    raise BacktestError(msg)


@dataclass(frozen=True)
class SeasonBacktest:
    season: int
    seed: int
    n_sims: int
    races: dict[str, tuple[RaceBacktest, ...]]  # by variant
    skipped: dict[int, str]  # round -> why it wasn't backtested
    season_gaps: tuple[dict[str, Any], ...] = ()  # what the fix pools towards (ADR 0010)

    def to_dict(self, cfg: Settings) -> dict[str, Any]:
        return {
            "version": BACKTEST_VERSION,
            "default_variant": default_variant(cfg),
            "season": self.season,
            "seed": self.seed,
            "n_sims": self.n_sims,
            "config_hash": cfg.config_hash(),
            "top_n": cfg.backtest_top_n,
            "kind": "hindsight: each race's own fitted tyre model (see eval/backtest.py)",
            "variants": {
                v: {
                    "settings": dict(VARIANTS[v]),
                    "summary": summarise(rs, cfg.backtest_regret_tolerance_s),
                    "races": [r.to_dict() for r in rs],
                }
                for v, rs in self.races.items()
            },
            "skipped": {str(k): v for k, v in sorted(self.skipped.items())},
            "season_gaps": list(self.season_gaps),
        }


def backtest_season(
    season: int,
    cfg: Settings,
    log: structlog.BoundLogger,
    *,
    rounds: Sequence[int] | None = None,
    n_sims: int | None = None,
    seed: int | None = None,
) -> SeasonBacktest:
    """Backtest every dry race of a season that has race facts, in both variants.

    A race is skipped (with the reason) when it was wet, has no official
    classification, or its artifacts can't build a race model (no
    degradation or pit-loss model, stale artifacts). A race is kept only if
    both variants ran, so the two summaries cover the same races.
    """
    paths = sorted((cfg.artifacts_dir / "race" / str(season)).glob("r??.joblib"))
    if not paths:
        msg = f"no race facts for {season}; run `tyresim fit --season {season}` first"
        raise BacktestError(msg)
    shown = default_variant(cfg)  # fail before minutes of work, not after the first race
    gaps = season_gaps(cfg, season, log)  # an outdated season artifact fails here too
    used_sims = cfg.n_sims if n_sims is None else n_sims
    used_seed = cfg.random_seed if seed is None else seed
    wanted = set(rounds) if rounds is not None else None
    variant_cfg = {v: cfg.with_overrides(**o) for v, o in VARIANTS.items()}
    kept: dict[str, list[RaceBacktest]] = {v: [] for v in VARIANTS}
    skipped: dict[int, str] = {}
    for path in paths:
        rnd = int(path.stem[1:])
        if wanted is not None and rnd not in wanted:
            continue
        try:
            facts, _ = load_artifact(
                race_facts_path(cfg.artifacts_dir, season, rnd), KIND_RACE_FACTS, RaceFacts
            )
        except ArtifactError as exc:
            skipped[rnd] = str(exc)
            continue
        if getattr(facts, "version", None) != RACE_FACTS_VERSION:
            skipped[rnd] = (
                f"race facts are version {getattr(facts, 'version', None)}, this code reads "
                f"{RACE_FACTS_VERSION}; run `tyresim fit --season {season} --models race,pit`"
            )
            continue
        if not facts.dry:
            skipped[rnd] = "wet race (the simulator covers dry races only)"
            continue
        if not facts.has_results:
            skipped[rnd] = "no official classification; run `tyresim ingest --results-only`"
            continue
        done: dict[str, RaceBacktest] = {}
        failed: dict[str, str] = {}
        for v, vcfg in variant_cfg.items():
            try:
                race = load_race_model(season, str(rnd), vcfg)
                done[v] = backtest_race(race, facts, vcfg, n_sims=used_sims, seed=used_seed)
            except (
                RaceModelError,
                BacktestError,
                OptimiseError,
                SimulationError,
                StrategyError,
            ) as exc:
                failed[v] = f"{type(exc).__name__}: {exc}"
        if failed:
            # Both variants must cover the same races, so one failure drops the
            # race from both. Say whether the cause depends on the variant.
            reasons = set(failed.values())
            if len(failed) == len(variant_cfg) and len(reasons) == 1:
                skipped[rnd] = f"both variants: {reasons.pop()}"
            else:
                skipped[rnd] = "; ".join(f"{v}: {why}" for v, why in failed.items())
        if rnd in skipped:
            log.warning("backtest_skipped", season=season, round=rnd, reason=skipped[rnd])
            continue
        for v, r in done.items():
            kept[v].append(r)
        on = done[shown]
        log.info(
            "backtested",
            season=season,
            round=rnd,
            recommended=on.recommended.label,
            median_regret_model=on.median_regret("model"),
            scored=len(on.scored),
        )
    if wanted is not None:
        missing = sorted(wanted - {int(p.stem[1:]) for p in paths})
        for rnd in missing:
            skipped[rnd] = "no race facts for this round"
    return SeasonBacktest(
        season,
        used_seed,
        used_sims,
        {v: tuple(rs) for v, rs in kept.items()},
        skipped,
        gaps,
    )


def season_gaps(
    cfg: Settings, season: int, log: structlog.BoundLogger | None = None
) -> tuple[dict[str, Any], ...]:
    """The season's fresh-tyre gaps per C-number pair, as the fix uses them.

    Published with the backtest so the numbers ADR 0010 quotes come from a
    pipeline output. Empty when the season artifact is missing (the fix-on
    variant then refuses to run anyway); a broken or outdated artifact is an
    error, so the report never shows "none" for gaps it couldn't read.
    """
    path = season_artifact_path(cfg.artifacts_dir, season)
    if not path.exists():
        if log is not None:
            log.warning("season_gaps_missing", season=season, path=str(path))
        return ()
    try:
        deg, meta = load_artifact(path, KIND_SEASON, SeasonDeg)
    except ArtifactError as exc:
        msg = f"{season} season degradation artifact is unreadable ({exc})"
        raise BacktestError(msg) from exc
    if meta.model_version != SEASON_DEG_VERSION:
        msg = (
            f"{season} season degradation artifact is {meta.model_version}, this code reads "
            f"{SEASON_DEG_VERSION}; run `tyresim fit --season {season} --models deg`"
        )
        raise BacktestError(msg)
    return tuple(
        {
            "c_pair": [ch, cs],
            "n_races": len(g.races),
            "season_mean_s": _r(g.season_mean),
            "tau2": None if not g.pooled else _r(g.tau2),
            "pooled": g.pooled,
            "inverted": g.pooled and g.inverted,
        }
        for (ch, cs), g in sorted(deg.gaps.items())
    )
