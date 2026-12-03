"""
Everything the simulator needs about one race, assembled from saved artifacts.

The simulator never reads the data layer or calls an API: a RaceModel is
built only from the artifacts `tyresim fit` saved (degradation, pit loss,
race facts of every season), which is also what the Streamlit app ships.

Choices made here, and why:
  - Lap-time parameters come from the race's 200 bootstrap draws, so every
    simulated race uses one plausible set of (fuel slope, tyre slopes,
    warm-up, cliff) that belong together; that is the epistemic uncertainty
    ("the tyres might wear a bit faster than we think").
  - Each compound's slope is moved to its partially pooled value (season
    average for the same C-number, weighted by how precise this race was)
    when the season artifact has one; otherwise the race's own draws.
  - The simulated car is the field's median car by default (per draw, the
    median of the driver effects). Pace offsets don't change which plan is
    fastest; they only shift the totals. `driver` picks a real car (its
    pace and its own lap-to-lap noise).
  - Compounds the degradation model couldn't fit at this race ("thin":
    too few clean laps) are left out of the strategy search and listed:
    thin data there usually means teams judged that tyre uncompetitive.
  - Fresh-tyre offsets (ADR 0010, off by default): the gap between adjacent
    compounds can be shrunk towards the season gap for the same C-number
    pair (sim_pool_offsets), and an order guard can force soft <= medium <=
    hard when new (sim_offset_order_guard). Both are off by default because
    the backtest found they didn't improve agreement with the teams.
  - The race's real Safety Car periods (sc_events) are carried for the
    "replay" Safety Car mode, which the backtest uses to separate a team's
    Safety Car luck from its plan (ADR 0011).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING

import numpy as np
import numpy.typing as npt

from tyresim.features.race_facts import RACE_FACTS_VERSION, RaceFacts, ScEvent
from tyresim.models.degradation import DegFit
from tyresim.models.pit_loss import (
    PitLossModel,
    neutral_multipliers,
    pit_model_problem,
    slow_stop_tail,
)
from tyresim.models.pooling import (
    adjacent_pairs,
    order_guard,
    shrink_draws,
    shrink_gap_draws,
)
from tyresim.models.registry import ArtifactError, load_artifact, load_meta
from tyresim.models.safety_car import ScHazard, estimate_hazard
from tyresim.models.season import (
    KIND_RACE,
    KIND_SEASON,
    SEASON_DEG_VERSION,
    SeasonDeg,
    matches_circuit,
    race_artifact_path,
    season_artifact_path,
)
from tyresim.models.season_strategy import (
    KIND_PIT_LOSS,
    KIND_RACE_FACTS,
    combined_hash,
    load_all_race_facts,
    load_pit_models,
    pit_loss_path,
    race_facts_path,
)
from tyresim.sim.strategy import Strategy, StrategyError

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence
    from pathlib import Path

    from tyresim.config import Settings

FloatArray = npt.NDArray[np.float64]


class RaceModelError(RuntimeError):
    """The race can't be simulated (missing or unusable artifacts)."""


@dataclass(frozen=True)
class LapModel:
    """Lap-time parameters for one car, one row per bootstrap draw.

    lap = base + gamma*lap_number + offset[c] + beta[c]*age
          + warmup[c]*warm(laps_in_stint, stint) + cliff[c]*max(0, age - cliff_age[c])^2
    Compounds without a warm-up or cliff term have 0 there (and an infinite
    cliff age). The reference compound's offset is 0.
    """

    compounds: tuple[str, ...]
    base: FloatArray  # (D,) intercept + the car's pace offset
    gamma: FloatArray  # (D,)
    offset: FloatArray  # (D, C)
    beta: FloatArray  # (D, C)
    warmup: FloatArray  # (D, C)
    cliff: FloatArray  # (D, C)
    cliff_age: FloatArray  # (C,)
    warmup_laps: int
    sigma: float  # lap-to-lap noise of this car

    @property
    def n_draws(self) -> int:
        return int(self.base.shape[0])

    def mean(self) -> LapModel:
        """One-draw model of the mean parameters (the deterministic screen)."""
        return LapModel(
            self.compounds,
            self.base.mean(keepdims=True),
            self.gamma.mean(keepdims=True),
            self.offset.mean(axis=0, keepdims=True),
            self.beta.mean(axis=0, keepdims=True),
            self.warmup.mean(axis=0, keepdims=True),
            self.cliff.mean(axis=0, keepdims=True),
            self.cliff_age,
            self.warmup_laps,
            self.sigma,
        )


@dataclass(frozen=True)
class PitParams:
    """How a simulated stop's cost is drawn (see models/pit_loss.py)."""

    median_s: float  # this race's median green loss
    median_se_s: float  # its standard error (sampled once per simulated race)
    sigma_s: float  # stop-to-stop spread of an ordinary stop
    p_slow: float
    slow_threshold_s: float
    slow_mean_excess_s: float
    multiplier: Mapping[str, float]  # SC / VSC: share of the green loss
    sources: Mapping[str, str]

    @property
    def expected_green_s(self) -> float:
        return self.median_s + self.p_slow * (self.slow_threshold_s + self.slow_mean_excess_s)


@dataclass(frozen=True)
class RaceModel:
    season: int
    round: int
    race_name: str
    venue: str | None
    n_laps: int
    lap: LapModel
    pit: PitParams
    hazard: ScHazard
    caps: Mapping[str, int]  # longest stint per modelled compound
    baseline: Strategy | None
    baseline_note: str  # why there is no baseline, or "" if there is one
    excluded_compounds: Mapping[str, str]  # dry compounds left out, and why
    beta_source: str
    driver: int | None  # None: the median car
    provenance: Mapping[str, str] = field(default_factory=dict)  # artifact payload hashes
    flags: tuple[str, ...] = ()
    # The race's real SC / VSC / red-flag periods (sc_mode="replay", ADR 0011).
    sc_events: tuple[ScEvent, ...] = ()
    # How the fresh-tyre offsets were set (ADR 0010); adjust_offsets writes the real text.
    offset_source: str = "gaps: race only (pooling off); order guard off"
    # Per compound: share of draws the physical-order guard changed.
    offset_guard: Mapping[str, float] = field(default_factory=dict)

    @property
    def compounds(self) -> tuple[str, ...]:
        return self.lap.compounds


# ---------------------------------------------------------------------------
# Building the lap model
# ---------------------------------------------------------------------------


def _pooled_betas(
    fit: DegFit, beta: FloatArray, season_deg: SeasonDeg | None
) -> tuple[FloatArray, str]:
    """Move each compound's slope draws to their partially pooled value."""
    if season_deg is None:
        return beta, "race only (no season artifact to pool with)"
    out = beta.copy()
    moved: list[str] = []
    for j, c in enumerate(fit.spec.compounds):
        c_number = fit.c_numbers.get(c)
        pooled = season_deg.pooled.get(c_number) if c_number is not None else None
        slope = pooled.for_round(fit.round) if pooled is not None and pooled.pooled else None
        if slope is not None:
            out[:, j] = shrink_draws(beta[:, j], slope)
            moved.append(f"{c} (w={slope.weight:.2f})")
    source = ("partially pooled: " + ", ".join(moved)) if moved else "race only (nothing to pool)"
    return out, source


def lap_model(
    fit: DegFit, *, driver: int | None = None, season_deg: SeasonDeg | None = None
) -> tuple[LapModel, str]:
    """Per-draw lap parameters for one car from a degradation fit."""
    spec, draws = fit.spec, fit.draws
    names = spec.param_names

    def col(name: str) -> FloatArray:
        out: FloatArray = draws[:, names.index(name)].astype(np.float64)
        return out

    zeros = np.zeros(draws.shape[0], dtype=np.float64)
    effects = np.column_stack([zeros, *(col(f"driver:{d}") for d in spec.drivers[1:])])
    if driver is None:
        car = np.median(effects, axis=1)
        sigma = fit.sigma_pooled
    else:
        if driver not in spec.drivers:
            msg = f"car {driver} isn't in the R{fit.round} model (cars: {list(spec.drivers)})"
            raise RaceModelError(msg)
        car = effects[:, spec.drivers.index(driver)]
        sigma = fit.sigma_by_driver.get(driver, fit.sigma_pooled)

    def per_compound(prefix: str, present: Sequence[bool]) -> FloatArray:
        return np.column_stack(
            [
                col(f"{prefix}:{c}") if ok else zeros
                for c, ok in zip(spec.compounds, present, strict=True)
            ]
        )

    compounds = spec.compounds
    offset = per_compound("offset", [c != compounds[0] for c in compounds])
    beta = per_compound("beta", [True] * len(compounds))
    warm = per_compound("warmup", [spec.forms[c].warmup for c in compounds])
    cliff = per_compound("cliff", [spec.forms[c].cliff_age is not None for c in compounds])
    cliff_age = np.array(
        [
            spec.forms[c].cliff_age if spec.forms[c].cliff_age is not None else np.inf
            for c in compounds
        ],
        dtype=np.float64,
    )
    beta, source = _pooled_betas(fit, beta, season_deg)
    base = col("intercept") + car
    gamma = col("gamma") if spec.progress else zeros
    return (
        LapModel(
            compounds, base, gamma, offset, beta, warm, cliff, cliff_age, spec.warmup_laps, sigma
        ),
        source,
    )


@dataclass(frozen=True)
class OffsetAdjustment:
    """Fresh-tyre offsets after the soft-bias fix, and what it did."""

    offset: FloatArray  # (D, C)
    source: str
    guard_share: Mapping[str, float]  # compound -> share of draws the guard changed
    # C-number pairs whose season average gap is inverted, so not pooled ("C3->C4")
    inverted_pairs: tuple[str, ...] = ()


def adjust_offsets(
    fit: DegFit,
    offset: FloatArray,
    season_deg: SeasonDeg | None,
    *,
    pool: bool,
    guard: bool,
    searched: Sequence[str] | None = None,
) -> OffsetAdjustment:
    """Apply the soft-bias fix (ADR 0010) to a race's fresh-tyre offset draws.

    1. pool: each neighbouring gap (softer minus harder) is moved to its
       partially pooled value for that C-number pair, and the offsets are
       rebuilt from the hardest compound (0) outwards. A gap without a
       season estimate keeps the race's own draws, and so does a pair whose
       season average is itself inverted (softer slower when new): pooling
       towards it would push correctly ordered races into the wrong order
       (owner decision 2026-11-27; reported in inverted_pairs).
    2. guard: per draw, a softer compound may not be slower than a harder
       one when fresh (least-squares projection, models.pooling.order_guard),
       among the `searched` compounds only (default: all), anchored on the
       hardest of them. A compound left out of the search (no stint cap)
       can't move the gaps between the ones that are searched.
    """
    out = offset.copy()
    parts: list[str] = []
    inverted: list[str] = []
    if pool and season_deg is not None and season_deg.gaps:
        moved: list[str] = []
        for k, harder, softer in adjacent_pairs(fit):
            ch, cs = fit.c_numbers.get(harder), fit.c_numbers.get(softer)
            pooled = season_deg.gaps.get((ch, cs)) if ch is not None and cs is not None else None
            if pooled is not None and pooled.pooled and pooled.inverted:
                inverted.append(f"C{ch}->C{cs}")
                pooled = None
            gap = pooled.for_round(fit.round) if pooled is not None and pooled.pooled else None
            raw = offset[:, k] - offset[:, k - 1]
            new = shrink_gap_draws(raw, gap) if gap is not None else raw
            out[:, k] = out[:, k - 1] + new
            if gap is not None:
                moved.append(f"{softer} vs {harder} (w={gap.weight:.2f})")
        parts.append("gaps pooled: " + ", ".join(moved) if moved else "gaps: race only")
        if inverted:
            parts.append("not pooled (season average inverted): " + ", ".join(inverted))
    elif pool:
        parts.append("gaps: race only (no season gaps to pool with)")
    else:
        parts.append("gaps: race only (pooling off)")
    shares: dict[str, float] = {}
    if guard:
        comps = fit.spec.compounds
        cols = [i for i, c in enumerate(comps) if searched is None or c in searched]
        if cols:
            sub = out[:, cols]
            guarded, moved_share = order_guard(sub - sub[:, :1])
            out[:, cols] = guarded + sub[:, :1]
            shares = {comps[i]: float(x) for i, x in zip(cols, moved_share, strict=True)}
        changed = [f"{c} {x:.0%}" for c, x in shares.items() if x > 0]
        if not cols:
            parts.append("order guard: no searched compound to check")
        elif changed:
            parts.append("order guard changed " + ", ".join(changed))
        else:
            parts.append("order guard: no change")
    else:
        parts.append("order guard off")
    return OffsetAdjustment(out, "; ".join(parts), shares, tuple(inverted))


def pit_params(
    model: PitLossModel, season_models: Sequence[PitLossModel], cfg: Settings
) -> PitParams:
    """This race's pit-loss core plus the season tail and SC/VSC multipliers,
    both estimated without this race."""
    exclude = (model.season, model.round)
    tail = slow_stop_tail(season_models, cfg, exclude)
    mults = neutral_multipliers(season_models, cfg, exclude)
    return PitParams(
        median_s=model.green_median,
        median_se_s=model.green_median_se,
        sigma_s=model.green_sigma,
        p_slow=tail.p_slow,
        slow_threshold_s=tail.threshold_s,
        slow_mean_excess_s=tail.mean_excess_s,
        multiplier={k: m.value for k, m in mults.items()},
        sources={
            "core": f"this race ({model.n_green} green stops)",
            "tail": tail.source,
            **{f"multiplier:{k}": m.source for k, m in mults.items()},
        },
    )


# ---------------------------------------------------------------------------
# Loading a race
# ---------------------------------------------------------------------------


def find_round(artifacts_dir: Path, season: int, circuit: str) -> tuple[int, str]:
    """(round, race name) of the one race `circuit` names (number or part of the name)."""
    paths = sorted((artifacts_dir / "race" / str(season)).glob("r??.joblib"))
    if not paths:
        msg = f"no race facts for {season}; run `tyresim fit --season {season}` first"
        raise RaceModelError(msg)
    names: dict[int, str] = {}
    for p in paths:
        try:
            names[int(p.stem[1:])] = str(load_meta(p).race_name)
        except ArtifactError as exc:
            raise RaceModelError(str(exc)) from exc
    if not circuit.strip():
        msg = "--circuit can't be empty"
        raise RaceModelError(msg)
    hits = [r for r, n in names.items() if matches_circuit(n, r, circuit)]
    if len(hits) != 1:
        options = ", ".join(f"R{r} {names[r]}" for r in (hits or sorted(names)))
        what = "several races" if hits else "no race"
        msg = f"--circuit {circuit!r} matches {what} in {season} ({options})"
        raise RaceModelError(msg)
    return hits[0], names[hits[0]]


def _load[T](path: Path, kind: str, cls: type[T], missing: str) -> T:
    if not path.exists():
        raise RaceModelError(missing)
    try:
        obj, _ = load_artifact(path, kind, cls)
    except ArtifactError as exc:
        raise RaceModelError(str(exc)) from exc
    return obj


def _baseline(facts: RaceFacts, compounds: Sequence[str]) -> tuple[Strategy | None, str]:
    if facts.baseline is None:
        return None, "no finisher ran an all-dry two-compound plan"
    missing = [c for c in facts.baseline.compounds if c not in compounds]
    if missing:
        return None, f"the real plan used {missing}, which the model couldn't fit here"
    try:
        plan = Strategy(facts.baseline.compounds, facts.baseline.pit_laps)
    except StrategyError as exc:
        return None, str(exc)
    if plan.pit_laps and plan.pit_laps[-1] >= facts.n_laps:
        return None, f"real pit lap {plan.pit_laps[-1]} isn't before the {facts.n_laps}-lap flag"
    return plan, ""


def build_race_model(
    *,
    fit: DegFit,
    facts: RaceFacts,
    history: Sequence[RaceFacts],
    pit_model: PitLossModel,
    season_pit: Sequence[PitLossModel],
    season_deg: SeasonDeg | None,
    cfg: Settings,
    driver: int | None = None,
    provenance: Mapping[str, str] | None = None,
    extra_flags: Sequence[str] = (),
) -> RaceModel:
    """A RaceModel from already-loaded pieces (also used by tests).

    Refuses (RaceModelError) a wet race, race facts of another version, a
    pit-loss model the current config can't use (too few stops, an
    implausible median, other version or slow-stop threshold) and any
    non-finite parameter, rather than simulate something that only looks
    right.
    """
    label = f"R{facts.round} {facts.race_name}"
    if facts.version != RACE_FACTS_VERSION:
        msg = (
            f"{label}: race facts are version {facts.version}, this code reads "
            f"{RACE_FACTS_VERSION}; run `tyresim fit --season {facts.season} --models race,pit`"
        )
        raise RaceModelError(msg)
    if not facts.dry:
        msg = f"{label} was a wet race; the simulator covers dry races only"
        raise RaceModelError(msg)
    problem = pit_model_problem(pit_model, cfg)
    if problem is not None:
        raise RaceModelError(f"{label}: {problem}")
    lap, beta_source = lap_model(fit, driver=driver, season_deg=season_deg)
    excluded = {
        c: f"only {fit.n_laps.get(c, 0)} clean laps from {fit.n_stints.get(c, 0)} stints"
        for c in fit.thin_compounds
    }
    # A compound is only searched up to the tyre lives seen at this race;
    # without an observed cap (or with one shorter than the shortest stint)
    # it is left out and listed, never given the hard cap silently.
    caps: dict[str, int] = {}
    for c in lap.compounds:
        cap = facts.stint_cap(c)
        if cap is None:
            excluded[c] = "no observed stints to cap its stint length"
        elif min(cap, cfg.stint_max_laps_cap) < cfg.sim_min_stint_laps:
            excluded[c] = f"stint cap {cap} laps < the {cfg.sim_min_stint_laps}-lap minimum stint"
        else:
            caps[c] = min(cap, cfg.stint_max_laps_cap)
    adj = adjust_offsets(
        fit,
        lap.offset,
        season_deg,
        pool=cfg.sim_pool_offsets,
        guard=cfg.sim_offset_order_guard,
        searched=tuple(caps),
    )
    lap = replace(lap, offset=adj.offset)
    guard_flags = [
        f"offset_order_guard:{c}:{share:.2f}"
        for c, share in adj.guard_share.items()
        if share > cfg.sim_offset_guard_flag_share
    ] + [f"season_gap_inverted:{pair}" for pair in adj.inverted_pairs]
    hazard = estimate_hazard(
        history, season=facts.season, round_num=facts.round, venue=facts.venue, cfg=cfg
    )
    baseline, note = _baseline(facts, lap.compounds)
    pit = pit_params(pit_model, season_pit, cfg)
    _require_finite(label, lap, pit, hazard)
    flags = (
        *extra_flags,
        *guard_flags,
        *(f.code for f in pit_model.flags),
        *(f.code for f in hazard.flags),
    )
    return RaceModel(
        season=facts.season,
        round=facts.round,
        race_name=facts.race_name,
        venue=facts.venue,
        n_laps=facts.n_laps,
        lap=lap,
        pit=pit,
        hazard=hazard,
        caps=caps,
        baseline=baseline,
        baseline_note=note,
        excluded_compounds=excluded,
        beta_source=beta_source,
        driver=driver,
        provenance=dict(provenance or {}),
        flags=tuple(dict.fromkeys(flags)),
        sc_events=facts.sc_events,
        offset_source=adj.source,
        offset_guard=adj.guard_share,
    )


def _require_finite(label: str, lap: LapModel, pit: PitParams, hazard: ScHazard) -> None:
    """Refuse a model with any NaN or infinite input (a NaN sigma, a broken
    bootstrap draw): it would turn every race time into NaN downstream."""
    arrays = {
        "base": lap.base,
        "gamma": lap.gamma,
        "offset": lap.offset,
        "beta": lap.beta,
        "warmup": lap.warmup,
        "cliff": lap.cliff,
    }
    numbers = {
        "lap sigma": lap.sigma,
        "pit median": pit.median_s,
        "pit median SE": pit.median_se_s,
        "pit sigma": pit.sigma_s,
        "P(slow stop)": pit.p_slow,
        "slow-stop excess": pit.slow_mean_excess_s,
        **{f"pit multiplier {k}": v for k, v in pit.multiplier.items()},
        **{f"SC rate {k}": v for k, v in hazard.rate.items()},
        **{f"lap factor {k}": v for k, v in hazard.lap_factor.items()},
        "P(lap-1 SC)": hazard.p_lap1,
    }
    bad = [n for n, a in arrays.items() if not np.isfinite(a).all()]
    bad += [n for n, v in numbers.items() if not math.isfinite(v)]
    if bad:
        msg = f"{label}: non-finite model input(s) {bad}; check the artifacts' flags and refit"
        raise RaceModelError(msg)


def load_race_model(
    season: int, circuit: str, cfg: Settings, *, driver: int | None = None
) -> RaceModel:
    """Load every artifact a race needs and build its RaceModel."""
    art = cfg.artifacts_dir
    round_num, name = find_round(art, season, circuit)
    label = f"{season} R{round_num} {name}"
    deg_path = race_artifact_path(art, season, round_num)
    fit = _load(
        deg_path,
        KIND_RACE,
        DegFit,
        f"{label} has no degradation model (see reports/deg/{season}/report.md for why)",
    )
    facts = _load(
        race_facts_path(art, season, round_num),
        KIND_RACE_FACTS,
        RaceFacts,
        f"{label} has no race facts; run `tyresim fit --season {season} --models race`",
    )
    pit_path = pit_loss_path(art, season, round_num)
    pit_model = _load(
        pit_path,
        KIND_PIT_LOSS,
        PitLossModel,
        f"{label} has no pit-loss model; run `tyresim fit --season {season} --models pit`",
    )
    season_path = season_artifact_path(art, season)
    season_deg = None
    if season_path.exists():
        try:
            season_deg, season_meta = load_artifact(season_path, KIND_SEASON, SeasonDeg)
        except ArtifactError as exc:
            raise RaceModelError(str(exc)) from exc
        if season_meta.model_version != SEASON_DEG_VERSION:
            msg = (
                f"{season} season degradation artifact is {season_meta.model_version}, this code "
                f"reads {SEASON_DEG_VERSION}; run `tyresim fit --season {season} --models deg`"
            )
            raise RaceModelError(msg)
    if cfg.sim_pool_offsets and season_deg is None:
        # Without this, "fix on" would quietly run unpooled and still be
        # labelled "pooled gaps" in the backtest report.
        msg = (
            f"sim_pool_offsets is on but {season} has no season degradation artifact; "
            f"run `tyresim fit --season {season} --models deg`"
        )
        raise RaceModelError(msg)
    try:
        history = load_all_race_facts(art)
        season_pit = load_pit_models(art, season)
        deg_meta = load_meta(deg_path)
        pit_meta = load_meta(pit_path)
        facts_meta = load_meta(race_facts_path(art, season, round_num))
        provenance = {
            "deg": deg_meta.payload_sha256[:12],
            "pit": pit_meta.payload_sha256[:12],
            "race_facts": facts_meta.payload_sha256[:12],
            "deg_git_sha": deg_meta.git_sha,
        }
    except ArtifactError as exc:
        raise RaceModelError(str(exc)) from exc
    # Pit loss is measured against the degradation model's laps and the race
    # facts' stops (ADR 0009): after refitting either, the old pit-loss model
    # no longer matches.
    expected = combined_hash(deg_meta.data_hash, deg_meta.payload_sha256, facts_meta.payload_sha256)
    if pit_meta.data_hash != expected:
        msg = (
            f"{label}: the pit-loss model was measured against other degradation or race-facts "
            f"artifacts (stale); run `tyresim fit --season {season} --models pit`"
        )
        raise RaceModelError(msg)
    return build_race_model(
        fit=fit,
        facts=facts,
        history=history,
        pit_model=pit_model,
        season_pit=season_pit,
        season_deg=season_deg,
        cfg=cfg,
        driver=driver,
        provenance=provenance,
        extra_flags=deg_meta.flags,
    )
