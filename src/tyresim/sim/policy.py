"""
Reactive Safety Car policies: "box under the Safety Car" rules, evaluated as policies.

Plain-language why: a fixed plan ("M-28-H") stops on lap 28 whatever
happens. A real pit wall reacts: if a Safety Car (SC) comes out on lap 22,
the car pits *now*, because a stop while the field is neutralised costs
less (under an SC about 40 % of a normal stop, an assumed config value;
under a VSC 57-84 %, estimated from the data). Whether that is worth it depends on when the SC
comes: too early and the next stint gets too long for the tyre. So the
question is not "which plan?" but "which plan, plus which reaction rule?",
and the rule has to be judged over many simulated races, most of which have
no SC in the window at all (PROJECT_SPEC §4, stretch item 1).

A policy (ScPolicy) is a fixed plan plus a reaction rule:

  - window [a, b] and trigger kinds ({SC} or {SC, VSC});
  - the first neutralisation *deployment* (a lap where the trigger state
    begins) on a lap t in [a, b] at which reacting is allowed, moves the
    plan's next stop to lap t. The in-lap is then neutralised, so the
    engine charges the cheaper SC / VSC stop;
  - "allowed" means the moved plan still obeys every rule (minimum stint,
    compound caps); otherwise the policy ignores that lap;
  - one reaction per race; compounds and later stops don't change.

How it is evaluated without leaving the vectorised engine: within one base
plan a policy can only ever produce a small set of fixed plans, the base or
the base with its next stop moved to some lap t (at most one variant per
lap, where the move is legal). All variants are simulated with the usual
common random numbers, and each simulated race then just picks the variant
its own Safety Car timeline leads to. Every window [a, b] can be scored
from the same simulated times.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Any

import numpy as np
import numpy.typing as npt

from tyresim.data.clean import NEUTRAL_SC, NEUTRAL_VSC
from tyresim.models.safety_car import GREEN_STATE, SC_STATE, VSC_STATE
from tyresim.sim.engine import draw_race, simulate
from tyresim.sim.strategy import Strategy, StrategySet

if TYPE_CHECKING:
    from collections.abc import Collection, Mapping, Sequence

    from tyresim.sim.engine import RaceDraws
    from tyresim.sim.optimise import OptimiseResult
    from tyresim.sim.race import RaceModel

IntArray = npt.NDArray[np.int64]
FloatArray = npt.NDArray[np.float64]
BoolArray = npt.NDArray[np.bool_]
StateArray = npt.NDArray[np.int8]

# policy-2: minimum gain, saving SE, "confirmed", no-reaction reasons, vs fastest fixed plan.
POLICY_VERSION = "policy-2"
TRIGGER_KINDS: tuple[str, ...] = (NEUTRAL_SC, NEUTRAL_VSC)
# The window is chosen on the draws of `seed` and the chosen policy is scored
# on the draws of seed + this offset: picking the best of hundreds of windows on
# the same draws it is then judged on would flatter it (winner's curse).
POLICY_SCORING_SEED_OFFSET = 1


class PolicyError(ValueError):
    """A policy is malformed or can't be evaluated."""


def _kinds(kinds: Collection[str]) -> frozenset[str]:
    out = frozenset(kinds)
    if not out or not out <= set(TRIGGER_KINDS):
        msg = f"trigger kinds must be a non-empty subset of {TRIGGER_KINDS}, got {sorted(kinds)}"
        raise PolicyError(msg)
    return out


def kinds_label(kinds: Collection[str]) -> str:
    """{'SC'} -> 'SC', {'SC', 'VSC'} -> 'SC/VSC' (fixed order)."""
    return "/".join(k for k in TRIGGER_KINDS if k in kinds)


@dataclass(frozen=True)
class ScPolicy:
    """A fixed plan plus "box on the first SC (or VSC) between laps a and b".

    window None means no reaction at all: the policy is the fixed plan.
    """

    base: Strategy
    window: tuple[int, int] | None
    kinds: frozenset[str]

    def __post_init__(self) -> None:
        object.__setattr__(self, "kinds", _kinds(self.kinds))
        if self.window is not None and not 1 <= self.window[0] <= self.window[1]:
            msg = f"window must be 1 <= a <= b, got {self.window}"
            raise PolicyError(msg)

    @property
    def reacts(self) -> bool:
        return self.window is not None

    @property
    def rule(self) -> str:
        """The reaction rule alone: 'box on first SC/VSC, laps 12-27' or 'no reaction'."""
        if self.window is None:
            return "no reaction"
        a, b = self.window
        laps = f"lap {a}" if a == b else f"laps {a}-{b}"
        return f"box on first {kinds_label(self.kinds)}, {laps}"

    @property
    def label(self) -> str:
        sep = " + " if self.reacts else ", "
        return f"{self.base.label}{sep}{self.rule}"


def deployment_laps(state: StateArray, kinds: Collection[str]) -> BoolArray:
    """(N, L) True on the first lap of each neutralisation of the trigger kinds.

    With {SC, VSC}, any neutralised lap after a green one (or lap 1) starts
    a deployment; a VSC that turns into an SC is one deployment. With {SC}
    alone, a lap starts a deployment when it is SC and the lap before
    wasn't, including an SC that follows a VSC (the field is neutralised and
    the stop is cheap either way). With {VSC} alone, a lap starts one when
    it is VSC and the lap before wasn't.
    """
    wanted = _kinds(kinds)
    if wanted == {NEUTRAL_SC}:
        on = state == SC_STATE
    elif wanted == {NEUTRAL_VSC}:
        on = state == VSC_STATE
    else:
        on = state != GREEN_STATE
    prev = np.zeros_like(on)
    prev[:, 1:] = on[:, :-1]
    out: BoolArray = on & ~prev
    return out


def next_deployment(dep: BoolArray) -> IntArray:
    """(N, L + 2): column a holds the first deployment lap >= a, or L + 1 if none.

    Laps are 1-based: column a (1..L) looks at laps a..L; column L + 1 is
    always L + 1, and column 0 equals column 1. A reverse cumulative minimum
    does it without a loop over laps or races.
    """
    n, n_laps = dep.shape
    laps = np.arange(1, n_laps + 1, dtype=np.int64)
    lap_or_none = np.where(dep, laps[None, :], n_laps + 1)
    out = np.full((n, n_laps + 2), n_laps + 1, dtype=np.int64)
    out[:, 1 : n_laps + 1] = np.minimum.accumulate(lap_or_none[:, ::-1], axis=1)[:, ::-1]
    out[:, 0] = out[:, 1]
    return out


def moved(base: Strategy, t: int) -> Strategy | None:
    """The base with its next stop after lap t moved to lap t.

    None if no stop is left after lap t, or if the plan already stops on
    lap t (it pits under the Safety Car anyway; moving the following stop
    there too would mean two stops on one lap).
    """
    if t in base.pit_laps:
        return None
    for k, lap in enumerate(base.pit_laps):
        if lap > t:
            laps = (*base.pit_laps[:k], t, *base.pit_laps[k + 1 :])
            return Strategy(base.compounds, laps)
    return None


def policy_variants(
    base: Strategy,
    n_laps: int,
    *,
    min_stint: int,
    caps: Mapping[str, int],
    compounds: Sequence[str],
) -> tuple[StrategySet, IntArray]:
    """Every plan a policy on `base` can turn into, and which lap leads to which.

    Returns (variants, variant_of_lap). Variant 0 is the base itself; the
    others are the base with its next stop moved to a lap t, one per lap at
    which that move is legal. variant_of_lap[t] (t = 0..L) is the variant a
    reaction on lap t produces, 0 where reacting is not allowed (no stop
    left, the plan already stops on lap t, or the moved plan would break a
    rule; always 0 on the last lap). A base that itself breaks a rule (a
    real baseline outside the search space) gets no moved variants: its
    policy can never react.
    """
    variant_of_lap = np.zeros(n_laps + 1, dtype=np.int64)
    plans = [base]
    if not base.problems(n_laps, min_stint, caps):
        for t in range(1, n_laps):
            new = moved(base, t)
            if new is not None and not new.problems(n_laps, min_stint, caps):
                variant_of_lap[t] = len(plans)
                plans.append(new)
    return StrategySet.from_strategies(plans, compounds, n_laps), variant_of_lap


def trigger_laps(state: StateArray, kinds: Collection[str], variant_of_lap: IntArray) -> IntArray:
    """(N, L + 2) next *usable* deployment lap at or after each lap (L + 1 if none).

    Usable: a deployment of the trigger kinds on a lap where reacting is
    allowed (variant_of_lap > 0). A Safety Car on a lap where the moved plan
    would break a rule is ignored, and the policy keeps watching.
    """
    dep = deployment_laps(state, kinds)
    allowed = variant_of_lap[1 : state.shape[1] + 1] > 0
    return next_deployment(dep & allowed[None, :])


def realise_from_triggers(
    next_trigger: IntArray, window: tuple[int, int] | None, variant_of_lap: IntArray
) -> IntArray:
    """(N,) variant index each simulated race ends up running (0 = the base plan)."""
    n = next_trigger.shape[0]
    if window is None:
        return np.zeros(n, dtype=np.int64)
    a, b = window
    n_laps = next_trigger.shape[1] - 2
    t = next_trigger[:, min(a, n_laps + 1)]
    hit = t <= min(b, n_laps)  # L + 1 means no trigger, whatever b is
    out: IntArray = np.where(hit, variant_of_lap[np.minimum(t, n_laps)], 0)
    return out


def realise(policy: ScPolicy, draws: RaceDraws, variant_of_lap: IntArray) -> IntArray:
    """(N,) variant index of `policy` in each simulated race of `draws`."""
    nxt = trigger_laps(draws.state, policy.kinds, variant_of_lap)
    return realise_from_triggers(nxt, policy.window, variant_of_lap)


# ---------------------------------------------------------------------------
# Choosing the window


@dataclass(frozen=True)
class WindowChoice:
    window: tuple[int, int] | None
    delta_s: float  # mean (policy - fixed plan) race time on the draws it was chosen on


def search_windows(
    times: FloatArray,
    variant_of_lap: IntArray,
    next_trigger: IntArray,
    min_gain_s: float = 0.0,
) -> WindowChoice:
    """The window [a, b] with the lowest mean race time, if it saves at least min_gain_s.

    times: (V, N) race time of every variant in every simulated race
    (row 0 = the base plan). In race n a window [a, b] runs variant
    variant_of_lap[t] if its first usable trigger t at or after lap a is at
    most b, else the base. For one start lap a the per-race change
    (variant - base) is known, so sorting the races by t and taking a
    cumulative sum scores every end lap b at once. Start and end laps are
    only tried where reacting is allowed (other laps give the same windows).
    Ties keep the first window found (earliest start, then earliest end).

    Why a minimum gain: the best of hundreds of windows is almost always a
    little faster than never reacting just by chance. A rule must save at
    least min_gain_s on average (strictly) to be worth a pit-wall call;
    otherwise the result is "no reaction" (window None, delta 0).
    """
    n_laps = next_trigger.shape[1] - 2
    n = times.shape[1]
    legal = np.flatnonzero(variant_of_lap[1 : n_laps + 1] > 0) + 1
    best_window: tuple[int, int] | None = None
    best_delta = -min_gain_s
    if legal.size == 0 or n == 0:
        return WindowChoice(None, 0.0)
    base = times[0]
    races = np.arange(n)
    for a in legal.tolist():
        t = next_trigger[:, a]
        hit = t <= n_laps
        delta = np.where(hit, times[variant_of_lap[np.minimum(t, n_laps)], races] - base, 0.0)
        order = np.argsort(t, kind="stable")
        csum = np.concatenate([[0.0], np.cumsum(delta[order])])
        ends = legal[legal >= a]
        k = np.searchsorted(t[order], ends, side="right")
        means = csum[k] / n
        i = int(np.argmin(means))
        if means[i] < best_delta:
            best_window, best_delta = (a, int(ends[i])), float(means[i])
    return WindowChoice(best_window, best_delta if best_window is not None else 0.0)


# ---------------------------------------------------------------------------
# Evaluating policies


@dataclass(frozen=True)
class PolicyStats:
    """One base plan: the fixed plan against its best reaction rule.

    Every number except selection_delta_s comes from the scoring draws,
    independent of the draws the window was chosen on. saving = fixed plan's
    time - policy's time, race by race on the same draws (positive = the
    policy is faster). Standard errors are of the mean over the simulated
    races, paired (same races), so they measure the simulation's noise.
    """

    policy: ScPolicy
    is_baseline: bool
    n_variants: int  # plans the policy can turn into (incl. the base)
    selection_delta_s: float  # mean (policy - fixed) on the selection draws
    fixed_mean: float
    fixed_p10: float
    fixed_p90: float
    fixed_cvar90: float
    policy_mean: float
    policy_p10: float
    policy_p50: float
    policy_p90: float
    policy_cvar90: float
    saving_mean: float
    saving_se: float
    # The rule held up on the independent races: saving_mean > confirm_z x
    # saving_se. None when there is no rule to confirm.
    confirmed: bool | None
    no_reaction_reason: str | None  # why there is no rule (None if there is one)
    trigger_rate: float  # share of races where the policy reacted
    saving_when_triggered: float | None  # mean saving over those races
    p_faster: float  # share of races where the policy beats the fixed plan
    p_slower: float  # share where it loses to it
    # This policy against the fastest *fixed* plan among the rows, race by
    # race: mean (policy - that fixed plan) and its paired standard error.
    vs_best_fixed_s: float
    vs_best_fixed_se: float


@dataclass(frozen=True)
class PolicyResult:
    season: int
    round: int
    race_name: str
    n_laps: int
    seed: int  # selection draws
    scoring_seed: int
    n_sims: int
    min_stint: int
    kinds_options: tuple[frozenset[str], ...]
    min_gain_s: float
    confirm_z: float
    rows: tuple[PolicyStats, ...]  # by policy mean time
    context: Mapping[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        def row(s: PolicyStats) -> dict[str, Any]:
            p = s.policy
            return {
                "plan": p.base.label,
                "family": p.base.family,
                "is_baseline": s.is_baseline,
                "policy": p.label,
                "reacts": p.reacts,
                "window": None if p.window is None else list(p.window),
                "kinds": kinds_label(p.kinds) if p.reacts else None,
                "no_reaction_reason": s.no_reaction_reason,
                "confirmed": s.confirmed,
                "n_variants": s.n_variants,
                "selection_delta_s": _r(s.selection_delta_s),
                "fixed_mean_s": _r(s.fixed_mean),
                "fixed_p10_s": _r(s.fixed_p10),
                "fixed_p90_s": _r(s.fixed_p90),
                "fixed_cvar90_s": _r(s.fixed_cvar90),
                "policy_mean_s": _r(s.policy_mean),
                "policy_p10_s": _r(s.policy_p10),
                "policy_p50_s": _r(s.policy_p50),
                "policy_p90_s": _r(s.policy_p90),
                "policy_cvar90_s": _r(s.policy_cvar90),
                "saving_mean_s": _r(s.saving_mean),
                "saving_se_s": _r(s.saving_se),
                "trigger_rate": _r(s.trigger_rate),
                "saving_when_triggered_s": (
                    None if s.saving_when_triggered is None else _r(s.saving_when_triggered)
                ),
                "p_faster": _r(s.p_faster),
                "p_slower": _r(s.p_slower),
                "vs_best_fixed_s": _r(s.vs_best_fixed_s),
                "vs_best_fixed_se_s": _r(s.vs_best_fixed_se),
            }

        return {
            "version": POLICY_VERSION,
            "season": self.season,
            "round": self.round,
            "race_name": self.race_name,
            "n_laps": self.n_laps,
            "seed": self.seed,
            "scoring_seed": self.scoring_seed,
            "n_sims": self.n_sims,
            "min_stint_laps": self.min_stint,
            "min_gain_s": self.min_gain_s,
            "confirm_z": self.confirm_z,
            "trigger_options": [kinds_label(k) for k in self.kinds_options],
            "policies": [row(r) for r in self.rows],
            "context": dict(self.context),
        }

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), indent=2, sort_keys=True, allow_nan=False) + "\n"


def _r(x: float) -> float:
    return round(float(x), 3)


def _cvar90(x: FloatArray) -> float:
    """Mean of the worst 10 % of race times (the bad-luck case), as in the optimiser."""
    return float(x[x >= np.quantile(x, 0.9)].mean())


def _se(x: FloatArray) -> float:
    """Standard error of the mean of x (paired differences: the simulation noise)."""
    return float(x.std(ddof=1) / np.sqrt(x.size))


def base_plans(result: OptimiseResult, n: int) -> tuple[list[Strategy], Strategy | None]:
    """The plans to try reactions on: the optimiser's n best rows, plus the baseline.

    Rows are one per compound sequence (the best of each), so the reactions
    are tried on genuinely different plans. The real baseline is added when
    it isn't already one of them, so "what teams did" gets a reaction rule too.
    """
    bases = [r.strategy for r in result.rows[:n]]
    baseline = None if result.baseline is None else result.baseline.strategy
    if baseline is not None and baseline not in bases:
        bases.append(baseline)
    return bases, baseline


def no_reaction_reason(
    base: Strategy,
    n_laps: int,
    *,
    min_stint: int,
    caps: Mapping[str, int],
    n_variants: int,
    any_trigger: bool,
    min_gain_s: float,
) -> str:
    """Why a plan ends up with no reaction rule, in words a strategist can act on."""
    problems = base.problems(n_laps, min_stint, caps)
    if problems:
        return "the plan itself breaks the stint rules (" + "; ".join(problems) + ")"
    if n_variants == 1:
        earlier = moved(base, base.pit_laps[0] - 1) if base.pit_laps[0] > 1 else None
        why = earlier.problems(n_laps, min_stint, caps) if earlier is not None else []
        return "no earlier stop keeps the stints legal" + (f" ({why[0]})" if why else "")
    if not any_trigger:
        return "no Safety Car fell where this plan could react, in any simulated race"
    return f"no window saved at least {min_gain_s:g} s on average"


def evaluate_policies(
    race: RaceModel,
    bases: Sequence[Strategy],
    *,
    n_sims: int,
    seed: int,
    min_stint: int,
    kinds_options: Sequence[Collection[str]],
    min_gain_s: float = 0.0,
    confirm_z: float = 2.0,
    baseline: Strategy | None = None,
    context: Mapping[str, Any] | None = None,
) -> PolicyResult:
    """Best reaction rule for each base plan, scored against the fixed plan.

    For each base plan: simulate all its variants on the selection draws
    (seed), pick the window and trigger kinds with the lowest mean time that
    saves at least min_gain_s (search_windows; "no reaction" otherwise), then
    simulate the variants again on the scoring draws (seed +
    POLICY_SCORING_SEED_OFFSET) and compare the chosen policy with the fixed
    plan race by race. A rule is "confirmed" when its saving on those
    independent races exceeds confirm_z standard errors. Both draw sets use
    the fitted Safety Car risk ("model"). The same draws serve every base
    plan (common random numbers), so rows compare like with like, and each
    row is also compared race by race with the fastest fixed plan.
    """
    if n_sims < 2:
        msg = "n_sims must be at least 2"
        raise PolicyError(msg)
    if not bases:
        msg = "no base plans to evaluate"
        raise PolicyError(msg)
    options = tuple(_kinds(k) for k in kinds_options)
    if not options:
        msg = "kinds_options is empty"
        raise PolicyError(msg)
    if min_gain_s < 0 or confirm_z <= 0:
        msg = f"need min_gain_s >= 0 and confirm_z > 0, got {min_gain_s}, {confirm_z}"
        raise PolicyError(msg)
    score_seed = seed + POLICY_SCORING_SEED_OFFSET
    select = draw_race(race, n_sims, seed)
    score = draw_race(race, n_sims, score_seed)
    races = np.arange(n_sims)
    rows: list[PolicyStats] = []
    arrays: list[tuple[FloatArray, FloatArray]] = []  # (fixed, policy) per row, scoring draws
    for base in dict.fromkeys(bases):  # unique, in order
        vset, var = policy_variants(
            base, race.n_laps, min_stint=min_stint, caps=race.caps, compounds=race.compounds
        )
        sel_times = simulate(race, vset, select)
        choice, kinds = WindowChoice(None, 0.0), options[0]
        any_trigger = False
        for k in options:
            nxt = trigger_laps(select.state, k, var)
            any_trigger = any_trigger or bool((nxt[:, 1] <= race.n_laps).any())
            c = search_windows(sel_times, var, nxt, min_gain_s)
            if c.window is not None and (choice.window is None or c.delta_s < choice.delta_s):
                choice, kinds = c, k
        policy = ScPolicy(base, choice.window, kinds)
        times = simulate(race, vset, score)
        idx = realise(policy, score, var)
        fixed, pol = times[0], times[idx, races]
        saving = fixed - pol
        hit = idx > 0
        se = _se(saving)
        reason = (
            None
            if policy.reacts
            else no_reaction_reason(
                base,
                race.n_laps,
                min_stint=min_stint,
                caps=race.caps,
                n_variants=len(vset),
                any_trigger=any_trigger,
                min_gain_s=min_gain_s,
            )
        )
        arrays.append((fixed, pol))
        rows.append(
            PolicyStats(
                policy=policy,
                is_baseline=base == baseline,
                n_variants=len(vset),
                selection_delta_s=choice.delta_s,
                fixed_mean=float(fixed.mean()),
                fixed_p10=float(np.quantile(fixed, 0.1)),
                fixed_p90=float(np.quantile(fixed, 0.9)),
                fixed_cvar90=_cvar90(fixed),
                policy_mean=float(pol.mean()),
                policy_p10=float(np.quantile(pol, 0.1)),
                policy_p50=float(np.quantile(pol, 0.5)),
                policy_p90=float(np.quantile(pol, 0.9)),
                policy_cvar90=_cvar90(pol),
                saving_mean=float(saving.mean()),
                saving_se=se,
                confirmed=bool(saving.mean() > confirm_z * se) if policy.reacts else None,
                no_reaction_reason=reason,
                trigger_rate=float(hit.mean()),
                saving_when_triggered=float(saving[hit].mean()) if hit.any() else None,
                p_faster=float((saving > 0).mean()),
                p_slower=float((saving < 0).mean()),
                vs_best_fixed_s=0.0,  # filled in below, once every row is known
                vs_best_fixed_se=0.0,
            )
        )
    best_fixed = arrays[min(range(len(rows)), key=lambda i: (rows[i].fixed_mean, i))][0]
    rows = [
        replace(
            r,
            vs_best_fixed_s=float((pol - best_fixed).mean()),
            vs_best_fixed_se=_se(pol - best_fixed),
        )
        for r, (_, pol) in zip(rows, arrays, strict=True)
    ]
    rows.sort(key=lambda s: (s.policy_mean, s.policy.base.label))
    return PolicyResult(
        season=race.season,
        round=race.round,
        race_name=race.race_name,
        n_laps=race.n_laps,
        seed=seed,
        scoring_seed=score_seed,
        n_sims=n_sims,
        min_stint=min_stint,
        kinds_options=options,
        min_gain_s=min_gain_s,
        confirm_z=confirm_z,
        rows=tuple(rows),
        context=dict(context or {}),
    )
