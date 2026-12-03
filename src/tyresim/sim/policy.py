"""
Reactive Safety Car policies: "box under the Safety Car" rules, evaluated as policies.

Plain-language why: a fixed plan ("M-28-H") stops on lap 28 whatever
happens. A real pit wall reacts: if a Safety Car (SC) comes out on lap 22,
the car pits *now*, because a stop while the field is neutralised costs
roughly half a normal stop. Whether that is worth it depends on when the SC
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
the base with its next stop moved to some lap t (one variant per lap). All
variants are simulated once with the usual common random numbers, and each
simulated race then just picks the variant its own Safety Car timeline
leads to. Every window [a, b] can be scored from the same simulated times.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
import numpy.typing as npt

from tyresim.data.clean import NEUTRAL_SC, NEUTRAL_VSC
from tyresim.models.safety_car import SC_STATE, VSC_STATE
from tyresim.sim.strategy import Strategy, StrategySet

if TYPE_CHECKING:
    from collections.abc import Collection, Mapping, Sequence

    from tyresim.sim.engine import RaceDraws

IntArray = npt.NDArray[np.int64]
BoolArray = npt.NDArray[np.bool_]
StateArray = npt.NDArray[np.int8]

TRIGGER_KINDS: tuple[str, ...] = (NEUTRAL_SC, NEUTRAL_VSC)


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
    def label(self) -> str:
        if self.window is None:
            return f"{self.base.label} · no reaction"
        a, b = self.window
        laps = f"lap {a}" if a == b else f"laps {a}-{b}"
        return f"{self.base.label} · box on first {kinds_label(self.kinds)}, {laps}"


def deployment_laps(state: StateArray, kinds: Collection[str]) -> BoolArray:
    """(N, L) True on the first lap of each neutralisation of the trigger kinds.

    With {SC, VSC}, any neutralised lap after a green one (or lap 1) starts
    a deployment; a VSC that turns into an SC is one deployment. With {SC}
    alone, a lap starts a deployment when it is SC and the lap before
    wasn't, including an SC that follows a VSC (the field is neutralised and
    the stop is cheap either way).
    """
    wanted = _kinds(kinds)
    if wanted == {NEUTRAL_SC}:
        on = state == SC_STATE
    elif wanted == {NEUTRAL_VSC}:
        on = state == VSC_STATE
    else:
        on = state != 0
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
    left, or the moved plan would break a rule). A base that itself breaks
    a rule (a real baseline outside the search space) gets no variants: its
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
    hit = t <= b
    out: IntArray = np.where(hit, variant_of_lap[np.minimum(t, n_laps)], 0)
    return out


def realise(policy: ScPolicy, draws: RaceDraws, variant_of_lap: IntArray) -> IntArray:
    """(N,) variant index of `policy` in each simulated race of `draws`."""
    nxt = trigger_laps(draws.state, policy.kinds, variant_of_lap)
    return realise_from_triggers(nxt, policy.window, variant_of_lap)
