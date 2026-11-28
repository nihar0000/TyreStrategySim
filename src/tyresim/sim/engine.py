"""
Vectorised Monte Carlo race simulation with common random numbers (CRN).

One simulated race, per lap n (PROJECT_SPEC §8):

    green lap:       base + gamma*n + tyre(compound, age) + noise
    SC / VSC lap:    factor * (base + gamma*n)       (everyone at neutralised pace)
    stop on lap n:   + pit loss (its ordinary cost x the SC / VSC share if lap n
                     is neutralised; a slow-stop extra is added in full)
    race time      = sum of laps

Common random numbers: every strategy is run against the *same* random
draws: the same parameter draw, lap noise, Safety Car timeline and stop
costs in simulated race i. Comparing two plans then compares like with like
(the Safety Car came out on lap 23 for both), so differences between plans
are measured with far less noise than independent runs would give, and
"P(plan A beats plan B)" is a fair head-to-head (ADR 0006). A useful
consequence: lap noise and the car's pace are the same for every plan, so
they shift all plans' times together and cancel in every comparison.

Vectorisation: the strategy-independent part (car pace, noise, neutralised
laps) is summed once for all plans. A plan's tyre time on green laps is
linear in four per-compound terms (fresh-tyre offset, slope x age, warm-up,
cliff), so every plan's tyre time in every simulated race is one matrix
product of the green-lap mask (n_sims x n_laps) with the plans' lap
designs. No Python loop runs over laps or simulated races.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
import numpy.typing as npt

from tyresim.data.clean import NEUTRAL_SC, NEUTRAL_VSC
from tyresim.models.degradation import sim_warmup
from tyresim.models.safety_car import GREEN_STATE, SC_STATE, VSC_STATE, sample_timeline
from tyresim.sim.strategy import MAX_STOPS

if TYPE_CHECKING:
    from tyresim.sim.race import LapModel, RaceModel
    from tyresim.sim.strategy import StrategySet

FloatArray = npt.NDArray[np.float64]
IntArray = npt.NDArray[np.int64]

N_TERMS = 4  # offset, slope x age, warm-up, cliff


@dataclass(frozen=True)
class RaceDraws:
    """The random inputs of n_sims races, shared by every strategy (CRN)."""

    draw_idx: IntArray  # (N,) which bootstrap draw of the lap parameters
    noise: FloatArray  # (N, L) lap-to-lap noise, seconds
    state: npt.NDArray[np.int8]  # (N, L) 0 green, 1 VSC, 2 SC
    pit_core: FloatArray  # (N, MAX_STOPS) ordinary stop cost of the k-th stop
    pit_slow: FloatArray  # (N, MAX_STOPS) slow-stop extra time (0 if not slow)
    seed: int
    sc_mode: str

    @property
    def n_sims(self) -> int:
        return int(self.draw_idx.shape[0])


def draw_race(race: RaceModel, n_sims: int, seed: int, sc_mode: str = "model") -> RaceDraws:
    """Draw the random inputs for n_sims races of `race`.

    Each component has its own stream spawned from SeedSequence([seed,
    season, round]), so switching the Safety Car mode changes only the
    timeline, and the k-th stop of every plan gets the same cost draw.
    Every draw is made at full size (MAX_STOPS stops, every lap) whatever
    the plans, so a plan's results never depend on which other plans are
    run alongside it.
    """
    streams = np.random.SeedSequence([seed, race.season, race.round]).spawn(6)
    rng_param, rng_noise, rng_sc, rng_median, rng_core, rng_slow = (
        np.random.default_rng(s) for s in streams
    )
    n_laps, pit = race.n_laps, race.pit
    draw_idx = rng_param.integers(0, race.lap.n_draws, size=n_sims, dtype=np.int64)
    noise = rng_noise.normal(0.0, race.lap.sigma, size=(n_sims, n_laps))
    state = sample_timeline(race.hazard, n_laps, n_sims, rng_sc, sc_mode, race.sc_events)
    # The race's own median is uncertain (few stops): one draw per simulated race.
    median = pit.median_s + pit.median_se_s * rng_median.standard_normal(n_sims)
    core = np.maximum(
        median[:, None] + pit.sigma_s * rng_core.standard_normal((n_sims, MAX_STOPS)), 0.0
    )
    slow_hit = rng_slow.random((n_sims, MAX_STOPS)) < pit.p_slow
    excess = rng_slow.exponential(max(pit.slow_mean_excess_s, 1e-9), size=(n_sims, MAX_STOPS))
    slow = np.where(slow_hit, pit.slow_threshold_s + excess, 0.0)
    return RaceDraws(draw_idx, noise, state, core, slow, seed, sc_mode)


def lap_designs(plans: StrategySet, n_laps: int, lap: LapModel) -> FloatArray:
    """(S, C, 4, L): each plan's per-lap tyre design, split by compound and term.

    For plan s, compound c and lap n (0-based), the four terms are 1 (the
    fresh-tyre offset), the tyre age, the warm-up indicator and the cliff
    term, each where the plan runs compound c on that lap (else 0). New sets
    at every stop: age = laps since the stint started (0 on the out-lap).
    The warm-up follows sim_warmup (flying laps 1..k after a stop only).
    """
    n_plans, n_comp = len(plans), len(lap.compounds)
    out = np.zeros((n_plans, n_comp, N_TERMS, n_laps), dtype=np.float64)
    lap_idx = np.arange(n_laps, dtype=np.int64)
    for s in range(n_plans):  # a loop over plans (tens), never over laps or sims
        lengths = plans.lengths[s][plans.seq[s] >= 0]
        comps = plans.seq[s][plans.seq[s] >= 0]
        stint = np.repeat(np.arange(1, lengths.size + 1, dtype=np.int64), lengths)
        start = np.repeat(np.cumsum(lengths) - lengths, lengths)
        age = (lap_idx - start).astype(np.float64)
        comp = np.repeat(comps, lengths)
        warm = sim_warmup(lap_idx - start, stint, lap.warmup_laps)
        for c in range(n_comp):
            on = comp == c
            out[s, c, 0, on] = 1.0
            out[s, c, 1, on] = age[on]
            out[s, c, 2, on] = warm[on]
            if np.isfinite(lap.cliff_age[c]):
                out[s, c, 3, on] = np.maximum(0.0, age[on] - lap.cliff_age[c]) ** 2
    return out


def _factor(state: npt.NDArray[np.int8], race: RaceModel) -> FloatArray:
    f = race.hazard.lap_factor
    out: FloatArray = np.where(
        state == SC_STATE, f[NEUTRAL_SC], np.where(state == VSC_STATE, f[NEUTRAL_VSC], 1.0)
    )
    return out


def _multiplier(state: npt.NDArray[np.int8], race: RaceModel) -> FloatArray:
    m = race.pit.multiplier
    out: FloatArray = np.where(
        state == SC_STATE, m[NEUTRAL_SC], np.where(state == VSC_STATE, m[NEUTRAL_VSC], 1.0)
    )
    return out


class SimulationError(ValueError):
    """The plans don't fit the race model, or the model produced non-finite times."""


def _check_plans(race: RaceModel, plans: StrategySet) -> None:
    if plans.compounds != race.lap.compounds:
        msg = f"plans use compounds {plans.compounds}, the model has {race.lap.compounds}"
        raise SimulationError(msg)


def _check_finite(times: FloatArray, plans: StrategySet) -> None:
    """A NaN must never turn into a ranking: refuse instead of sorting it."""
    bad = ~np.isfinite(times)
    if bad.any():
        row = int(np.argwhere(bad)[0][0])  # (plans,) or (plans, sims): plan first
        msg = (
            f"non-finite race time for plan {plans.strategy(row).label} "
            f"({int(bad.sum())} values): the race model has a NaN or infinite parameter"
        )
        raise SimulationError(msg)


def simulate(race: RaceModel, plans: StrategySet, draws: RaceDraws) -> FloatArray:
    """Race time of every plan in every simulated race: shape (n_plans, n_sims).

    Raises SimulationError if the plans' compounds don't match the model or
    any race time comes out non-finite.
    """
    _check_plans(race, plans)
    lap, n_laps = race.lap, race.n_laps
    idx = draws.draw_idx
    laps = np.arange(1, n_laps + 1, dtype=np.float64)
    pace = lap.base[idx, None] + lap.gamma[idx, None] * laps[None, :]  # (N, L)
    green = draws.state == GREEN_STATE
    base_total = np.where(green, pace + draws.noise, _factor(draws.state, race) * pace).sum(axis=1)

    design = lap_designs(plans, n_laps, lap)  # (S, C, 4, L)
    n_plans, n_comp = design.shape[0], design.shape[1]
    exposure = green.astype(np.float64) @ design.reshape(-1, n_laps).T  # (N, S*C*4)
    exposure = exposure.reshape(-1, n_plans, n_comp, N_TERMS)
    coef = np.stack(
        [lap.offset[idx], lap.beta[idx], lap.warmup[idx], lap.cliff[idx]], axis=-1
    )  # (N, C, 4)
    tyre = np.einsum("nsct,nct->ns", exposure, coef)

    pit_laps = plans.pit_laps  # (S, MAX_STOPS), 0 = no stop
    has_stop = pit_laps > 0
    at = np.take(draws.state, np.clip(pit_laps - 1, 0, None).ravel(), axis=1)
    mult = _multiplier(at.reshape(-1, n_plans, pit_laps.shape[1]), race)  # (N, S, K)
    cost = draws.pit_core[:, None, :] * mult + draws.pit_slow[:, None, :]
    pit = (cost * has_stop[None, :, :]).sum(axis=2)

    total: FloatArray = (base_total[:, None] + tyre + pit).T
    _check_finite(total, plans)
    return total


def stint_cost_table(lap: LapModel, n_laps: int) -> FloatArray:
    """T[c, first, L]: expected tyre time of a stint of L laps on compound c.

    first = 1 for the starting stint (no warm-up), 0 for a stint after a
    stop. Uses the mean parameters; the fuel / car terms are the same for
    every plan and are added separately.
    """
    mean = lap.mean()
    ages = np.arange(n_laps, dtype=np.float64)
    n_comp = len(lap.compounds)
    table = np.zeros((n_comp, 2, n_laps + 1), dtype=np.float64)
    for first in (0, 1):
        warm = sim_warmup(
            ages.astype(np.int64),
            np.full(n_laps, 1 if first else 2, dtype=np.int64),
            lap.warmup_laps,
        )
        for c in range(n_comp):
            cliff = (
                np.maximum(0.0, ages - lap.cliff_age[c]) ** 2
                if np.isfinite(lap.cliff_age[c])
                else np.zeros(n_laps)
            )
            per_lap = (
                mean.offset[0, c]
                + mean.beta[0, c] * ages
                + mean.warmup[0, c] * warm
                + mean.cliff[0, c] * cliff
            )
            table[c, first, 1:] = np.cumsum(per_lap)
    return table


def expected_times(race: RaceModel, plans: StrategySet) -> FloatArray:
    """Deterministic expected race time of every plan (the stage-1 screen).

    Mean parameters, no lap noise, no Safety Car, expected stop cost
    (median + P(slow) x mean slow extra). Scores hundreds of thousands of
    plans in one pass with a stint-cost lookup table. Equals the mean of
    `simulate` when the parameter draws are all the mean, noise and Safety
    Cars are off and every stop costs its expectation (tested).
    """
    _check_plans(race, plans)
    mean = race.lap.mean()
    laps = np.arange(1, race.n_laps + 1, dtype=np.float64)
    car = float((mean.base[0] + mean.gamma[0] * laps).sum())
    table = stint_cost_table(race.lap, race.n_laps)
    seq, lengths = plans.seq, plans.lengths
    first = np.zeros_like(seq)
    first[:, 0] = 1
    used = seq >= 0
    cost = np.where(used, table[np.where(used, seq, 0), first, lengths], 0.0).sum(axis=1)
    out: FloatArray = car + cost + plans.n_stops * race.pit.expected_green_s
    _check_finite(out, plans)
    return out
