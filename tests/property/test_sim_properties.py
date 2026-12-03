"""Property tests for the simulator (PROJECT_SPEC §11, hypothesis).

- total race time never falls when pit loss rises;
- more tyre degradation never makes a stint (or a race) faster;
- common random numbers: a plan's results don't depend on which other
  plans are simulated with it, or in what order;
- every generated plan obeys the two-compound rule and its stint bounds;
- simulated Safety Car timelines stay inside the race.
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from tests.strategy_helpers import make_fit, make_race_model
from tyresim.models.safety_car import SC_STATE, sample_timeline
from tyresim.sim.engine import draw_race, simulate
from tyresim.sim.strategy import generate

H, M, S = "HARD", "MEDIUM", "SOFT"
FAST = settings(max_examples=25, deadline=None, suppress_health_check=[HealthCheck.too_slow])


def _race(n_laps: int, **kw: object) -> object:
    fit = make_fit(
        compounds=(H, M, S),
        offsets={M: -0.4, S: -0.9},
        betas={H: 0.03, M: 0.06, S: 0.11},
        warmups={M: 0.5},
        cliffs={S: (12.0, 0.03)},
        gamma=-0.05,
        n_draws=30,
        draw_sd=0.004,
    )
    defaults = {
        "sc_rate": 0.02,
        "vsc_rate": 0.02,
        "p_lap1": 0.1,
        "pit_se": 0.5,
        "pit_sigma": 1.0,
        "p_slow": 0.1,
        # Tight caps keep the candidate list small (a few thousand plans), so
        # each example generates quickly; the properties don't depend on it.
        "caps": {H: n_laps // 2 + 5, M: n_laps // 2, S: 15},
    }
    return make_race_model(n_laps=n_laps, fit=fit, **(defaults | kw))


def _plans(race: object, k: int, seed: int) -> object:
    plans = generate(race.n_laps, race.compounds, max_stops=2, min_stint=5, caps=race.caps)
    pick = np.random.default_rng(seed).choice(len(plans), size=min(k, len(plans)), replace=False)
    return plans.subset(pick)


@FAST
@given(
    n_laps=st.integers(30, 60),
    extra=st.floats(0.0, 15.0),
    seed=st.integers(0, 10_000),
)
def test_total_time_never_falls_as_pit_loss_rises(n_laps: int, extra: float, seed: int) -> None:
    cheap, dear = _race(n_laps, pit_median=20.0), _race(n_laps, pit_median=20.0 + extra)
    plans = _plans(cheap, 12, seed)
    t_cheap = simulate(cheap, plans, draw_race(cheap, 200, seed))
    t_dear = simulate(dear, plans, draw_race(dear, 200, seed))
    assert (t_dear >= t_cheap - 1e-9).all()


@FAST
@given(
    n_laps=st.integers(30, 60),
    more=st.floats(0.0, 0.2),
    compound=st.sampled_from([0, 1, 2]),
    seed=st.integers(0, 10_000),
)
def test_more_degradation_never_makes_a_race_faster(
    n_laps: int, more: float, compound: int, seed: int
) -> None:
    race = _race(n_laps)
    beta = race.lap.beta.copy()
    beta[:, compound] += more
    worn = replace(race, lap=replace(race.lap, beta=beta))
    plans = _plans(race, 12, seed)
    draws = draw_race(race, 200, seed)
    assert (simulate(worn, plans, draws) >= simulate(race, plans, draws) - 1e-9).all()


@FAST
@given(n_laps=st.integers(30, 60), seed=st.integers(0, 10_000))
def test_a_long_stint_only_gets_slower_with_age(n_laps: int, seed: int) -> None:
    """Moving the stop later (a longer first stint on a degrading tyre and a
    shorter second one on a fresh set) never makes the first stint faster."""
    race = _race(n_laps, sc_rate=0.0, vsc_rate=0.0, p_lap1=0.0)
    from tyresim.sim.engine import stint_cost_table

    table = stint_cost_table(race.lap, n_laps)
    per_lap = np.diff(table, axis=2)  # tyre time of the L-th lap of a stint
    # With beta >= 0 and delta >= 0 each extra lap costs at least as much as the previous one.
    assert (np.diff(per_lap[:, 1, :], axis=1) >= -1e-12).all()  # starting stint
    # After a stop the first k flying laps carry the warm-up penalty (slower
    # by design); from the end of the warm-up on, laps only get slower.
    k = race.lap.warmup_laps
    assert (np.diff(per_lap[:, 0, k + 1 :], axis=1) >= -1e-12).all()
    del seed


@FAST
@given(n_laps=st.integers(30, 60), seed=st.integers(0, 10_000), k=st.integers(2, 15))
def test_common_random_numbers_across_plans(n_laps: int, seed: int, k: int) -> None:
    race = _race(n_laps)
    plans = _plans(race, k, seed)
    draws = draw_race(race, 150, seed)
    together = simulate(race, plans, draws)
    order = np.random.default_rng(seed).permutation(len(plans))
    shuffled = simulate(race, plans.subset(order), draws)
    assert np.array_equal(shuffled, together[order])
    alone = simulate(race, plans.subset([0]), draws)
    assert np.allclose(alone[0], together[0], rtol=0, atol=1e-9)
    again = simulate(race, plans, draw_race(race, 150, seed))
    assert np.array_equal(again, together)


@settings(max_examples=40, deadline=None)
@given(
    n_laps=st.integers(15, 40),
    min_stint=st.integers(2, 8),
    caps=st.tuples(st.integers(2, 40), st.integers(2, 40), st.integers(2, 40)),
    max_stops=st.integers(1, 3),
)
def test_every_generated_plan_is_legal(
    n_laps: int, min_stint: int, caps: tuple[int, int, int], max_stops: int
) -> None:
    cap = dict(zip((H, M, S), caps, strict=True))
    plans = generate(n_laps, (H, M, S), max_stops=max_stops, min_stint=min_stint, caps=cap)
    # Every plan, as arrays: distance, stint bounds, two-compound rule.
    used = plans.seq >= 0
    assert (plans.lengths.sum(axis=1) == n_laps).all()
    upper = np.array(caps)[np.where(used, plans.seq, 0)]
    assert ((plans.lengths >= min_stint) & (plans.lengths <= upper) | ~used).all()
    two_compounds = (
        (plans.seq[:, :, None] != plans.seq[:, None, :]) & used[:, :, None] & used[:, None, :]
    )
    assert two_compounds.any(axis=(1, 2)).all() if len(plans) else True
    # And the object-level rule check on a sample.
    for i in np.random.default_rng(0).choice(len(plans), min(len(plans), 200), replace=False):
        plan = plans.strategy(int(i))
        assert len(set(plan.compounds)) >= 2  # two-compound rule
        assert 1 <= plan.n_stops <= max_stops
        assert plan.problems(n_laps, min_stint, cap) == []


@FAST
@given(
    n_laps=st.integers(2, 80),
    rate=st.floats(0.0, 0.2),
    p1=st.floats(0.0, 1.0),
    mode=st.sampled_from(["model", "off", "forced"]),
    seed=st.integers(0, 10_000),
)
def test_timelines_stay_inside_the_race(
    n_laps: int, rate: float, p1: float, mode: str, seed: int
) -> None:
    race = make_race_model(
        n_laps=n_laps, sc_rate=rate, vsc_rate=rate, p_lap1=p1, sc_durations=(1, 3, 9)
    )
    state = sample_timeline(race.hazard, n_laps, 100, np.random.default_rng(seed), mode)
    assert state.shape == (100, n_laps)
    assert set(np.unique(state)) <= {0, 1, 2}
    if mode == "forced" and n_laps >= 3:
        starts = np.diff((state == SC_STATE).astype(int), axis=1, prepend=0) == 1
        assert (starts.sum(axis=1) == 1).all()
