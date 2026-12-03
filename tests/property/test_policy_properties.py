"""Property tests for reactive Safety Car policies (hypothesis).

- every plan a policy can turn into obeys the rules;
- a race with no usable trigger in the window runs exactly the fixed plan
  (same time, race by race: common random numbers);
- with Safety Cars off, or no window, a policy is the fixed plan exactly;
- the realised plan's stop that moved sits on a neutralised lap, so it is
  charged as a cheap stop.
"""

from __future__ import annotations

import numpy as np
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from tests.strategy_helpers import make_fit, make_race_model
from tyresim.sim.engine import draw_race, simulate
from tyresim.sim.policy import ScPolicy, policy_variants, realise, trigger_laps
from tyresim.sim.strategy import Strategy, generate

H, M, S = "HARD", "MEDIUM", "SOFT"
FAST = settings(max_examples=25, deadline=None, suppress_health_check=[HealthCheck.too_slow])
MIN_STINT = 5


def _race(n_laps: int, **kw: object) -> object:
    fit = make_fit(
        compounds=(H, M, S),
        offsets={M: -0.4, S: -0.9},
        betas={H: 0.03, M: 0.06, S: 0.11},
        warmups={M: 0.5},
        cliffs={S: (12.0, 0.03)},
        gamma=-0.05,
        n_draws=20,
        draw_sd=0.004,
    )
    defaults = {
        "sc_rate": 0.04,
        "vsc_rate": 0.04,
        "p_lap1": 0.1,
        "pit_se": 0.5,
        "pit_sigma": 1.0,
        "p_slow": 0.1,
        "caps": {H: n_laps // 2 + 5, M: n_laps // 2, S: 15},
    }
    return make_race_model(n_laps=n_laps, fit=fit, **(defaults | kw))


@st.composite
def _setup(draw: st.DrawFn) -> tuple[object, Strategy, ScPolicy]:
    n_laps = draw(st.integers(25, 45))
    race = _race(n_laps)
    plans = generate(n_laps, race.compounds, max_stops=2, min_stint=MIN_STINT, caps=race.caps)
    base = plans.strategy(draw(st.integers(0, len(plans) - 1)))
    a = draw(st.integers(1, n_laps - 1))
    b = draw(st.integers(a, n_laps - 1))
    kinds = draw(st.sampled_from([frozenset({"SC"}), frozenset({"SC", "VSC"})]))
    return race, base, ScPolicy(base, (a, b), kinds)


def _variants(race: object, base: Strategy) -> tuple[object, np.ndarray]:
    return policy_variants(
        base, race.n_laps, min_stint=MIN_STINT, caps=race.caps, compounds=race.compounds
    )


@FAST
@given(_setup())
def test_every_variant_is_legal(setup: tuple[object, Strategy, ScPolicy]) -> None:
    race, base, _ = setup
    vset, var = _variants(race, base)
    for i in range(len(vset)):
        plan = vset.strategy(i)
        assert not plan.problems(race.n_laps, MIN_STINT, race.caps)
        assert plan.compounds == base.compounds
    assert var.min() >= 0
    assert var.max() < len(vset)


@FAST
@given(_setup(), st.integers(0, 2**31 - 1))
def test_untriggered_races_run_the_fixed_plan(
    setup: tuple[object, Strategy, ScPolicy], seed: int
) -> None:
    race, base, pol = setup
    vset, var = _variants(race, base)
    draws = draw_race(race, 300, seed)
    times = simulate(race, vset, draws)
    idx = realise(pol, draws, var)
    policy_times = times[idx, np.arange(idx.size)]
    untouched = idx == 0
    np.testing.assert_array_equal(policy_times[untouched], times[0, untouched])


@FAST
@given(_setup(), st.integers(0, 2**31 - 1))
def test_no_safety_cars_means_the_fixed_plan(
    setup: tuple[object, Strategy, ScPolicy], seed: int
) -> None:
    race, base, pol = setup
    _, var = _variants(race, base)
    off = draw_race(race, 200, seed, "off")
    assert not realise(pol, off, var).any()
    unreactive = ScPolicy(base, None, pol.kinds)
    assert not realise(unreactive, draw_race(race, 200, seed), var).any()


@FAST
@given(_setup(), st.integers(0, 2**31 - 1))
def test_moved_stop_is_on_a_neutralised_lap(
    setup: tuple[object, Strategy, ScPolicy], seed: int
) -> None:
    race, base, pol = setup
    vset, var = _variants(race, base)
    draws = draw_race(race, 300, seed)
    idx = realise(pol, draws, var)
    nxt = trigger_laps(draws.state, pol.kinds, var)
    a, b = pol.window
    for n in np.flatnonzero(idx):
        t = int(nxt[n, a])
        assert a <= t <= b
        assert draws.state[n, t - 1] != 0  # in-lap t is neutralised
        assert t in vset.strategy(int(idx[n])).pit_laps
