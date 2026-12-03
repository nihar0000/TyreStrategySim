"""Property tests for reactive Safety Car policies (hypothesis).

- every plan a policy can turn into obeys the rules;
- simulating a policy's variants together gives each plan exactly the time
  it gets simulated on its own (the variant trick is exact);
- a moved plan differs from its base in exactly one stop: the next one after
  the trigger lap, moved to that lap;
- with Safety Cars off, or no window, a policy is the fixed plan exactly;
- the realised plan's stop that moved sits on a neutralised lap, so it is
  charged as a cheap stop;
- realise and search_windows agree with a naive lap-by-lap reading of the
  rule over every window (1-3 stops, SC / SC+VSC / VSC triggers);
- every reported number is reproducible from the scoring draws alone, and
  the selection draws reproduce only selection_delta_s (no winner's curse).
"""

from __future__ import annotations

import numpy as np
import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from tests.strategy_helpers import make_fit, make_race_model
from tyresim.sim.engine import draw_race, simulate
from tyresim.sim.policy import (
    POLICY_SCORING_SEED_OFFSET,
    ScPolicy,
    evaluate_policies,
    moved,
    policy_variants,
    realise,
    realise_from_triggers,
    search_windows,
    trigger_laps,
)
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
def test_variant_trick_equals_simulating_each_plan_alone(
    setup: tuple[object, Strategy, ScPolicy], seed: int
) -> None:
    from tyresim.sim.strategy import StrategySet

    race, base, pol = setup
    vset, var = _variants(race, base)
    draws = draw_race(race, 200, seed)
    times = simulate(race, vset, draws)
    alone = simulate(race, StrategySet.from_strategies([base], race.compounds, race.n_laps), draws)
    np.testing.assert_array_equal(times[0], alone[0])
    idx = realise(pol, draws, var)
    for v in np.unique(idx[idx > 0])[:3]:  # a few variants keep the example quick
        one = StrategySet.from_strategies([vset.strategy(int(v))], race.compounds, race.n_laps)
        np.testing.assert_array_equal(times[v], simulate(race, one, draws)[0])


@FAST
@given(_setup())
def test_a_moved_plan_moves_exactly_the_next_stop(
    setup: tuple[object, Strategy, ScPolicy],
) -> None:
    race, base, _ = setup
    vset, var = _variants(race, base)
    for t in range(1, race.n_laps + 1):
        if var[t] == 0:
            continue
        plan = vset.strategy(int(var[t]))
        changed = [
            k for k, (x, y) in enumerate(zip(base.pit_laps, plan.pit_laps, strict=True)) if x != y
        ]
        assert len(changed) == 1
        k = changed[0]
        assert plan.pit_laps[k] == t
        assert base.pit_laps[k] == min(lap for lap in base.pit_laps if lap > t)
        assert (base.pit_laps[k - 1] if k else 0) < t < base.pit_laps[k]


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


# ---------------------------------------------------------------------------
# Independent brute force: a naive, per-race reading of the rule (no
# next_deployment, no sort / cumsum) must give the same plan in every race for
# every window, and search_windows must find the best of all windows, for
# 1- to 3-stop plans and every trigger option (including VSC only).


def _naive_usable_laps(
    base: Strategy, row: np.ndarray, kinds: frozenset[str], race: object
) -> list[int]:
    """Laps where the rule may react in one race, read lap by lap from the rule's wording."""
    if kinds == {"SC"}:
        on = row == 2
    elif kinds == {"VSC"}:
        on = row == 1
    else:
        on = row != 0
    if base.problems(race.n_laps, MIN_STINT, race.caps):
        return []
    out = []
    for t in range(1, race.n_laps + 1):
        starts = on[t - 1] and (t == 1 or not on[t - 2])
        if not starts:
            continue
        new = moved(base, t)
        if new is not None and not new.problems(race.n_laps, MIN_STINT, race.caps):
            out.append(t)
    return out


@st.composite
def _brute_setup(draw: st.DrawFn) -> tuple[object, Strategy, frozenset[str]]:
    n_laps = draw(st.integers(22, 34))
    race = _race(
        n_laps,
        sc_rate=draw(st.floats(0.01, 0.08)),
        vsc_rate=draw(st.floats(0.01, 0.08)),
        sc_mult=draw(st.floats(0.3, 1.0)),
    )
    plans = generate(n_laps, race.compounds, max_stops=3, min_stint=MIN_STINT, caps=race.caps)
    base = plans.strategy(draw(st.integers(0, len(plans) - 1)))
    kinds = draw(st.sampled_from([frozenset({"SC"}), frozenset({"SC", "VSC"}), frozenset({"VSC"})]))
    return race, base, kinds


@settings(max_examples=15, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(_brute_setup(), st.integers(0, 2**31 - 1))
def test_window_search_and_realise_match_a_naive_brute_force(
    setup: tuple[object, Strategy, frozenset[str]], seed: int
) -> None:
    race, base, kinds = setup
    n_sims, n_laps = 80, race.n_laps
    vset, var = _variants(race, base)
    draws = draw_race(race, n_sims, seed)
    times = simulate(race, vset, draws)
    variant_of = {vset.strategy(i): i for i in range(len(vset))}
    usable = [_naive_usable_laps(base, draws.state[n], kinds, race) for n in range(n_sims)]
    nxt = trigger_laps(draws.state, kinds, var)
    races = np.arange(n_sims)

    best, scores = 0.0, {}
    for a in range(1, n_laps + 3):  # include windows that start or end past the flag
        for b in range(a, n_laps + 3):
            naive = np.zeros(n_sims, dtype=np.int64)
            for n, laps in enumerate(usable):
                hit = [t for t in laps if a <= t <= b]
                if hit:
                    naive[n] = variant_of[moved(base, hit[0])]
            fast = realise_from_triggers(nxt, (a, b), var)
            np.testing.assert_array_equal(fast, naive, err_msg=f"window {(a, b)}")
            scores[(a, b)] = float((times[naive, races] - times[0]).mean())
            best = min(best, scores[(a, b)])

    got = search_windows(times, var, nxt)
    assert got.delta_s == pytest.approx(best, abs=1e-9)
    if got.window is None:
        assert best > -1e-9
    else:
        assert scores[got.window] == pytest.approx(best, abs=1e-9)


# ---------------------------------------------------------------------------
# No winner's curse: every reported number is reproducible from the scoring
# draws alone, and the selection draws reproduce only selection_delta_s.


@settings(max_examples=10, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(_setup(), st.integers(0, 2**20))
def test_reported_numbers_come_from_the_scoring_draws_only(
    setup: tuple[object, Strategy, ScPolicy], seed: int
) -> None:
    race, base, _ = setup
    n_sims = 300
    min_gain = 0.05
    res = evaluate_policies(
        race,
        [base],
        n_sims=n_sims,
        seed=seed,
        min_stint=MIN_STINT,
        kinds_options=[{"SC"}, {"SC", "VSC"}],
        min_gain_s=min_gain,
    )
    (row,) = res.rows
    assert res.scoring_seed == seed + POLICY_SCORING_SEED_OFFSET != seed
    vset, var = _variants(race, base)
    races = np.arange(n_sims)

    score = draw_race(race, n_sims, res.scoring_seed)
    t_score = simulate(race, vset, score)
    idx = realise(row.policy, score, var)
    saving = t_score[0] - t_score[idx, races]
    assert row.fixed_mean == float(t_score[0].mean())
    assert row.policy_mean == float(t_score[idx, races].mean())
    assert row.saving_mean == float(saving.mean())
    assert row.trigger_rate == float((idx > 0).mean())
    pol = t_score[idx, races]
    assert row.p_faster == float((saving > 0).mean())
    assert row.p_slower == float((saving < 0).mean())
    assert row.p_faster + row.p_slower <= row.trigger_rate + 1e-12  # untriggered races tie
    for q, got in ((0.1, row.policy_p10), (0.5, row.policy_p50), (0.9, row.policy_p90)):
        assert got == float(np.quantile(pol, q))
    assert row.fixed_p10 == float(np.quantile(t_score[0], 0.1))
    assert row.policy_cvar90 == float(pol[pol >= np.quantile(pol, 0.9)].mean())
    assert row.saving_se == pytest.approx(float(saving.std(ddof=1) / np.sqrt(n_sims)))
    if row.trigger_rate > 0:
        assert row.saving_when_triggered * row.trigger_rate == pytest.approx(row.saving_mean)
    else:
        assert row.saving_when_triggered is None
    if row.policy.reacts:
        assert row.confirmed == (row.saving_mean > res.confirm_z * row.saving_se)
        assert row.no_reaction_reason is None
    else:
        assert row.confirmed is None
        assert row.no_reaction_reason
    # One base plan: it is its own fastest fixed plan.
    assert row.vs_best_fixed_s == pytest.approx(-row.saving_mean)

    select = draw_race(race, n_sims, seed)
    t_sel = simulate(race, vset, select)
    sel_idx = realise(row.policy, select, var)
    sel_delta = float((t_sel[sel_idx, races] - t_sel[0]).mean())
    assert row.selection_delta_s == pytest.approx(sel_delta, abs=1e-9)
    # "No reaction" survives unless a window strictly beat the plan on the selection draws.
    assert (row.policy.window is None) == (row.selection_delta_s == 0.0)
    if row.policy.reacts:
        assert row.selection_delta_s < -min_gain  # the minimum gain, strictly
