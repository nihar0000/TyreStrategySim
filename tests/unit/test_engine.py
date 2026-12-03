"""Monte Carlo engine: hand-checked races, CRN draws, stage-1 consistency."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from tests.strategy_helpers import make_fit, make_race_model
from tyresim.models.safety_car import GREEN_STATE, SC_STATE, VSC_STATE
from tyresim.sim.engine import (
    RaceDraws,
    draw_race,
    expected_times,
    lap_designs,
    simulate,
    stint_cost_table,
)
from tyresim.sim.strategy import MAX_STOPS, Strategy, StrategySet, generate

H, M, S = "HARD", "MEDIUM", "SOFT"


def _plans(race: object, *labels: str) -> StrategySet:
    return StrategySet.from_strategies(
        [Strategy.parse(x) for x in labels], race.compounds, race.n_laps
    )


def _quiet_draws(race: object, n: int = 1, state: np.ndarray | None = None) -> RaceDraws:
    """No noise, a given Safety Car timeline, every stop costing exactly the median."""
    return RaceDraws(
        draw_idx=np.zeros(n, dtype=np.int64),
        noise=np.zeros((n, race.n_laps)),
        state=np.zeros((n, race.n_laps), dtype=np.int8) if state is None else state,
        pit_core=np.full((n, MAX_STOPS), race.pit.median_s),
        pit_slow=np.zeros((n, MAX_STOPS)),
        seed=0,
        sc_mode="model",
    )


def _simple_race(**kw: object) -> object:
    fit = make_fit(
        compounds=(H, S),
        intercept=100.0,
        gamma=-0.1,
        offsets={S: -1.0},
        betas={H: 0.1, S: 0.2},
        sigma=0.0,
        **kw,
    )
    return make_race_model(n_laps=4, fit=fit, pit_median=20.0, caps={H: 4, S: 4})


class TestHandComputed:
    def test_four_lap_one_stop_race(self) -> None:
        race = _simple_race()
        total = simulate(race, _plans(race, "S-2-H"), _quiet_draws(race))
        car = sum(100.0 - 0.1 * n for n in range(1, 5))
        soft = (-1.0 + 0.0) + (-1.0 + 0.2)  # ages 0 and 1
        hard = (0.0 + 0.0) + (0.0 + 0.1)  # new set at the stop: ages 0 and 1
        assert total[0, 0] == pytest.approx(car + soft + hard + 20.0)

    def test_warm_up_only_on_flying_laps_after_a_stop(self) -> None:
        race = _simple_race(warmups={H: 0.7})
        base = simulate(_simple_race(), _plans(race, "S-1-H"), _quiet_draws(race))[0, 0]
        warm = simulate(race, _plans(race, "S-1-H"), _quiet_draws(race))[0, 0]
        # Hard runs laps 2-4: out-lap (no warm-up), then laps 3 and 4 (laps 1-2 of the stint).
        assert warm - base == pytest.approx(2 * 0.7)
        starting = simulate(race, _plans(race, "H-3-S"), _quiet_draws(race))[0, 0]
        no_warm = simulate(_simple_race(), _plans(race, "H-3-S"), _quiet_draws(race))[0, 0]
        assert starting == pytest.approx(no_warm)  # the starting set never gets it

    def test_cliff_term(self) -> None:
        race = _simple_race(cliffs={H: (1.0, 0.5)})
        plain = simulate(_simple_race(), _plans(race, "S-1-H"), _quiet_draws(race))[0, 0]
        cliff = simulate(race, _plans(race, "S-1-H"), _quiet_draws(race))[0, 0]
        # Hard ages 0,1,2: cliff adds 0.5 * max(0, age - 1)^2 = 0 + 0 + 0.5
        assert cliff - plain == pytest.approx(0.5)

    def test_safety_car_laps_replace_the_tyre_term(self) -> None:
        race = _simple_race()
        state = np.full((1, 4), SC_STATE, dtype=np.int8)
        totals = simulate(race, _plans(race, "S-2-H", "H-2-S"), _quiet_draws(race, state=state))
        car = sum(1.4 * (100.0 - 0.1 * n) for n in range(1, 5))
        assert totals[:, 0] == pytest.approx([car + 0.4 * 20.0] * 2)

    def test_stop_under_a_vsc_costs_the_vsc_share(self) -> None:
        race = _simple_race()
        state = np.zeros((1, 4), dtype=np.int8)
        state[0, 1] = VSC_STATE  # lap 2 (the in-lap of S-2-H) under a VSC
        green = simulate(race, _plans(race, "S-2-H"), _quiet_draws(race))[0, 0]
        vsc = simulate(race, _plans(race, "S-2-H"), _quiet_draws(race, state=state))[0, 0]
        pace_2 = 100.0 - 0.2
        tyre_2 = -1.0 + 0.2  # soft, age 1: the green-lap tyre term lap 2 loses
        expected = green - (pace_2 + tyre_2) + 1.2 * pace_2 - 20.0 + 0.6 * 20.0
        assert vsc == pytest.approx(expected)

    def test_noise_shifts_every_plan_equally(self) -> None:
        race = _simple_race()
        draws = _quiet_draws(race)
        noisy = replace(draws, noise=np.array([[0.3, -0.2, 0.5, 0.1]]))
        plans = _plans(race, "S-2-H", "H-1-S")
        diff = simulate(race, plans, noisy) - simulate(race, plans, draws)
        assert diff[:, 0] == pytest.approx([0.7, 0.7])

    def test_compound_mismatch_rejected(self) -> None:
        race = _simple_race()
        other = StrategySet.from_strategies([Strategy.parse("S-2-H")], (S, H), 4)
        with pytest.raises(ValueError, match="compounds"):
            simulate(race, other, _quiet_draws(race))


class TestStageOne:
    def test_expected_times_equal_simulate_with_fixed_parameters(self) -> None:
        fit = make_fit(
            compounds=(H, M, S),
            offsets={M: -0.4, S: -0.9},
            betas={H: 0.03, M: 0.05, S: 0.11},
            warmups={M: 0.6},
            cliffs={S: (12.0, 0.02)},
            gamma=-0.06,
            sigma=0.0,
            n_draws=5,
            draw_sd=0.0,
        )
        race = make_race_model(n_laps=40, fit=fit, pit_median=21.5, caps={H: 30, M: 25, S: 15})
        plans = generate(40, race.compounds, max_stops=3, min_stint=5, caps=race.caps)
        pick = plans.subset(np.random.default_rng(0).choice(len(plans), 60, replace=False))
        sim = simulate(race, pick, _quiet_draws(race))[:, 0]
        assert expected_times(race, pick) == pytest.approx(sim, abs=1e-9)

    def test_expected_times_equal_the_mean_of_simulate_over_every_draw(self) -> None:
        """With varying bootstrap draws and driver effects, the stage-1 score is
        the average of `simulate` over all draws (the model is linear in the
        parameters), not just its value at one draw."""
        fit = make_fit(
            compounds=(H, M, S),
            offsets={M: -0.4, S: -0.9},
            betas={H: 0.03, M: 0.05, S: 0.11},
            warmups={M: 0.6},
            cliffs={S: (12.0, 0.02)},
            driver_effects={2: 0.3, 3: -0.2, 4: 0.5, 5: 0.1, 6: -0.4},
            gamma=-0.06,
            sigma=0.0,
            n_draws=25,
            draw_sd=0.05,
            seed=3,
        )
        race = make_race_model(n_laps=40, fit=fit, pit_median=21.5, caps={H: 30, M: 25, S: 15})
        assert np.ptp(race.lap.beta, axis=0).min() > 0  # the draws really differ
        plans = generate(40, race.compounds, max_stops=3, min_stint=5, caps=race.caps)
        pick = plans.subset(np.random.default_rng(1).choice(len(plans), 60, replace=False))
        n = race.lap.n_draws
        draws = replace(_quiet_draws(race, n), draw_idx=np.arange(n, dtype=np.int64))
        sim = simulate(race, pick, draws).mean(axis=1)
        assert expected_times(race, pick) == pytest.approx(sim, abs=1e-8)

    def test_expected_stop_cost_includes_the_slow_tail(self) -> None:
        race = make_race_model(n_laps=40, p_slow=0.1, slow_threshold=3.0, slow_excess=4.0)
        no_tail = make_race_model(n_laps=40)
        assert race.pit.expected_green_s == pytest.approx(22.0 + 0.1 * 7.0)
        plans = _plans(race, "M-20-H", "M-15-H-30-H")
        extra = expected_times(race, plans) - expected_times(no_tail, plans)
        assert extra == pytest.approx([0.7, 2 * 0.7])  # per stop: P(slow) x mean slow extra

    def test_stint_cost_table(self) -> None:
        race = _simple_race(warmups={H: 0.7})
        table = stint_cost_table(race.lap, 4)
        # Hard, after a stop, 3 laps: ages 0,1,2 -> 0 + 0.1 + 0.2, warm-up on laps 1-2 of the stint.
        assert table[0, 0, 3] == pytest.approx(0.3 + 2 * 0.7)
        assert table[0, 1, 3] == pytest.approx(0.3)  # starting stint: no warm-up
        assert table[1, 1, 2] == pytest.approx(-1.0 + (-1.0 + 0.2))


class TestDraws:
    def test_reproducible_and_seed_dependent(self) -> None:
        race = make_race_model(sc_rate=0.02, vsc_rate=0.02, pit_se=0.5, pit_sigma=1.0, p_slow=0.2)
        a, b = draw_race(race, 500, 7), draw_race(race, 500, 7)
        c = draw_race(race, 500, 8)
        for name in ("draw_idx", "noise", "state", "pit_core", "pit_slow"):
            assert np.array_equal(getattr(a, name), getattr(b, name)), name
        assert not np.array_equal(a.noise, c.noise)

    def test_sc_mode_changes_only_the_timeline(self) -> None:
        race = make_race_model(sc_rate=0.05, vsc_rate=0.05, pit_se=0.5, pit_sigma=1.0, p_slow=0.2)
        model, off = draw_race(race, 300, 1, "model"), draw_race(race, 300, 1, "off")
        for name in ("draw_idx", "noise", "pit_core", "pit_slow"):
            assert np.array_equal(getattr(model, name), getattr(off, name)), name
        assert model.state.any() and not off.state.any()

    def test_stop_costs(self) -> None:
        race = make_race_model(
            pit_median=22.0, pit_se=0.4, pit_sigma=1.0, p_slow=0.1, slow_threshold=3.0
        )
        d = draw_race(race, 50_000, 3)
        assert (d.pit_core >= 0).all()
        assert d.pit_core.mean() == pytest.approx(22.0, abs=0.05)
        slow = d.pit_slow[d.pit_slow > 0]
        assert slow.size / d.pit_slow.size == pytest.approx(0.1, abs=0.01)
        assert slow.min() >= 3.0
        assert np.std(d.pit_core) == pytest.approx(np.hypot(0.4, 1.0), rel=0.05)

    def test_parameter_draws_come_from_the_bootstrap(self) -> None:
        race = make_race_model(fit=make_fit(n_draws=7))
        d = draw_race(race, 1000, 0)
        assert d.draw_idx.min() >= 0 and d.draw_idx.max() < 7
        assert d.n_sims == 1000


def test_lap_designs_shape_and_content() -> None:
    race = _simple_race()
    design = lap_designs(_plans(race, "S-2-H"), 4, race.lap)
    assert design.shape == (1, 2, 4, 4)
    hard, soft = design[0, 0], design[0, 1]
    assert soft[0].tolist() == [1, 1, 0, 0] and hard[0].tolist() == [0, 0, 1, 1]
    assert soft[1].tolist() == [0, 1, 0, 0] and hard[1].tolist() == [0, 0, 0, 1]


def test_green_and_neutral_states_are_the_only_ones() -> None:
    race = make_race_model(sc_rate=0.05, vsc_rate=0.05, p_lap1=0.2)
    d = draw_race(race, 200, 5)
    assert set(np.unique(d.state)) <= {GREEN_STATE, VSC_STATE, SC_STATE}
