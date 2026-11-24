"""Two-stage optimiser: known optimum, screening, windows, baseline, reproducibility."""

from __future__ import annotations

import json

import numpy as np
import pytest

from tests.strategy_helpers import make_fit, make_race_model
from tyresim.sim.engine import expected_times
from tyresim.sim.optimise import (
    OptimiseError,
    _family_ids,
    optimise,
    race_context,
    screen,
)
from tyresim.sim.strategy import Strategy, generate

H, M, S = "HARD", "MEDIUM", "SOFT"


def _run(race: object, **kw: object) -> object:
    args = {
        "n_sims": 400,
        "seed": 7,
        "max_stops": 2,
        "min_stint": 5,
        "n_top": 30,
        "per_family": 3,
        "window_tolerance_s": 1.0,
        "table_rows": 10,
    } | kw
    return optimise(race, **args)


def _quiet_race(**kw: object) -> object:
    """No noise, no Safety Car, every stop costs exactly 22 s: MC mean == expected."""
    fit = make_fit(
        compounds=(H, M),
        offsets={M: -0.6},
        betas={H: 0.04, M: 0.10},
        gamma=-0.05,
        sigma=0.0,
        n_draws=5,
    )
    return make_race_model(n_laps=50, fit=fit, caps={H: 45, M: 40}, **kw)


class TestKnownOptimum:
    def test_finds_the_brute_force_best_one_stop(self) -> None:
        race = _quiet_race()
        result = _run(race, max_stops=1)
        plans = generate(50, race.compounds, max_stops=1, min_stint=5, caps=race.caps)
        exp = expected_times(race, plans)
        best = plans.strategy(int(np.argmin(exp)))
        assert result.rows[0].strategy == best
        assert result.rows[0].mean == pytest.approx(float(exp.min()), abs=1e-6)
        assert result.rows[0].std == pytest.approx(0.0, abs=1e-9)

    def test_analytic_pit_lap(self) -> None:
        # M then H: total tyre time f(p) = sum_{a<p} (-0.6 + 0.1a) + sum_{a<50-p} 0.04a.
        race = _quiet_race()
        result = _run(race, max_stops=1)
        cost = {
            p: sum(-0.6 + 0.10 * a for a in range(p)) + sum(0.04 * a for a in range(50 - p))
            for p in range(10, 41)
        }
        best_m_h = min(cost, key=cost.get)
        row = next(r for r in result.rows if r.strategy.family == "M-H")
        assert row.strategy.pit_laps == (best_m_h,)
        (window,) = result.windows_for("M-H")
        assert window.first <= best_m_h <= window.last
        inside = [p for p, c in cost.items() if c <= cost[best_m_h] + 1.0]
        assert (window.first, window.last) == (min(inside), max(inside))


class TestScreening:
    def test_per_family_cap(self) -> None:
        exp = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0])
        fam = np.array([0, 0, 0, 1, 1, 2])
        assert screen(exp, fam, keep=4, per_family=2).tolist() == [0, 1, 3, 4]
        assert screen(exp, fam, keep=10, per_family=1).tolist() == [0, 3, 5]

    def test_family_ids_distinguish_sequences(self) -> None:
        seq = np.array([[0, 1, -1, -1], [1, 0, -1, -1], [0, 1, 1, -1], [0, 1, -1, -1]])
        ids = _family_ids(seq)
        assert ids[0] == ids[3] and len({*ids.tolist()}) == 3

    def test_one_row_per_family_and_simulated_count(self) -> None:
        result = _run(_quiet_race(), n_top=12, per_family=2)
        families = [r.strategy.family for r in result.rows]
        assert len(families) == len(set(families))
        assert result.n_simulated <= 12
        assert result.n_candidates > result.n_simulated


class TestStatistics:
    def test_spread_and_sensitivity_columns(self) -> None:
        race = make_race_model(
            sc_rate=0.02, vsc_rate=0.02, p_lap1=0.1, pit_se=0.5, pit_sigma=1.0, p_slow=0.1
        )
        result = _run(race, n_sims=2000)
        for r in result.rows:
            assert r.p10 <= r.p50 <= r.p90 <= r.cvar90
            assert r.std > 0
            assert 1 <= r.rank_no_sc <= len(result.rows) and 1 <= r.rank_forced_sc <= len(
                result.rows
            )
            assert r.mean_forced_sc > r.mean_no_sc  # a forced Safety Car slows everyone
            assert r.gap_p10 <= r.gap_p90
        top = result.rows[0]
        assert top.gap_p10 == top.gap_p90 == 0.0 and top.p_beats_best == 0.0
        assert sorted(r.mean for r in result.rows) == [r.mean for r in result.rows]

    def test_baseline_beating_itself_is_impossible(self) -> None:
        race = _quiet_race()
        best = _run(race, max_stops=1).rows[0].strategy
        result = _run(_quiet_race(baseline=best), max_stops=1)
        assert result.baseline is not None and result.baseline.strategy == best
        assert result.baseline.p_beats_baseline == 0.0
        assert result.rows[0].p_beats_baseline == 0.0  # it *is* the baseline

    def test_baseline_outside_the_search_space_is_still_scored(self) -> None:
        plan = Strategy((M, H), (45,))  # a 45-lap medium stint: over the 40-lap cap
        result = _run(_quiet_race(baseline=plan), max_stops=1)
        assert result.baseline is not None and result.baseline.strategy == plan
        assert "outside the search space" in result.baseline_note
        assert all(r.p_beats_baseline == 1.0 for r in result.rows)

    def test_no_baseline(self) -> None:
        result = _run(_quiet_race())
        assert result.baseline is None
        assert all(r.p_beats_baseline is None for r in result.rows)
        assert result.baseline_note == "test: no baseline"


class TestOutput:
    def test_json_is_reproducible_and_seeded(self) -> None:
        race = make_race_model(sc_rate=0.02, vsc_rate=0.02, pit_se=0.5, pit_sigma=1.0, p_slow=0.1)
        a = _run(race, context=race_context(race)).to_json()
        b = _run(race, context=race_context(race)).to_json()
        c = _run(race, seed=8).to_json()
        assert a == b and a != c
        data = json.loads(a)
        assert data["seed"] == 7 and data["n_sims"] == 400
        assert data["ranking"][0]["windows"]
        assert data["context"]["pit"]["median_s"] == 22.0

    def test_table_rows_limit(self) -> None:
        assert len(_run(_quiet_race(), table_rows=2).rows) == 2


class TestErrors:
    def test_no_legal_plan(self) -> None:
        race = make_race_model(n_laps=80, caps={H: 20, M: 20, S: 10})
        with pytest.raises(OptimiseError, match="no legal plan"):
            _run(race, max_stops=1)

    def test_too_few_sims(self) -> None:
        with pytest.raises(OptimiseError, match="n_sims"):
            _run(_quiet_race(), n_sims=1)
