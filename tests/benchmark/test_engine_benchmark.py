"""Performance budget (PROJECT_SPEC §8): 10,000 sims x 20 strategies x 70 laps < 3 s.

Run with:  uv run pytest -m benchmark --benchmark-only --no-cov
The test job in CI skips it (marker); a separate CI job runs it.
"""

from __future__ import annotations

import time

import numpy as np
import pytest

from tests.strategy_helpers import make_fit, make_race_model
from tyresim.sim.engine import draw_race, expected_times, simulate
from tyresim.sim.strategy import generate

pytestmark = pytest.mark.benchmark

SPEC_BUDGET_S = 3.0  # PROJECT_SPEC §8 performance budget
N_SIMS, N_PLANS, N_LAPS = 10_000, 20, 70


def _setup() -> tuple[object, object]:
    fit = make_fit(
        compounds=("HARD", "MEDIUM", "SOFT"),
        offsets={"MEDIUM": -0.4, "SOFT": -0.9},
        betas={"HARD": 0.03, "MEDIUM": 0.06, "SOFT": 0.11},
        warmups={"MEDIUM": 0.5},
        cliffs={"SOFT": (15.0, 0.02)},
        gamma=-0.05,
        n_draws=200,
        draw_sd=0.004,
    )
    race = make_race_model(
        n_laps=N_LAPS,
        fit=fit,
        sc_rate=0.01,
        vsc_rate=0.015,
        p_lap1=0.14,
        pit_se=0.5,
        pit_sigma=1.2,
        p_slow=0.11,
        caps={"HARD": 50, "MEDIUM": 40, "SOFT": 25},
    )
    plans = generate(N_LAPS, race.compounds, max_stops=3, min_stint=5, caps=race.caps)
    best = np.argsort(expected_times(race, plans), kind="stable")[:N_PLANS]
    return race, plans.subset(best)


def test_monte_carlo_budget(benchmark: pytest.FixtureRequest) -> None:
    race, plans = _setup()

    def run() -> np.ndarray:
        return simulate(race, plans, draw_race(race, N_SIMS, 42))

    totals = benchmark.pedantic(run, rounds=5, iterations=1, warmup_rounds=1)
    assert totals.shape == (N_PLANS, N_SIMS)
    stats = getattr(benchmark, "stats", None)
    if stats is not None:
        mean = stats.stats.mean
    else:  # --benchmark-disable: time it directly
        start = time.perf_counter()
        run()
        mean = time.perf_counter() - start
    assert mean < SPEC_BUDGET_S, f"{mean:.2f} s for {N_SIMS} sims x {N_PLANS} plans x {N_LAPS} laps"
