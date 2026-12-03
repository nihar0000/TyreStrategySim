"""Time budget for the reactive Safety Car policy search (Phase 6).

5 base plans x 10,000 simulated races x 70 laps, two trigger options, must
finish within the simulator's 3 s budget (PROJECT_SPEC §8). A plain timing
test rather than a pytest-benchmark one: it runs in the ordinary test job
and isn't part of the >30 % regression gate, whose baseline holds only the
engine benchmark. The policy search itself takes about 0.7 s on the owner's
laptop (this synthetic race, optimiser not included), so the margin is wide.
"""

from __future__ import annotations

import time

import numpy as np

from tests.strategy_helpers import make_fit, make_race_model
from tyresim.sim.engine import expected_times
from tyresim.sim.policy import evaluate_policies
from tyresim.sim.strategy import Strategy, generate

SPEC_BUDGET_S = 3.0  # PROJECT_SPEC §8 performance budget
N_SIMS, N_BASES, N_LAPS = 10_000, 5, 70


def _bases(race: object) -> list[Strategy]:
    plans = generate(N_LAPS, race.compounds, max_stops=3, min_stint=5, caps=race.caps)
    best: dict[str, Strategy] = {}
    for i in np.argsort(expected_times(race, plans), kind="stable"):
        s = plans.strategy(int(i))
        best.setdefault(s.family, s)
        if len(best) == N_BASES:
            break
    return list(best.values())


def test_policy_search_budget() -> None:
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
    bases = _bases(race)
    start = time.perf_counter()
    res = evaluate_policies(
        race, bases, n_sims=N_SIMS, seed=42, min_stint=5, kinds_options=[{"SC"}, {"SC", "VSC"}]
    )
    elapsed = time.perf_counter() - start
    assert len(res.rows) == N_BASES
    assert elapsed < SPEC_BUDGET_S, f"{elapsed:.2f} s for {N_BASES} plans x {N_SIMS} sims"
