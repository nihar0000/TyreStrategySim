"""Behaviour pinned down after the Phase 3 PR review.

Covers the review's findings: the published baseline row, NaN guards, stale
or refused artifacts, silent compound exclusion, measurement fallbacks, and
the probe tests that killed surviving mutants (pit-loss reference, slow-stop
term, seed, SC ranks, venue lap-1 counting).
"""

from __future__ import annotations

import math
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from tests.strategy_helpers import make_facts, make_fit, make_race_model
from tyresim.config import Settings
from tyresim.eval.optimise_report import clock
from tyresim.features.race_facts import (
    RACE_FACTS_VERSION,
    Baseline,
    RaceFacts,
    RealStint,
    RealStrategy,
    baseline_strategy,
)
from tyresim.models.pit_loss import (
    GREEN,
    NEUTRAL_VSC,
    PitLossModel,
    StopCounts,
    StopSample,
    measure_stops,
    neutral_multipliers,
    pit_model_problem,
    slow_stop_tail,
)
from tyresim.models.safety_car import estimate_hazard
from tyresim.sim.engine import SimulationError, draw_race, expected_times, simulate
from tyresim.sim.optimise import optimise, race_context
from tyresim.sim.race import RaceModelError, build_race_model
from tyresim.sim.strategy import Strategy, StrategySet

H, M, S = "HARD", "MEDIUM", "SOFT"


def _kw(**over: object) -> dict[str, object]:
    return {
        "n_sims": 400,
        "max_stops": 2,
        "min_stint": 5,
        "n_top": 30,
        "per_family": 3,
        "window_tolerance_s": 1.0,
        "table_rows": 10,
    } | over


def _pit(
    round_num: int = 1, green: float = 22.0, n: int = 8, vsc: tuple[float, ...] = ()
) -> PitLossModel:
    samples = tuple(StopSample(i, 20, GREEN, green + 0.1 * i, M, H, None) for i in range(n))
    samples += tuple(StopSample(50 + i, 20, NEUTRAL_VSC, v, M, H, None) for i, v in enumerate(vsc))
    return PitLossModel(2024, round_num, f"R{round_num}", samples, StopCounts(), min_green_stops=5)


# ---------------------------------------------------------------------------
# Optimiser output
# ---------------------------------------------------------------------------


class TestBaselineRow:
    def test_baseline_outside_the_table_has_real_gaps_and_no_rank(self) -> None:
        fit = make_fit(compounds=(H, M), offsets={M: -0.6}, betas={H: 0.04, M: 0.10}, sigma=0.0)
        plan = Strategy((M, H), (45,))  # over the 40-lap medium cap: never a table row
        race = make_race_model(n_laps=50, fit=fit, caps={H: 45, M: 40}, baseline=plan)
        result = optimise(race, seed=1, **_kw(max_stops=1))
        b = result.baseline
        assert b is not None and b.strategy == plan
        assert b.rank_no_sc is None and b.rank_forced_sc is None
        assert b.gap_p10 > 0 and b.gap_p90 >= b.gap_p10  # slower than the best plan
        assert b.p_beats_best == 0.0
        data = result.to_dict()
        assert data["baseline"]["rank_no_sc"] is None
        assert data["baseline"]["gap_to_best_p10_s"] > 0

    def test_baseline_that_is_a_row_is_reported_as_that_row(self) -> None:
        race = make_race_model(n_laps=50, caps={H: 45, M: 40, S: 20})
        best = optimise(race, seed=1, **_kw()).rows[0].strategy
        result = optimise(replace(race, baseline=best, baseline_note=""), seed=1, **_kw())
        assert result.baseline is not None and result.baseline.rank_no_sc is not None

    def test_search_settings_are_recorded(self) -> None:
        data = optimise(make_race_model(), seed=1, **_kw()).to_dict()
        assert data["search"] == {
            "max_stops": 2,
            "min_stint_laps": 5,
            "n_top_strategies": 30,
            "per_family": 3,
            "window_tolerance_s": 1.0,
            "table_rows": 10,
        }

    def test_ranks_are_within_the_table(self) -> None:
        race = make_race_model(sc_rate=0.03, vsc_rate=0.03, p_lap1=0.1, caps={H: 45, M: 40, S: 25})
        rows = optimise(race, seed=3, **_kw(n_sims=1000, table_rows=3)).rows
        assert len(rows) == 3
        assert sorted(r.rank_no_sc for r in rows) == [1, 2, 3]
        assert sorted(r.rank_forced_sc for r in rows) == [1, 2, 3]


def test_sc_ranks_follow_their_columns() -> None:
    race = make_race_model(
        sc_rate=0.03, vsc_rate=0.03, p_lap1=0.1, pit_se=0.5, pit_sigma=1.0, p_slow=0.1
    )
    rows = optimise(race, seed=3, **_kw(n_sims=2000, table_rows=100)).rows
    expect_no = (
        np.argsort(np.argsort([r.mean_no_sc for r in rows], kind="stable"), kind="stable") + 1
    )
    expect_fc = (
        np.argsort(np.argsort([r.mean_forced_sc for r in rows], kind="stable"), kind="stable") + 1
    )
    assert [r.rank_no_sc for r in rows] == expect_no.tolist()
    assert [r.rank_forced_sc for r in rows] == expect_fc.tolist()


def test_seed_changes_the_result_with_the_same_context() -> None:
    race = make_race_model(sc_rate=0.02, vsc_rate=0.02, pit_se=0.5, pit_sigma=1.0, p_slow=0.1)
    ctx = race_context(race)
    a = optimise(race, seed=7, context=ctx, **_kw()).to_dict()["ranking"]
    c = optimise(race, seed=8, context=ctx, **_kw()).to_dict()["ranking"]
    assert a != c


@pytest.mark.parametrize(
    ("seconds", "text"),
    [(5399.97, "1:30:00.0"), (5459.96, "1:31:00.0"), (5381.27, "1:29:41.3"), (59.99, "0:01:00.0")],
)
def test_clock_never_prints_sixty_seconds(seconds: float, text: str) -> None:
    assert clock(seconds) == text


def test_clock_shows_nan_as_nan() -> None:
    assert clock(math.nan) == "NaN"


# ---------------------------------------------------------------------------
# Engine guards and the slow-stop term
# ---------------------------------------------------------------------------


def test_monte_carlo_mean_matches_stage_one_with_slow_stops() -> None:
    race = make_race_model(
        n_laps=40, p_slow=0.2, slow_threshold=3.0, slow_excess=4.0, pit_sigma=0.5
    )
    plans = StrategySet.from_strategies(
        [Strategy.parse("M-20-H"), Strategy.parse("M-13-H-27-H")], race.compounds, 40
    )
    t = simulate(race, plans, draw_race(race, 40_000, 1, "off"))
    assert t.mean(axis=1) == pytest.approx(expected_times(race, plans), abs=0.15)


def test_nan_parameters_never_become_a_ranking() -> None:
    race = make_race_model(n_laps=40)
    beta = race.lap.beta.copy()
    beta[0, 1] = np.nan
    broken = replace(race, lap=replace(race.lap, beta=beta))
    plans = StrategySet.from_strategies([Strategy.parse("M-20-H")], race.compounds, 40)
    with pytest.raises(SimulationError, match="non-finite"):
        simulate(broken, plans, draw_race(broken, 50, 1))
    with pytest.raises(SimulationError, match="non-finite"):
        expected_times(broken, plans)


def test_stage_one_checks_the_compound_order() -> None:
    race = make_race_model(n_laps=40)
    other = StrategySet.from_strategies([Strategy.parse("M-20-H")], (M, H, S), 40)
    with pytest.raises(SimulationError, match="compounds"):
        expected_times(race, other)


# ---------------------------------------------------------------------------
# Race model: refusals and explained exclusions
# ---------------------------------------------------------------------------


def _build(**over: object) -> object:
    facts = over.pop("facts", make_facts(stint_caps={H: 45, M: 38}))
    kw = {
        "fit": make_fit(compounds=(H, M)),
        "facts": facts,
        "history": [facts],
        "pit_model": _pit(),
        "season_pit": [_pit()],
        "season_deg": None,
        "cfg": Settings(),
    } | over
    return build_race_model(**kw)


class TestRaceModelRefusals:
    def test_wet_race(self) -> None:
        with pytest.raises(RaceModelError, match="wet"):
            _build(facts=make_facts(dry=False))

    def test_race_facts_of_another_version(self) -> None:
        with pytest.raises(RaceModelError, match="race facts are version"):
            _build(facts=replace(make_facts(), version="race-facts-1"))

    def test_too_few_stops_for_the_current_config(self) -> None:
        with pytest.raises(RaceModelError, match="green-flag stops"):
            _build(cfg=Settings(pit_min_green_stops=9))  # the model was fitted needing 5

    def test_non_finite_sigma(self) -> None:
        fit = replace(make_fit(compounds=(H, M)), sigma_pooled=math.nan)
        with pytest.raises(RaceModelError, match="non-finite"):
            _build(fit=fit)

    def test_compound_without_a_cap_is_left_out_with_a_reason(self) -> None:
        race = _build(facts=make_facts(stint_caps={H: 45}))
        assert race.caps == {H: 45}
        assert race.excluded_compounds[M] == "no observed stints to cap its stint length"

    def test_compound_whose_cap_is_below_the_minimum_stint(self) -> None:
        race = _build(facts=make_facts(stint_caps={H: 45, M: 3}))
        assert M not in race.caps
        assert "minimum stint" in race.excluded_compounds[M]


# ---------------------------------------------------------------------------
# Pit loss and Safety Car measurements
# ---------------------------------------------------------------------------


def test_green_stop_reference_uses_compound_lap_and_used_set_age() -> None:
    """Lap times generated from the model itself, plus 12 s / 10 s on the
    in-lap / out-lap: the measured loss must be exactly 22 s. Catches a
    reference on the wrong compound, lap number or tyre age."""
    fit = make_fit(
        compounds=(H, M), intercept=100.0, gamma=-0.1, offsets={M: -1.0}, betas={H: 0.02, M: 0.10}
    )

    def model(n: int, c: str, age: int) -> float:
        return 100.0 - 0.1 * n + (-1.0 if c == M else 0.0) + (0.10 if c == M else 0.02) * age

    t0 = pd.Timestamp("2024-03-02T15:00:00Z")
    rows = []
    for d in range(1, 7):
        t = t0
        for n in range(1, 11):
            lap = (
                model(n, M, 3 + n - 1) if n <= 5 else model(n, H, n - 6)
            )  # MEDIUM: used set, age 3
            lap += 12.0 if n == 5 else 10.0 if n == 6 else 0.0
            rows.append(
                {
                    "driver_number": d,
                    "lap_number": n,
                    "lap_time_s": lap,
                    "date_start": t,
                    "flag_inlap": n == 5,
                    "flag_outlap": n == 6,
                }
            )
            t = t + pd.Timedelta(lap, unit="s")
    strategies = tuple(
        RealStrategy(d, (RealStint(M, 1, 5, 3), RealStint(H, 6, 10, 0)), 10, True, (True,))
        for d in range(1, 7)
    )
    facts = RaceFacts(
        2024, 1, "Tiny", None, 10, True, False, strategies, None, (), (), (), 9, (), ()
    )
    pits = pd.DataFrame(
        {"driver_number": [], "lap_number": [], "pit_duration_s": [], "lane_duration_s": []}
    )
    samples, _ = measure_stops(
        pd.DataFrame(rows), facts, pits, [], fit, Settings(pit_loss_min_s=1.0)
    )
    assert [s.loss_s for s in samples] == pytest.approx([22.0] * 6, abs=1e-6)


def test_refused_pit_models_never_shape_other_races_numbers() -> None:
    good = [_pit(r, vsc=(13.0,) * 3) for r in (2, 3)]
    garbage = _pit(4, green=55.0, vsc=(1.0,) * 20)  # median outside 10-40 s
    assert pit_model_problem(garbage, Settings()) is not None
    cfg = Settings(pit_neutral_min_stops=5, pit_tail_min_slow_stops=1)
    with_garbage = neutral_multipliers([*good, garbage], cfg, exclude=None)
    assert (
        with_garbage[NEUTRAL_VSC].value
        == neutral_multipliers(good, cfg, exclude=None)[NEUTRAL_VSC].value
    )
    assert "1 race(s) left out" in slow_stop_tail([*good, garbage], cfg, exclude=None).source


def test_vsc_multiplier_outside_zero_one_falls_back_to_config() -> None:
    models = [_pit(r, vsc=(30.0,) * 3) for r in (1, 2)]  # VSC stops dearer than green ones
    out = neutral_multipliers(models, Settings(vsc_pit_loss_multiplier=0.6), exclude=None)
    assert out[NEUTRAL_VSC].value == 0.6
    assert "outside (0, 1]" in out[NEUTRAL_VSC].source


def test_implausible_sc_lap_factor_is_not_used() -> None:
    history = [make_facts(2024, 1, venue="a", vsc_ratios=[1.02] * 20)]
    h = estimate_hazard(
        history,
        season=2024,
        round_num=99,
        venue=None,
        cfg=Settings(vsc_lap_time_factor_fallback=1.3),
    )
    assert h.lap_factor["VSC"] == 1.3
    assert h.sources["lap_factor:VSC"].startswith("config (measured 1.02")


def test_lap1_deployments_do_not_raise_venue_risk() -> None:
    history = [make_facts(2025, r, venue="street", events=[("SC", 1, 3)]) for r in (1, 2)]
    history.append(make_facts(2026, 1, venue="other"))
    h = estimate_hazard(history, season=2026, round_num=9, venue="street", cfg=Settings())
    assert h.venue_observed == 0  # lap-1 incidents are the lap-1 bump, not venue risk


# ---------------------------------------------------------------------------
# Baseline from confirmed stops
# ---------------------------------------------------------------------------


def _run(driver: int, pit: int, confirmed: bool) -> RealStrategy:
    stints = (RealStint(M, 1, pit, 0), RealStint(H, pit + 1, 50, 0))
    return RealStrategy(driver, stints, 50, True, (confirmed,))


def test_baseline_uses_confirmed_stops_when_there_are_any() -> None:
    # Two drivers whose stint table is off (unconfirmed, lap 32) and two confirmed at lap 26-27.
    b = baseline_strategy(
        (_run(1, 32, False), _run(2, 32, False), _run(3, 26, True), _run(4, 27, True))
    )
    assert b is not None
    assert b.pit_laps == (27,) and b.confirmed_only and b.n_finishers == 2


def test_baseline_falls_back_to_every_finisher_and_says_so() -> None:
    b = baseline_strategy((_run(1, 30, False), _run(2, 32, False)))
    assert b is not None and not b.confirmed_only and b.pit_laps == (31,)


def test_race_facts_version_is_current() -> None:
    assert make_facts().version == RACE_FACTS_VERSION == "race-facts-2"
    assert Baseline((M, H), (20,), 1, 1).confirmed_only
