"""Edge cases of the app's what-if layer (QA additions to test_app_data.py).

Covers: a pit override with the SC multiplier left at exactly 1 (the hazard
must be untouched), sc_probability bounds/monotonicity and its agreement with
the simulator's own Safety Car draws, and plans the race can't run.
"""

from __future__ import annotations

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from tests.conftest import REPO_ROOT
from tests.strategy_helpers import make_fit, make_race_model
from tyresim.app_data import (
    available_races,
    cumulative_gaps,
    expected_lap_times,
    sc_probability,
    with_overrides,
)
from tyresim.config import Settings
from tyresim.models.safety_car import KINDS
from tyresim.sim.engine import draw_race
from tyresim.sim.strategy import Strategy, StrategyError


def test_pit_override_with_multiplier_exactly_one_leaves_the_hazard_alone() -> None:
    race = make_race_model(sc_rate=0.02, vsc_rate=0.03, p_lap1=0.2, pit_se=1.0)
    out = with_overrides(race, sc_multiplier=1.0, pit_loss_s=25.0)
    assert out.hazard is race.hazard  # not rebuilt, no "override" source added
    assert "override" not in out.hazard.sources
    assert out.pit.median_s == 25.0 and out.pit.median_se_s == 0.0
    assert sc_probability(out) == sc_probability(race)
    # The integer 1 is the same as 1.0 (Streamlit sliders can hand back either).
    assert with_overrides(race, sc_multiplier=1).hazard is race.hazard


def test_pit_override_equal_to_the_fitted_median_still_drops_its_uncertainty() -> None:
    race = make_race_model(pit_median=22.0, pit_se=1.5)
    out = with_overrides(race, pit_loss_s=22.0)
    assert out.pit.median_s == 22.0
    assert out.pit.median_se_s == 0.0  # documented: an override is treated as known


@pytest.mark.parametrize(
    "kwargs",
    [
        {"sc_multiplier": float("inf")},
        {"sc_multiplier": -0.0001},
        {"pit_loss_s": -5.0},
        {"pit_loss_s": float("nan")},
    ],
)
def test_more_bad_overrides_are_refused(kwargs) -> None:
    with pytest.raises(ValueError):
        with_overrides(make_race_model(), **kwargs)


@settings(max_examples=60, deadline=None)
@given(
    sc=st.floats(0.0, 0.5),
    vsc=st.floats(0.0, 0.5),
    lap1=st.floats(0.0, 1.0),
    m1=st.floats(0.0, 3.0),
    m2=st.floats(0.0, 3.0),
)
def test_sc_probability_is_bounded_and_monotone_in_the_multiplier(sc, vsc, lap1, m1, m2) -> None:
    race = make_race_model(sc_rate=sc, vsc_rate=vsc, p_lap1=lap1)
    lo, hi = sorted((m1, m2))
    p_lo = sc_probability(with_overrides(race, sc_multiplier=lo))
    p_hi = sc_probability(with_overrides(race, sc_multiplier=hi))
    assert 0.0 <= p_lo <= 1.0 and 0.0 <= p_hi <= 1.0
    assert p_lo <= p_hi + 1e-12


@pytest.mark.parametrize(
    ("sc", "vsc", "lap1", "mult"), [(0.01, 0.01, 0.1, 1.0), (0.01, 0.015, 0.1, 3.0)]
)
def test_sc_probability_matches_the_simulated_frequency(sc, vsc, lap1, mult) -> None:
    """The headline metric agrees with what the Monte Carlo actually draws."""
    race = with_overrides(
        make_race_model(sc_rate=sc, vsc_rate=vsc, p_lap1=lap1), sc_multiplier=mult
    )
    state = draw_race(race, 20_000, seed=3, sc_mode="model").state
    simulated = float(state.any(axis=1).mean())
    # Formula adds per-lap rates (ignores the SC/VSC overlap): within ~1 point.
    assert sc_probability(race) == pytest.approx(simulated, abs=0.015)


def test_shipped_hazards_only_have_the_modelled_kinds() -> None:
    """sc_probability sums every rate key; extra keys would inflate it vs the simulator."""
    from tyresim.sim.race import load_race_model

    cfg = Settings(
        data_dir=REPO_ROOT / "data",
        artifacts_dir=REPO_ROOT / "artifacts",
        reports_dir=REPO_ROOT / "reports",
    )
    entry = next(r for r in available_races(cfg.artifacts_dir) if r.simulable)
    race = load_race_model(entry.season, str(entry.round), cfg)
    assert set(race.hazard.rate) <= set(KINDS)


def test_expected_lap_times_refuses_a_compound_the_race_doesnt_have() -> None:
    fit = make_fit(
        compounds=("HARD", "MEDIUM"),
        offsets={"MEDIUM": -0.4},
        betas={"HARD": 0.03, "MEDIUM": 0.06},
    )
    race = make_race_model(fit=fit)
    with pytest.raises(StrategyError):
        expected_lap_times(race, Strategy.parse("S-20-H"))
    with pytest.raises(StrategyError):
        cumulative_gaps(race, [Strategy.parse("M-20-H")], Strategy.parse("S-20-H"))


def test_cumulative_gap_of_the_reference_is_zero() -> None:
    race = make_race_model()
    ref = Strategy.parse("M-20-H")
    gaps = cumulative_gaps(race, [ref, Strategy.parse("S-15-H")], ref)
    np.testing.assert_array_equal(gaps["M-20-H"], np.zeros(race.n_laps))
    assert gaps["S-15-H"].shape == (race.n_laps,)
