"""Property tests for the degradation curve and the pooling maths (hypothesis)."""

from __future__ import annotations

import numpy as np
from hypothesis import given, settings
from hypothesis import strategies as st

from tyresim.models.degradation import CompoundForm, DegSpec, deg_curve
from tyresim.models.pooling import pool_compound, shrink_draws

slope = st.floats(min_value=0.0, max_value=0.5, allow_nan=False)
cliff = st.floats(min_value=0.0, max_value=0.05, allow_nan=False)
onset = st.floats(min_value=1.0, max_value=40.0, allow_nan=False)


def _spec(cliff_age: float | None) -> DegSpec:
    return DegSpec(("HARD",), (1,), {"HARD": CompoundForm(cliff_age=cliff_age)}, 2)


@given(beta=slope, delta=cliff, a_star=onset)
def test_more_deg_never_makes_an_older_tyre_faster(
    beta: float, delta: float, a_star: float
) -> None:
    """With beta >= 0 and delta >= 0, seconds lost never fall as the tyre ages."""
    spec = _spec(a_star)
    params = np.zeros(len(spec.param_names))
    params[spec.param_names.index("beta:HARD")] = beta
    params[spec.param_names.index("cliff:HARD")] = delta
    curve = deg_curve(spec, params, "HARD", np.arange(1, 60, dtype=float))
    assert np.all(np.diff(curve) >= -1e-12)


@given(beta=slope, extra=st.floats(min_value=0.0, max_value=0.3), a_star=onset)
def test_steeper_slope_costs_more_over_any_stint(beta: float, extra: float, a_star: float) -> None:
    """A long stint on a faster-wearing tyre is never quicker in total."""
    spec = _spec(a_star)
    base = np.zeros(len(spec.param_names))
    base[spec.param_names.index("beta:HARD")] = beta
    worse = base.copy()
    worse[spec.param_names.index("beta:HARD")] = beta + extra
    ages = np.arange(1, 40, dtype=float)
    assert deg_curve(spec, worse, "HARD", ages).sum() >= deg_curve(spec, base, "HARD", ages).sum()


race = st.tuples(
    st.floats(min_value=0.0, max_value=0.3, allow_nan=False),
    st.floats(min_value=0.001, max_value=0.1, allow_nan=False),
)


@settings(max_examples=60)
@given(st.lists(race, min_size=3, max_size=10))
def test_pooling_stays_between_race_and_season_and_keeps_spread(
    races: list[tuple[float, float]],
) -> None:
    slopes = [(i + 1, "HARD", b, se) for i, (b, se) in enumerate(races)]
    p = pool_compound(2024, 2, slopes, min_races=3)
    for r in p.races:
        lo, hi = sorted((r.beta, p.season_mean))
        assert lo - 1e-12 <= r.pooled <= hi + 1e-12  # a convex blend
        assert 0.0 < r.pooled_se <= r.se + 1e-12  # pooling never adds or removes all doubt
    draws = np.random.default_rng(0).normal(p.races[0].beta, p.races[0].se, 500)
    assert np.std(shrink_draws(draws, p.races[0])) > 0
