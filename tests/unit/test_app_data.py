"""The Streamlit app's data layer: loaders on the committed artifacts, what-if overrides."""

from __future__ import annotations

import numpy as np
import pytest

from tests.conftest import REPO_ROOT
from tests.strategy_helpers import make_race_model
from tyresim.app_data import (
    AppDataError,
    available_races,
    cumulative_gaps,
    deg_comparison_rows,
    deg_skipped,
    distribution,
    expected_lap_times,
    load_deg,
    sc_probability,
    with_overrides,
)
from tyresim.config import Settings
from tyresim.sim.engine import draw_race, expected_times, simulate
from tyresim.sim.strategy import Strategy, StrategySet


def _repo_settings() -> Settings:
    return Settings(
        data_dir=REPO_ROOT / "data",
        artifacts_dir=REPO_ROOT / "artifacts",
        reports_dir=REPO_ROOT / "reports",
    )


def _plans(*labels: str) -> list[Strategy]:
    return [Strategy.parse(x) for x in labels]


# --- loaders on the committed artifacts and reports ---------------------------


def test_available_races_lists_every_season_with_names() -> None:
    races = available_races(REPO_ROOT / "artifacts")
    seasons = {r.season for r in races}
    assert {2024, 2025, 2026} <= seasons
    assert all(r.race_name for r in races)
    assert races == sorted(races, key=lambda r: (r.season, r.round))
    assert any(r.simulable for r in races)


def test_available_races_on_an_empty_dir(tmp_path) -> None:
    assert available_races(tmp_path) == []


def test_load_deg_returns_fit_laps_and_report_entries() -> None:
    cfg = _repo_settings()
    race = next(r for r in available_races(cfg.artifacts_dir) if r.has_deg)
    view = load_deg(cfg, race.season, race.round)
    assert view.fit.round == race.round
    assert view.summary is not None and view.summary["round"] == race.round
    if view.laps is not None:  # shipped with the repo (data/features)
        assert set(view.laps["compound"]) <= set(view.fit.spec.compounds)
        assert len(view.laps) == view.summary["model_ready_laps"]


def test_load_deg_without_a_model_is_an_error(settings: Settings) -> None:
    with pytest.raises(AppDataError, match="no degradation model"):
        load_deg(settings, 2026, 1)


def test_load_deg_without_laps_still_loads(tmp_path) -> None:
    cfg = _repo_settings().with_overrides(data_dir=tmp_path / "no-data")
    race = next(r for r in available_races(cfg.artifacts_dir) if r.has_deg)
    assert load_deg(cfg, race.season, race.round).laps is None


def test_deg_skipped_lists_the_reasons_in_round_order() -> None:
    rows = deg_skipped(_repo_settings(), 2026)
    assert rows, "2026 has races without a model (wet/disrupted, unfinished)"
    rounds = [int(r[0].split()[0][1:]) for r in rows]
    assert rounds == sorted(rounds)
    assert all(why for _, why in rows)


def test_deg_skipped_without_a_report(settings: Settings) -> None:
    assert deg_skipped(settings, 2026) == []


def test_unreadable_report_is_an_error(settings: Settings) -> None:
    path = settings.reports_dir / "deg" / "2026" / "fits.json"
    path.parent.mkdir(parents=True)
    path.write_text("{not json", encoding="utf-8")
    with pytest.raises(AppDataError, match="unreadable"):
        deg_skipped(settings, 2026)


def test_deg_comparison_rows() -> None:
    validation = {
        "mae": {"structured": 0.43, "constant": 0.44, "no_progress": 0.45, "gbm": None},
        "slope_error": {"structured": 0.09},
        "mae_prev": 0.5,
        "mae_structured_on_prev": 0.41,
        "n_stints_prev": 12,
    }
    rows = deg_comparison_rows(validation)
    assert rows[0] == ["Structured model (fuel/track + tyre curve)", "0.430", "0.090"]
    assert rows[1][2] == "-"
    assert len(rows) == 4  # gbm None is left out, previous race added
    assert rows[-1] == [
        "Baseline: the previous race's model (12 stints; structured 0.410 on them)",
        "0.500",
        "-",
    ]
    assert len(deg_comparison_rows({**validation, "mae_structured_on_prev": None})) == 3
    assert deg_comparison_rows(None) == []
    assert deg_comparison_rows({"mae": {}}) == []


# --- what-if overrides --------------------------------------------------------


def test_sc_multiplier_scales_and_caps_the_risk() -> None:
    race = make_race_model(sc_rate=0.02, vsc_rate=0.4, p_lap1=0.3)
    out = with_overrides(race, sc_multiplier=3.0)
    assert out.hazard.rate["SC"] == pytest.approx(0.06)
    assert out.hazard.rate["VSC"] == 1.0  # capped at certainty
    assert out.hazard.p_lap1 == pytest.approx(0.9)
    assert "override" in out.hazard.sources
    assert race.hazard.rate["SC"] == 0.02  # the original is untouched
    assert sc_probability(out) > sc_probability(race)


def test_sc_multiplier_zero_means_no_neutralisations() -> None:
    race = with_overrides(make_race_model(sc_rate=0.05, vsc_rate=0.05, p_lap1=0.2), sc_multiplier=0)
    assert sc_probability(race) == 0.0
    assert not draw_race(race, 200, seed=1, sc_mode="model").state.any()


def test_pit_override_replaces_the_median_and_records_it() -> None:
    race = make_race_model(pit_median=22.0, pit_se=1.5, p_slow=0.1)
    out = with_overrides(race, pit_loss_s=30.0)
    assert out.pit.median_s == 30.0 and out.pit.median_se_s == 0.0
    assert out.pit.p_slow == 0.1  # the slow-stop tail stays
    assert out.pit.sources["core"] == "app override: 30 s"
    plans = StrategySet.from_strategies(_plans("M-20-H", "M-15-H-35-M"), race.compounds, 57)
    # One extra stop costs 8 s more with the override: the 2-stop plan loses ground.
    d0 = np.diff(expected_times(race, plans))[0]
    d1 = np.diff(expected_times(out, plans))[0]
    assert d1 - d0 == pytest.approx(8.0)


def test_defaults_return_the_same_race() -> None:
    race = make_race_model()
    assert with_overrides(race) is race


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"sc_multiplier": -1.0}, "multiplier"),
        ({"sc_multiplier": float("nan")}, "multiplier"),
        ({"pit_loss_s": 0.0}, "pit loss"),
        ({"pit_loss_s": float("inf")}, "pit loss"),
    ],
)
def test_bad_overrides_are_refused(kwargs, match) -> None:
    with pytest.raises(ValueError, match=match):
        with_overrides(make_race_model(), **kwargs)


# --- extra simulator views ----------------------------------------------------


def test_distribution_uses_common_random_numbers() -> None:
    race = make_race_model(sc_rate=0.03, vsc_rate=0.03, pit_sigma=1.0, p_slow=0.1)
    times = distribution(race, _plans("M-20-H", "M-20-H", "S-15-H"), 300, 7, "model")
    assert times.shape == (3, 300)
    np.testing.assert_array_equal(times[0], times[1])
    # Same draws as the optimiser's simulate for the same seed and mode.
    plans = StrategySet.from_strategies(_plans("S-15-H"), race.compounds, race.n_laps)
    np.testing.assert_array_equal(times[2], simulate(race, plans, draw_race(race, 300, 7))[0])


@pytest.mark.parametrize("label", ["M-20-H", "S-12-M-30-H", "H-10-S-25-M-45-S"])
def test_expected_lap_times_sum_to_the_stage1_time(label) -> None:
    from tests.strategy_helpers import make_fit

    fit = make_fit(
        compounds=("HARD", "MEDIUM", "SOFT"),
        offsets={"MEDIUM": -0.4, "SOFT": -0.9},
        betas={"HARD": 0.03, "MEDIUM": 0.06, "SOFT": 0.1},
        warmups={"HARD": 0.8},
        cliffs={"SOFT": (15.0, 0.02)},
        gamma=-0.05,
        draw_sd=0.01,
    )
    race = make_race_model(fit=fit, p_slow=0.1, pit_median=21.0)
    plan = Strategy.parse(label)
    laps = expected_lap_times(race, plan)
    assert laps.shape == (race.n_laps,)
    one = StrategySet.from_strategies([plan], race.compounds, race.n_laps)
    assert laps.sum() == pytest.approx(expected_times(race, one)[0], abs=1e-6)
    for lap in plan.pit_laps:  # the stop cost lands on the in-lap
        assert laps[lap - 1] > laps[lap - 2] + race.pit.expected_green_s / 2


def test_cumulative_gaps_end_at_the_expected_time_difference() -> None:
    race = make_race_model()
    plans = _plans("M-20-H", "S-15-H")
    gaps = cumulative_gaps(race, plans, plans[0])
    np.testing.assert_allclose(gaps["M-20-H"], 0.0)
    packed = StrategySet.from_strategies(plans, race.compounds, race.n_laps)
    t = expected_times(race, packed)
    assert gaps["S-15-H"][-1] == pytest.approx(t[1] - t[0])
