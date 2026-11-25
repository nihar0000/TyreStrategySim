"""Pit-loss model: stop measurement, race core, season tail and SC/VSC multipliers."""

from __future__ import annotations

import math
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest
import structlog

from tests.strategy_helpers import make_fit
from tests.synthetic import RaceSpec, build
from tyresim.config import Settings
from tyresim.data.clean import (
    NEUTRAL_RED,
    NEUTRAL_SC,
    NEUTRAL_VSC,
    Neutralisation,
    apply_cleaning_rules,
    neutralisations,
)
from tyresim.features.race_facts import (
    RaceFacts,
    RealStint,
    RealStrategy,
    ScEvent,
    build_race_facts,
)
from tyresim.models.pit_loss import (
    GREEN,
    MEDIAN_SE_FACTOR,
    PitLossModel,
    StopCounts,
    StopSample,
    fit_pit_loss,
    measure_stops,
    neutral_multipliers,
    slow_stop_tail,
    stop_kind,
)

LOG = structlog.get_logger("test")
T0 = pd.Timestamp("2024-03-02T15:00:00Z")


# ---------------------------------------------------------------------------
# Green stops on the synthetic race (known +20 s on the in-lap and out-lap)
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def synthetic() -> tuple[pd.DataFrame, RaceFacts, pd.DataFrame, list[Neutralisation]]:
    data = build(RaceSpec(n_drivers=6))
    clean, _ = apply_cleaning_rules(data, Settings(), LOG)
    facts = build_race_facts(clean, data.stints, data.race_control, venue=None, cfg=Settings())
    periods = neutralisations(clean, data.race_control, restart_link_laps=6)
    return clean, facts, data.pits, periods


def _synthetic_fit() -> object:
    # Matches tests/synthetic.py: 90 s base, +0.3 s per driver, 0.05 s/lap deg, no fuel.
    return make_fit(
        compounds=("HARD", "SOFT"),
        drivers=(1, 2, 3, 4, 5, 6),
        intercept=90.0,
        betas={"HARD": 0.05, "SOFT": 0.05},
        driver_effects={d: 0.3 * (d - 1) for d in range(2, 7)},
    )


class TestGreenStops:
    def test_recovers_the_known_loss(self, synthetic: tuple) -> None:
        clean, facts, pits, periods = synthetic
        samples, counts = measure_stops(clean, facts, pits, periods, _synthetic_fit(), Settings())
        assert counts.total == counts.measured == 6
        assert all(s.kind == GREEN for s in samples)
        # +20 s in-lap and +20 s out-lap; lap noise has sigma 0.1 s per lap.
        assert np.median([s.loss_s for s in samples]) == pytest.approx(40.0, abs=0.2)
        assert all(s.lane_s == 22.0 for s in samples)
        assert {(s.in_compound, s.out_compound) for s in samples} == {("SOFT", "HARD")}

    def test_race_core_and_flags(self, synthetic: tuple) -> None:
        clean, facts, pits, periods = synthetic
        cfg = Settings(pit_loss_max_s=60.0)
        model = fit_pit_loss(clean, facts, pits, periods, _synthetic_fit(), cfg)
        assert model.usable and model.n_green == 6
        assert model.green_median == pytest.approx(40.0, abs=0.2)
        q1, q3 = model.green_quartiles
        assert model.green_sigma == pytest.approx((q3 - q1) / 1.349)
        assert model.green_median_se == pytest.approx(
            MEDIAN_SE_FACTOR * model.green_sigma / math.sqrt(6)
        )
        assert model.lane_median == 22.0
        assert model.flags == ()
        # The default 10-40 s band flags a 40.x s median as out of range.
        flagged = fit_pit_loss(clean, facts, pits, periods, _synthetic_fit(), Settings())
        assert "pit_loss_out_of_range" in {f.code for f in flagged.flags}

    def test_too_few_green_stops_is_flagged(self, synthetic: tuple) -> None:
        clean, facts, pits, periods = synthetic
        cfg = Settings(pit_min_green_stops=7, pit_loss_max_s=60.0)
        model = fit_pit_loss(clean, facts, pits, periods, _synthetic_fit(), cfg)
        assert not model.usable
        assert {f.code for f in model.flags} == {"pit_too_few_green_stops"}

    def test_car_or_compound_outside_the_model_is_skipped(self, synthetic: tuple) -> None:
        clean, facts, pits, periods = synthetic
        fit = make_fit(compounds=("HARD", "SOFT"), drivers=(1, 2, 3))
        _, counts = measure_stops(clean, facts, pits, periods, fit, Settings())
        assert (counts.measured, counts.not_in_model) == (3, 3)
        no_soft = make_fit(compounds=("HARD", "MEDIUM"), drivers=(1, 2, 3, 4, 5, 6))
        _, counts = measure_stops(clean, facts, pits, periods, no_soft, Settings())
        assert (counts.measured, counts.not_in_model) == (0, 6)

    def test_lap_time_missing_is_counted(self) -> None:
        data = build(RaceSpec(n_drivers=6, missing_time={(2, 15)}))
        clean, _ = apply_cleaning_rules(data, Settings(), LOG)
        facts = build_race_facts(clean, data.stints, data.race_control, venue=None, cfg=Settings())
        _, counts = measure_stops(clean, facts, data.pits, [], _synthetic_fit(), Settings())
        assert (counts.measured, counts.missing_time) == (5, 1)


# ---------------------------------------------------------------------------
# A tiny hand-built race: cars 1-3 pit on lap 5, cars 4-6 stay out
# ---------------------------------------------------------------------------


def _tiny(
    *,
    in_lap: float = 145.0,
    out_lap: float = 152.0,
    sc: float = 140.0,
    sc_laps: tuple[int, ...] = (5, 6),
) -> pd.DataFrame:
    rows = []
    for d in range(1, 7):
        t = T0
        for n in range(1, 11):
            pit = d <= 3
            lap = sc if n in sc_laps else 100.0
            if pit and n == 5:
                lap = in_lap
            if pit and n == 6:
                lap = out_lap
            rows.append(
                {
                    "driver_number": d,
                    "lap_number": n,
                    "lap_time_s": lap,
                    "date_start": t,
                    "flag_inlap": pit and n == 5,
                    "flag_outlap": pit and n == 6,
                }
            )
            t = t + pd.Timedelta(lap, unit="s")
    return pd.DataFrame(rows)


def _facts(
    *, confirmed: bool = True, in_lap: int = 5, events: tuple[ScEvent, ...] = ()
) -> RaceFacts:
    pitters = tuple(
        RealStrategy(
            d,
            (RealStint("MEDIUM", 1, in_lap, 0), RealStint("HARD", in_lap + 1, 10, 0)),
            10,
            True,
            (confirmed,),
        )
        for d in (1, 2, 3)
    )
    stayers = tuple(RealStrategy(d, (RealStint("MEDIUM", 1, 10, 0),), 10, True) for d in (4, 5, 6))
    return RaceFacts(
        season=2024,
        round=1,
        race_name="Tiny Grand Prix",
        venue=None,
        n_laps=10,
        dry=True,
        excluded=False,
        strategies=pitters + stayers,
        baseline=None,
        stint_caps=(),
        tyre_life_quantiles=(),
        sc_events=events,
        exposure_laps=9,
        sc_lap_ratios=(),
        vsc_lap_ratios=(),
    )


def _window(start_s: float, end_s: float, kind: str = NEUTRAL_SC) -> list[Neutralisation]:
    return [
        Neutralisation(
            kind, T0 + pd.Timedelta(start_s, unit="s"), T0 + pd.Timedelta(end_s, unit="s"), 5, 6
        )
    ]


_PITS = pd.DataFrame(
    {
        "driver_number": [1, 2, 3],
        "lap_number": [5, 5, 5],
        "pit_duration_s": [22.0, 22.0, None],
        "lane_duration_s": [None, 21.5, None],
    }
)
_TINY_FIT = make_fit(
    compounds=("HARD", "MEDIUM"),
    drivers=(1, 2, 3, 4, 5, 6),
    intercept=100.0,
    betas={"HARD": 0.0, "MEDIUM": 0.0},
)


class TestNeutralStops:
    def test_sc_stop_measured_against_cars_that_stayed_out(self) -> None:
        # Laps 5-6 under SC (400.5 s to 670 s: inside lap 5 and 6 for all cars).
        clean = _tiny()
        facts = _facts(events=(ScEvent(NEUTRAL_SC, 5, 6),))
        samples, counts = measure_stops(
            clean, facts, _PITS, _window(400.5, 670.0), _TINY_FIT, Settings()
        )
        assert counts.measured == 3
        assert {s.kind for s in samples} == {NEUTRAL_SC}
        assert all(s.loss_s == pytest.approx((145 + 152) - (140 + 140)) for s in samples)
        # Lane time: lane_duration_s, else pit_duration_s, else unknown.
        assert [s.lane_s for s in samples] == [22.0, 21.5, None]

    def test_sc_window_runs_to_the_end_of_the_neutralisation(self) -> None:
        # SC over laps 5-7: lap 7 (where the pitted car catches the train back)
        # counts too. Pitters lap 7 in 130 s, stayers 140 s.
        clean = _tiny(sc_laps=(5, 6, 7))
        clean.loc[(clean["driver_number"] <= 3) & (clean["lap_number"] == 7), "lap_time_s"] = 130.0
        facts = _facts(events=(ScEvent(NEUTRAL_SC, 5, 7),))
        samples, _ = measure_stops(
            clean, facts, _PITS, _window(400.5, 670.0), _TINY_FIT, Settings()
        )
        assert all(s.loss_s == pytest.approx((145 + 152 + 130) - 3 * 140) for s in samples)

    def test_vsc_stop(self) -> None:
        clean = _tiny()
        facts = _facts(events=(ScEvent(NEUTRAL_VSC, 5, 6),))
        periods = _window(400.5, 670.0, NEUTRAL_VSC)
        samples, _ = measure_stops(clean, facts, _PITS, periods, _TINY_FIT, Settings())
        assert {s.kind for s in samples} == {NEUTRAL_VSC}

    def test_too_few_cars_staying_out(self) -> None:
        facts = _facts(events=(ScEvent(NEUTRAL_SC, 5, 6),))
        cfg = Settings(pit_field_ref_min_cars=4)
        _, counts = measure_stops(_tiny(), facts, _PITS, _window(400.5, 670.0), _TINY_FIT, cfg)
        assert (counts.measured, counts.no_reference) == (0, 3)

    def test_green_in_lap_with_neutralised_out_lap_is_left_out(self) -> None:
        # Window opens after every car has started lap 6: only the out-lap is under it.
        _, counts = measure_stops(
            _tiny(), _facts(), _PITS, _window(546.0, 670.0), _TINY_FIT, Settings()
        )
        assert (counts.measured, counts.mixed_status) == (0, 3)

    def test_red_flag_stops_are_left_out(self) -> None:
        periods = _window(400.5, 670.0, NEUTRAL_RED)
        _, counts = measure_stops(_tiny(), _facts(), _PITS, periods, _TINY_FIT, Settings())
        assert (counts.measured, counts.red_flag) == (0, 3)

    def test_unconfirmed_stint_boundary_is_left_out(self) -> None:
        _, counts = measure_stops(
            _tiny(), _facts(confirmed=False), _PITS, [], _TINY_FIT, Settings()
        )
        assert (counts.total, counts.unconfirmed, counts.measured) == (3, 3, 0)

    def test_stop_after_lap_1_is_left_out(self) -> None:
        _, counts = measure_stops(_tiny(), _facts(in_lap=1), _PITS, [], _TINY_FIT, Settings())
        assert counts.lap1 == 3

    def test_green_stop_in_the_tiny_race(self) -> None:
        # No neutralisation: in-lap 145 and out-lap 152 against a 100 s model lap.
        samples, _ = measure_stops(_tiny(sc_laps=()), _facts(), _PITS, [], _TINY_FIT, Settings())
        assert [s.loss_s for s in samples] == pytest.approx([97.0] * 3)


@pytest.mark.parametrize(
    ("in_lap", "out_lap", "kind"),
    [
        (None, None, GREEN),
        (NEUTRAL_SC, None, NEUTRAL_SC),
        (NEUTRAL_VSC, NEUTRAL_VSC, NEUTRAL_VSC),
        (NEUTRAL_SC, NEUTRAL_VSC, NEUTRAL_SC),
        (None, NEUTRAL_SC, None),
        (NEUTRAL_RED, None, None),
        (NEUTRAL_SC, NEUTRAL_RED, None),
    ],
)
def test_stop_kind(in_lap: str | None, out_lap: str | None, kind: str | None) -> None:
    assert stop_kind(in_lap, out_lap) == kind


# ---------------------------------------------------------------------------
# Season pieces
# ---------------------------------------------------------------------------


def _model(
    round_num: int, green: list[float], sc: list[float] = (), vsc: list[float] = ()
) -> PitLossModel:
    samples = tuple(
        StopSample(i, 10, kind, loss, "MEDIUM", "HARD", None)
        for kind, losses in ((GREEN, green), (NEUTRAL_SC, sc), (NEUTRAL_VSC, vsc))
        for i, loss in enumerate(losses)
    )
    return PitLossModel(2024, round_num, f"R{round_num}", samples, StopCounts(), min_green_stops=5)


class TestSlowStopTail:
    def test_estimated_from_other_races(self) -> None:
        # Each race: median 20 s; residuals 0 except slow ones at +5 and +7 (excess 2, 4).
        models = [_model(r, [20.0] * 8 + [25.0, 27.0]) for r in range(1, 5)]
        tail = slow_stop_tail(models, Settings(pit_tail_min_slow_stops=4), exclude=None)
        assert tail.p_slow == pytest.approx(8 / 40)
        assert tail.mean_excess_s == pytest.approx(np.median([2.0, 4.0] * 4) / math.log(2))
        assert tail.source.startswith("data")

    def test_falls_back_to_config(self) -> None:
        models = [_model(1, [20.0] * 9 + [25.0])]
        cfg = Settings(pit_tail_min_slow_stops=5, p_slow_stop=0.07, slow_stop_extra_s_mean=3.3)
        tail = slow_stop_tail(models, cfg, exclude=None)
        assert (tail.p_slow, tail.mean_excess_s) == (0.07, 3.3)
        assert tail.source.startswith("config")

    def test_leaves_out_the_target_race_and_unusable_races(self) -> None:
        slow_race = _model(1, [20.0] * 5 + [30.0] * 5)
        others = [_model(r, [20.0] * 10) for r in (2, 3)]
        thin = _model(4, [20.0, 40.0])  # too few green stops: never used
        cfg = Settings(pit_tail_min_slow_stops=1)
        assert slow_stop_tail([slow_race, *others, thin], cfg, exclude=(2024, 1)).n_slow == 0
        assert slow_stop_tail([slow_race, *others, thin], cfg, exclude=None).n_slow == 5


class TestNeutralMultipliers:
    def test_vsc_from_data_sc_from_config_by_default(self) -> None:
        models = [_model(r, [20.0] * 6, sc=[8.0, 10.0], vsc=[12.0, 14.0]) for r in range(1, 4)]
        out = neutral_multipliers(models, Settings(), exclude=None)
        assert out[NEUTRAL_VSC].value == pytest.approx(0.65)
        assert out[NEUTRAL_VSC].source == "data (n=6)"
        assert out[NEUTRAL_SC].value == Settings().sc_pit_loss_multiplier
        assert out[NEUTRAL_SC].source.startswith("config (SC not estimated")
        assert "0.45" in out[NEUTRAL_SC].source  # the measured value is still reported

    def test_sc_from_data_when_enabled(self) -> None:
        models = [_model(r, [20.0] * 6, sc=[8.0, 10.0]) for r in range(1, 4)]
        out = neutral_multipliers(models, Settings(sc_pit_loss_from_data=True), exclude=None)
        assert out[NEUTRAL_SC].value == pytest.approx(0.45)

    def test_too_few_stops_fall_back(self) -> None:
        models = [_model(1, [20.0] * 6, vsc=[12.0])]
        out = neutral_multipliers(models, Settings(vsc_pit_loss_multiplier=0.55), exclude=None)
        assert out[NEUTRAL_VSC].value == 0.55
        assert out[NEUTRAL_VSC].source.startswith("config (only 1")

    def test_multiplier_above_one_falls_back_to_config(self) -> None:
        # A neutralised stop dearer than a green one is a measurement problem,
        # not something to clip and still call "data".
        models = [_model(r, [20.0] * 6, vsc=[30.0, 30.0]) for r in range(1, 4)]
        out = neutral_multipliers(models, Settings(), exclude=None)[NEUTRAL_VSC]
        assert out.value == Settings().vsc_pit_loss_multiplier
        assert "outside (0, 1]" in out.source

    def test_target_race_left_out(self) -> None:
        a = _model(1, [20.0] * 6, vsc=[4.0] * 5)
        b = _model(2, [20.0] * 6, vsc=[16.0] * 5)
        out = neutral_multipliers([a, b], Settings(), exclude=(2024, 1))
        assert out[NEUTRAL_VSC].value == pytest.approx(0.8)


def test_model_with_no_green_stops() -> None:
    m = replace(_model(1, []), min_green_stops=5)
    assert not m.usable
    assert math.isnan(m.green_median) and math.isnan(m.green_median_se)
    assert math.isnan(m.lane_median)


class TestPlausibility:
    def test_garage_visits_and_impossible_stops_are_dropped(self) -> None:
        # Tiny race, no neutralisation: model lap 100 s; car 1 lost 1000 s (a
        # garage visit), car 2 a physically impossible 4 s, car 3 a normal 97 s.
        clean = _tiny(sc_laps=())
        clean.loc[(clean["driver_number"] == 1) & (clean["lap_number"] == 6), "lap_time_s"] = 1000.0
        clean.loc[(clean["driver_number"] == 2) & (clean["lap_number"] == 5), "lap_time_s"] = 52.0
        clean.loc[(clean["driver_number"] == 2) & (clean["lap_number"] == 6), "lap_time_s"] = 52.0
        cfg = Settings(pit_loss_min_s=10.0, pit_sample_max_excess_s=20.0)
        samples, counts = measure_stops(clean, _facts(), _PITS, [], _TINY_FIT, cfg)
        assert [s.driver_number for s in samples] == [3]
        assert counts.implausible == 2 and counts.measured == 1

    def test_slow_stops_stay_in_the_tail_but_not_in_the_core_spread(self) -> None:
        green = [22.0, 22.2, 22.4, 22.6, 22.8, 23.0, 23.2, 35.0, 37.0]
        model = _model(1, green)
        core = np.array(green[:7])
        q1, q3 = np.quantile(core, [0.25, 0.75])
        assert model.green_sigma == pytest.approx((q3 - q1) / 1.349)
        assert model.n_green == 9  # slow stops still counted, for the tail


class TestPlausibilityEdges:
    """Edge cases of the green-stop plausibility gate (_drop_implausible)."""

    @staticmethod
    def _gate(losses: list[tuple[str, float]]) -> tuple[list[float], dict[str, int]]:
        from tyresim.models.pit_loss import StopSample, _drop_implausible

        counts: dict[str, int] = {}
        samples = [
            StopSample(i, 20, k, x, "MEDIUM", "HARD", None) for i, (k, x) in enumerate(losses)
        ]
        kept = _drop_implausible(
            samples,
            Settings(pit_loss_min_s=10.0, pit_sample_max_excess_s=20.0),
            lambda r: counts.__setitem__(r, counts.get(r, 0) + 1),
        )
        return [s.loss_s for s in kept], counts

    def test_a_race_with_only_neutralised_stops_is_untouched(self) -> None:
        kept, counts = self._gate([("SC", 3.0), ("VSC", 70.0), ("SC", -5.0)])
        assert kept == [3.0, 70.0, -5.0] and counts == {}

    def test_no_stops_at_all(self) -> None:
        assert self._gate([]) == ([], {})

    def test_neutralised_stops_are_never_gated(self) -> None:
        losses = [(GREEN, 22.0)] * 5 + [("SC", 500.0), ("VSC", 1.0)]
        kept, counts = self._gate(losses)
        assert kept == [22.0] * 5 + [500.0, 1.0] and counts == {}

    def test_ceiling_uses_the_raw_median_including_the_outliers(self) -> None:
        # Raw median of all six = (24 + 300) / 2 = 162 -> ceiling 182: the three
        # garage visits (300+) are still above it and dropped.
        kept, counts = self._gate([(GREEN, x) for x in (22.0, 23.0, 24.0, 300.0, 310.0, 320.0)])
        assert kept == [22.0, 23.0, 24.0] and counts == {"implausible": 3}

    def test_bounds_are_inclusive(self) -> None:
        # Median 20 -> ceiling 40: exactly 10 s and exactly 40 s are kept.
        kept, counts = self._gate([(GREEN, x) for x in (10.0, 20.0, 20.0, 20.0, 40.0, 40.001)])
        assert kept == [10.0, 20.0, 20.0, 20.0, 40.0] and counts == {"implausible": 1}

    def test_every_green_stop_below_the_floor(self) -> None:
        kept, counts = self._gate([(GREEN, 5.0)] * 6 + [("VSC", 12.0)])
        assert kept == [12.0] and counts == {"implausible": 6}
