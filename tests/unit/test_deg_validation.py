"""Validation harness: metrics, anchored scoring, baselines, no look-ahead."""

from __future__ import annotations

import json
import math
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

import tyresim.eval.deg_validation as dv
from tests.synthetic_race import Truth, make_race
from tyresim.config import Settings
from tyresim.eval.metrics import anchored_prediction, coverage, mae, ols_slope, rmse
from tyresim.models.degradation import DegFit, fit_race


def _cfg() -> Settings:
    return Settings().with_overrides(
        n_bootstrap=20, validation_bootstrap=10, cliff_age_grid_size=2, deg_cv_folds=3
    )


def _race(
    round_num: int, truth: Truth | None = None, c_numbers: dict | None = None
) -> dv.RaceInput:
    df = make_race(truth or Truth(), seed=300 + round_num)
    df["round"] = round_num
    fit = fit_race(
        df,
        season=2024,
        round_num=round_num,
        race_name=f"R{round_num}",
        c_numbers=c_numbers or {"HARD": 2, "MEDIUM": 3, "SOFT": 4},
        cfg=_cfg(),
        rng=np.random.default_rng(round_num),
    )
    return dv.RaceInput(round_num, f"R{round_num}", df, fit)


@pytest.fixture(scope="module")
def races() -> list[dv.RaceInput]:
    return [_race(r) for r in (1, 2, 3)]


class TestMetrics:
    def test_mae_rmse(self) -> None:
        e = np.array([1.0, -1.0, 2.0])
        assert mae(e) == pytest.approx(4 / 3)
        assert rmse(e) == pytest.approx(math.sqrt(2.0))
        assert math.isnan(mae(np.array([])))
        assert math.isnan(rmse(np.array([])))

    def test_ols_slope(self) -> None:
        x = np.arange(10.0)
        assert ols_slope(x, 3 * x + 1) == pytest.approx(3.0)
        assert math.isnan(ols_slope(np.array([1.0]), np.array([2.0])))
        assert math.isnan(ols_slope(np.ones(4), np.arange(4.0)))

    def test_anchored_prediction_uses_only_the_anchor_for_level(self) -> None:
        shape = np.arange(8.0) * 0.1
        actual = 90 + shape.copy()
        actual[5:] += 7.0  # later laps can't leak into the level
        pred = anchored_prediction(actual, shape, 3)
        np.testing.assert_allclose(pred, 90 + shape[3:])

    def test_anchored_prediction_validates(self) -> None:
        with pytest.raises(ValueError, match="same length"):
            anchored_prediction(np.ones(5), np.ones(4), 2)
        with pytest.raises(ValueError, match="more than 3"):
            anchored_prediction(np.ones(3), np.ones(3), 3)

    def test_coverage(self) -> None:
        v = np.array([1.0, 2.0, 3.0, 4.0])
        assert coverage(v, np.full(4, 1.5), np.full(4, 3.5)) == 0.5
        assert math.isnan(coverage(np.array([]), np.array([]), np.array([])))


class TestScoredStints:
    def test_length_filter_and_lap_order(self) -> None:
        df = pd.DataFrame(
            {
                "stint_id": ["a"] * 7 + ["b"] * 3,
                "lap_number": [7, 6, 5, 4, 3, 2, 1, 1, 2, 3],
            }
        )
        stints = dv.scored_stints(df, Settings())  # anchor 3 + min eval 3 = 6 laps
        assert len(stints) == 1
        assert df["lap_number"].to_numpy()[stints[0]].tolist() == [1, 2, 3, 4, 5, 6, 7]


class TestValidateRace:
    def test_structured_beats_naive_baselines_on_known_physics(
        self, races: list[dv.RaceInput]
    ) -> None:
        res = dv.validate_race(
            races[1],
            races[0].fit,
            [races[0].fit, races[2].fit],
            [races[0].fit],
            _cfg(),
            np.random.default_rng(0),
        )  # type: ignore[list-item]
        assert res.n_stints > 0
        assert res.mae["structured"] < res.mae["constant"]
        assert res.mae["structured"] < res.mae["no_progress"]
        assert 0.0 <= res.coverage_param <= 1.0
        assert 0.0 <= res.coverage_predictive <= 1.0
        # Same physics at every synthetic race: transfer works too.
        assert res.mae_loro < res.mae_constant_on_transfer
        assert res.n_stints_prev > 0

    def test_unfitted_race_is_reported_not_scored(self, races: list[dv.RaceInput]) -> None:
        res = dv.validate_race(
            replace(races[0], fit=None), None, [], [], _cfg(), np.random.default_rng(0)
        )
        assert res.note == "not fitted"
        assert res.n_stints == 0

    def test_no_previous_race_leaves_prev_empty(self, races: list[dv.RaceInput]) -> None:
        res = dv.validate_race(races[0], None, [], [], _cfg(), np.random.default_rng(0))
        assert math.isnan(res.mae_prev)
        assert math.isnan(res.mae_fwd)
        assert math.isnan(res.mae_loro)


class TestCalibration:
    def test_predictive_interval_is_calibrated_when_the_model_is_right(self) -> None:
        # No stint-to-stint slope variation in the truth, so a correct metric
        # must cover close to 80 % of held-out stint slopes (QA: the first
        # version gave ~58 % here, which would have been misread as a model flaw).
        cfg = Settings().with_overrides(
            n_bootstrap=20, validation_bootstrap=40, cliff_age_grid_size=2
        )
        covered = total = 0.0
        for seed in range(4):
            df = make_race(Truth(), seed=600 + seed, n_drivers=24)
            fit = fit_race(
                df,
                season=2024,
                round_num=1,
                race_name="S",
                c_numbers={"HARD": 2, "MEDIUM": 3, "SOFT": 4},
                cfg=cfg,
                rng=np.random.default_rng(seed),
            )
            r = dv.validate_race(
                dv.RaceInput(1, "S", df, fit), None, [], [], cfg, np.random.default_rng(seed)
            )
            covered += r.coverage_predictive * r.n_coverage
            total += r.n_coverage
        assert 0.70 <= covered / total <= 0.92


class TestMatching:
    def test_prev_race_matched_on_c_number_not_label(self, races: list[dv.RaceInput]) -> None:
        fit = races[0].fit
        assert fit is not None
        other = replace_c_numbers(races[1].fit, {"HARD": 3, "MEDIUM": 4, "SOFT": 5})
        # Our MEDIUM is C3 = the other race's HARD.
        assert dv._matching_compound(other, fit, "MEDIUM") == "HARD"
        assert dv._matching_compound(other, fit, "HARD") is None  # no C2 there

    def test_unknown_c_numbers_fall_back_to_label(self, races: list[dv.RaceInput]) -> None:
        a = replace_c_numbers(races[0].fit, {"HARD": None, "MEDIUM": None, "SOFT": None})
        b = replace_c_numbers(races[1].fit, {"HARD": None, "MEDIUM": None, "SOFT": None})
        assert dv._matching_compound(a, b, "SOFT") == "SOFT"


def replace_c_numbers(fit: DegFit | None, c_numbers: dict) -> DegFit:
    assert fit is not None
    return replace(fit, c_numbers=c_numbers)


class TestSeason:
    def test_forward_chaining_never_sees_the_future(
        self, races: list[dv.RaceInput], monkeypatch: pytest.MonkeyPatch
    ) -> None:
        calls: list[tuple[int, list[int], int | None, list[int]]] = []

        def spy(race, prev, loro, fwd, cfg, rng):  # type: ignore[no-untyped-def]
            calls.append(
                (
                    race.round,
                    [f.round for f in fwd],
                    prev.round if prev else None,
                    [f.round for f in loro],
                )
            )
            return dv.RaceValidation(race.round, race.race_name)

        monkeypatch.setattr(dv, "validate_race", spy)
        dv.validate_season(2024, list(reversed(races)), _cfg(), np.random.default_rng(0))
        assert [c[0] for c in calls] == [1, 2, 3]  # round order regardless of input order
        for rnd, fwd, prev, loro in calls:
            assert all(r < rnd for r in fwd)
            assert prev is None or prev < rnd
            assert rnd not in loro

    def test_json_is_standard_and_summary_counts(self, races: list[dv.RaceInput]) -> None:
        v = dv.validate_season(2024, races[:2], _cfg(), np.random.default_rng(0))
        text = v.to_json()
        assert "NaN" not in text
        data = json.loads(text)
        assert data["summary"]["races_scored"] == 2
        assert data["summary"]["compared_prev_race"] == 1
        assert data["summary"]["beats_constant"] == 2
        assert v.to_json() == text  # deterministic serialisation

    def test_progress_callback(self, races: list[dv.RaceInput]) -> None:
        seen: list[int] = []
        dv.validate_season(
            2024,
            races[:1],
            _cfg(),
            np.random.default_rng(0),
            progress=lambda r: seen.append(r.round),
        )
        assert seen == [1]
