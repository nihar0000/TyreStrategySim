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
from tyresim.models.degradation import DegFit, DegFitError, fit_race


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

    def test_optimiser_failure_skips_the_fold_instead_of_crashing(
        self, races: list[dv.RaceInput], monkeypatch: pytest.MonkeyPatch
    ) -> None:
        real = dv.fit_params

        def no_progress_fails(spec, df, cfg):  # type: ignore[no-untyped-def]
            if not spec.progress:
                raise DegFitError("lbfgs abnormal termination")
            return real(spec, df, cfg)

        monkeypatch.setattr(dv, "fit_params", no_progress_fails)
        res = dv.validate_race(races[0], None, [], [], _cfg(), np.random.default_rng(0))
        assert res.folds_skipped == _cfg().deg_cv_folds
        assert res.n_stints == 0
        assert "skipped folds" in res.note

    def test_calibration_skip_is_counted(
        self, races: list[dv.RaceInput], monkeypatch: pytest.MonkeyPatch
    ) -> None:
        def fails(*args, **kwargs):  # type: ignore[no-untyped-def]
            raise DegFitError("too weakly identified")

        monkeypatch.setattr(dv, "bootstrap_params", fails)
        res = dv.validate_race(races[0], None, [], [], _cfg(), np.random.default_rng(0))
        assert res.n_stints > 0  # still scored for MAE
        assert res.n_coverage == 0
        assert res.calibration_folds_skipped == _cfg().deg_cv_folds
        assert dv.summarise([res], 1)["calibration_folds_skipped"] == _cfg().deg_cv_folds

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
        # Round 2 not fitted (e.g. a wet race): race 3 must fall back to round 1.
        season = [races[0], replace(races[1], fit=None), races[2]]
        dv.validate_season(2024, list(reversed(season)), _cfg())
        assert [c[0] for c in calls] == [1, 2, 3]  # round order regardless of input order
        # Exact training sets, not just "nothing from the future" (which an
        # empty list would also satisfy).
        assert calls[0] == (1, [], None, [3])
        assert calls[1] == (2, [1], 1, [1, 3])
        assert calls[2] == (3, [1], 1, [1])

    def test_json_is_standard_and_summary_counts(self, races: list[dv.RaceInput]) -> None:
        v = dv.validate_season(2024, races[:2], _cfg())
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
            progress=lambda r: seen.append(r.round),
        )
        assert seen == [1]


class TestSummarise:
    def _r(
        self, rnd: int, structured: float, constant: float, n: int = 10, **kw: object
    ) -> dv.RaceValidation:
        r = dv.RaceValidation(rnd, f"R{rnd}", n_stints=n, n_coverage=n)
        r.mae = {
            "structured": structured,
            "constant": constant,
            "no_progress": constant,
            "gbm": structured + 0.01,
        }
        for key, value in kw.items():
            setattr(r, key, value)
        return r

    def test_counts_wins_ties_and_skips_nan(self) -> None:
        races = [
            self._r(1, 0.3, 0.5),  # win
            self._r(2, 0.5, 0.5),  # tie: not a win
            self._r(3, 0.6, 0.5),  # loss
            self._r(4, math.nan, 0.5),  # not comparable
        ]
        s = dv.summarise(races, min_compare_stints=1)
        assert (s["beats_constant"], s["compared_constant"]) == (1, 3)

    def test_races_with_few_stints_dont_count(self) -> None:
        races = [self._r(1, 0.3, 0.5, n=2), self._r(2, 0.3, 0.5, n=10)]
        s = dv.summarise(races, min_compare_stints=5)
        assert s["compared_constant"] == 1
        prev = [self._r(1, 0.3, 0.5, n_stints_prev=2, mae_prev=0.9, mae_structured_on_prev=0.3)]
        assert dv.summarise(prev, min_compare_stints=5)["compared_prev_race"] == 0

    def test_coverage_is_weighted_by_stints(self) -> None:
        a = self._r(1, 0.3, 0.5, n=10, coverage_param=1.0, coverage_predictive=1.0)
        b = self._r(2, 0.3, 0.5, n=30, coverage_param=0.0, coverage_predictive=0.0)
        s = dv.summarise([a, b])
        assert s["coverage_param"] == pytest.approx(0.25)

    def test_skip_counts_are_summed_and_reported_separately(self) -> None:
        from tyresim.eval.deg_report import validation_markdown

        a = self._r(1, 0.3, 0.5, folds_skipped=1, calibration_folds_skipped=2)
        b = self._r(2, 0.3, 0.5, calibration_folds_skipped=3, fits_not_converged=4)
        # A race left entirely unscored still contributes its skipped folds.
        c = dv.RaceValidation(3, "R3", folds_skipped=5)
        s = dv.summarise([a, b, c])
        assert (s["folds_skipped"], s["calibration_folds_skipped"]) == (6, 5)
        text = "\n".join(validation_markdown(dv.SeasonValidation(2024, [a, b, c], s)))
        assert "CV folds skipped (unidentifiable or optimiser failure): 6;" in text
        assert "left out of the coverage (no bootstrap interval): 5;" in text
        assert "fold and calibration fits that hit max_iter: 4." in text

    def test_infinite_values_fail_loudly(self) -> None:
        v = dv.SeasonValidation(2024, [self._r(1, math.inf, 0.5)], {})
        with pytest.raises(ValueError, match="infinite"):
            v.to_json()
