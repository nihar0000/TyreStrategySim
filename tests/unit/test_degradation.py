"""Degradation model: recovery of known physics, form selection, bootstrap, flags.

The synthetic-recovery test is the most important test in the repo: if the
model can't recover a known fuel/track slope and known tyre slopes from data
where they are mixed together exactly as in a real race, nothing downstream
can be trusted.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from tests.synthetic_race import Truth, make_race
from tyresim.config import Settings
from tyresim.models.degradation import (
    CompoundForm,
    DegFit,
    DegFitError,
    DegSpec,
    cliff_candidates,
    deg_curve,
    design_matrix,
    fit_params,
    fit_race,
    physics_flags,
    predict,
    robust_sigma,
    within_stint_shape,
)

C_NUMBERS = {"HARD": 2, "MEDIUM": 3, "SOFT": 4}


def _cfg(**overrides: object) -> Settings:
    # Small bootstrap and cliff grid keep the suite fast; the logic is the same.
    base = {"n_bootstrap": 40, "cliff_age_grid_size": 4}
    return Settings().with_overrides(**{**base, **overrides})


def _fit(df: pd.DataFrame, cfg: Settings | None = None, seed: int = 0) -> DegFit:
    return fit_race(
        df,
        season=2024,
        round_num=1,
        race_name="Synthetic GP",
        c_numbers=C_NUMBERS,
        cfg=cfg or _cfg(),
        rng=np.random.default_rng(seed),
    )


def _linear_spec(df: pd.DataFrame) -> DegSpec:
    compounds = tuple(c for c in ("HARD", "MEDIUM", "SOFT") if c in set(df["compound"]))
    return DegSpec(
        compounds=compounds,
        drivers=tuple(sorted(df["driver_number"].unique())),
        forms={c: CompoundForm() for c in compounds},
        warmup_laps=2,
    )


class TestSyntheticRecovery:
    """Known γ and β, mixed exactly as in a race, must come back within 5 %."""

    @pytest.mark.parametrize("seed", [0, 1, 2])
    def test_gamma_and_beta_within_5_percent(self, seed: int) -> None:
        # 40 cars x 70 laps: sampling spread of each slope is ~1.5 % of its
        # value, so a 5 % miss would mean the method is wrong, not unlucky.
        # (With 20 cars x 57 laps the spread of beta_HARD is 2.4 %, i.e. a
        # 5 % tolerance is only ~2 sd; the bias test below covers that size.)
        truth = Truth()
        df = make_race(truth, seed=seed, n_drivers=40, n_laps=70)
        spec = _linear_spec(df)
        params = fit_params(spec, df, _cfg()).params
        assert params[spec.param_names.index("gamma")] == pytest.approx(truth.gamma, rel=0.05)
        for c, b in truth.beta.items():
            assert params[spec.param_names.index(f"beta:{c}")] == pytest.approx(b, rel=0.05), c

    def test_unbiased_on_race_sized_data(self) -> None:
        # Averaged over 10 normal-sized races the estimates sit on the truth
        # (measured: within 0.6 % over 30 seeds).
        truth = Truth()
        est = []
        for seed in range(10):
            df = make_race(truth, seed=100 + seed)
            spec = _linear_spec(df)
            p = fit_params(spec, df, _cfg()).params
            est.append(
                [
                    p[spec.param_names.index(n)]
                    for n in ("gamma", *[f"beta:{c}" for c in truth.beta])
                ]
            )
        mean = np.mean(est, axis=0)
        assert mean[0] == pytest.approx(truth.gamma, rel=0.02)
        for got, want in zip(mean[1:], truth.beta.values(), strict=True):
            assert got == pytest.approx(want, rel=0.02)

    def test_used_sets_dont_bias_beta(self) -> None:
        truth = Truth()
        df = make_race(truth, seed=3, used_set_share=0.4)
        spec = _linear_spec(df)
        params = fit_params(spec, df, _cfg()).params
        for c, b in truth.beta.items():
            assert params[spec.param_names.index(f"beta:{c}")] == pytest.approx(b, rel=0.05)

    def test_ignoring_fuel_underestimates_deg(self) -> None:
        # The confound, demonstrated: drop γ and the tyre slope absorbs the
        # fuel gain, so degradation is underestimated (the spec's warning).
        truth = Truth()
        df = make_race(truth, seed=4)
        per_stint = [
            np.polyfit(g["tyre_age"], g["lap_time_s"], 1)[0]
            for _, g in df[df["compound"] == "HARD"].groupby("stint_id")
            if len(g) >= 8
        ]
        assert np.median(per_stint) < truth.beta["HARD"] + truth.gamma / 2

    def test_robust_to_outlier_laps(self) -> None:
        truth = Truth(outlier_share=0.06, outlier_s=5.0)
        df = make_race(truth, seed=5)
        spec = _linear_spec(df)
        params = fit_params(spec, df, _cfg()).params
        assert params[spec.param_names.index("gamma")] == pytest.approx(truth.gamma, rel=0.05)

    def test_full_pipeline_keeps_linear_when_truth_is_linear(self) -> None:
        fit = _fit(make_race(Truth(), seed=6))
        assert all(f == CompoundForm() for f in fit.spec.forms.values())
        assert fit.gamma == pytest.approx(-0.06, rel=0.05)
        lo, hi = fit.interval("gamma", 0.95)
        assert lo < -0.06 < hi


class TestFormSelection:
    def test_warmup_detected_and_recovered(self) -> None:
        truth = Truth(warmup={"MEDIUM": 0.8}, outlier_share=0.0)
        fit = _fit(make_race(truth, seed=7, n_drivers=24))
        assert fit.spec.forms["MEDIUM"].warmup
        assert fit.value("warmup:MEDIUM") == pytest.approx(0.8, rel=0.15)
        assert fit.beta("MEDIUM") == pytest.approx(0.08, rel=0.1)

    def test_cliff_detected_when_present(self) -> None:
        truth = Truth(cliff={"HARD": (22.0, 0.02)}, outlier_share=0.0)
        df = make_race(
            truth, seed=8, n_drivers=24, strategies=(("MEDIUM", "HARD"), ("HARD", "MEDIUM"))
        )
        fit = _fit(df)
        assert fit.spec.forms["HARD"].cliff_age is not None
        assert fit.value("cliff:HARD") > 0

    def test_no_cliff_from_linear_data(self) -> None:
        df = make_race(Truth(), seed=9, strategies=(("MEDIUM", "HARD"), ("HARD", "MEDIUM")))
        fit = _fit(df)
        assert all(f.cliff_age is None for f in fit.spec.forms.values())

    def test_cliff_needs_evidence_beyond_onset(self) -> None:
        df = make_race(Truth(), seed=10)
        cfg = _cfg(cliff_min_laps=10_000)
        assert cliff_candidates(df, "HARD", cfg) == []

    def test_selection_steps_recorded(self) -> None:
        fit = _fit(
            make_race(Truth(warmup={"MEDIUM": 0.8}, outlier_share=0.0), seed=11, n_drivers=24)
        )
        assert any(s.accepted and "warm-up" in s.form for s in fit.selection)
        assert fit.cv_mae <= fit.cv_mae_linear


class TestRefusals:
    def test_single_stint_race_is_not_fitted(self) -> None:
        df = make_race(Truth(), seed=12, strategies=(("HARD",),))
        with pytest.raises(DegFitError, match="2\\+ clean stints"):
            _fit(df)

    def test_no_compound_with_enough_laps(self) -> None:
        df = make_race(Truth(), seed=13, n_drivers=2)
        with pytest.raises(DegFitError, match="no compound"):
            _fit(df, _cfg(deg_min_laps_per_compound=10_000))

    def test_thin_compound_dropped_and_flagged(self) -> None:
        df = make_race(Truth(), seed=14)
        soft_rows = df.index[df["compound"] == "SOFT"]
        df = df.drop(soft_rows[10:]).reset_index(drop=True)
        fit = _fit(df)
        assert "SOFT" not in fit.spec.compounds
        assert fit.thin_compounds == ("SOFT",)
        assert any(f.code == "thin_data:SOFT" for f in physics_flags(fit, _cfg()))

    def test_rank_deficient_design(self) -> None:
        # Every lap has the same tyre age and race lap pattern for both
        # compounds' columns => duplicate columns.
        df = make_race(Truth(), seed=15)
        df["tyre_age"] = df["lap_number"]  # age now identical to race lap
        with pytest.raises(DegFitError, match="rank-deficient"):
            _fit(df, _cfg(deg_warmup_laps=0, cliff_min_laps=10_000))


class TestQaRegressions:
    """Cases found in QA review of the first version."""

    def _thin_soft(self, n_soft_stints: int, seed: int) -> pd.DataFrame:
        df = make_race(Truth(), seed=seed, n_drivers=24)
        soft_stints = sorted(df.loc[df["compound"] == "SOFT", "stint_id"].unique())
        drop = set(soft_stints[n_soft_stints:])
        return df[~df["stint_id"].isin(drop)].reset_index(drop=True)

    def test_no_bootstrap_draw_loses_a_fitted_compound(self) -> None:
        # Three soft stints: an unstratified resample misses all three often.
        df = self._thin_soft(3, seed=40)
        fit = _fit(df, _cfg(n_bootstrap=80, deg_min_laps_per_compound=10))
        assert "SOFT" in fit.spec.compounds
        assert not np.any(fit.draws_of("beta:SOFT") == 0.0)
        assert not np.any(fit.draws_of("offset:SOFT") == 0.0)

    def test_compound_needs_enough_stints_not_just_laps(self) -> None:
        df = self._thin_soft(2, seed=41)
        fit = _fit(df, _cfg(deg_min_laps_per_compound=10, deg_min_stints_per_compound=3))
        assert "SOFT" in fit.thin_compounds
        flag = next(f for f in physics_flags(fit, _cfg()) if f.code == "thin_data:SOFT")
        assert "2 stint(s)" in flag.message

    def test_missing_values_refused(self) -> None:
        df = make_race(Truth(), seed=42)
        df.loc[5, "lap_time_s"] = np.nan
        with pytest.raises(DegFitError, match="missing values"):
            _fit(df)

    def test_missing_column_refused(self) -> None:
        df = make_race(Truth(), seed=43).drop(columns="stint")
        with pytest.raises(DegFitError, match="lacks column"):
            _fit(df)

    def test_negative_warmup_is_not_accepted(self) -> None:
        # Fresh tyres faster than worn ones on their first laps is not warm-up.
        fit = _fit(make_race(Truth(warmup={"MEDIUM": -0.8}, outlier_share=0.0), seed=44))
        assert not fit.spec.forms["MEDIUM"].warmup

    def test_softness_never_mixes_scales(self) -> None:
        fit = _fit(make_race(Truth(), seed=45))
        partial = replace_c(fit, {"HARD": 2, "MEDIUM": 3, "SOFT": None})
        from tyresim.models.degradation import softness

        order = sorted(partial.spec.compounds, key=lambda c: softness(partial, c))
        assert order == ["HARD", "MEDIUM", "SOFT"]

    def test_first_stint_gets_no_warmup_term(self) -> None:
        df = make_race(Truth(), seed=46)
        spec = DegSpec(
            ("HARD", "MEDIUM", "SOFT"),
            tuple(sorted(df["driver_number"].unique())),
            {"HARD": CompoundForm(), "MEDIUM": CompoundForm(warmup=True), "SOFT": CompoundForm()},
            2,
        )
        col = design_matrix(spec, df)[:, spec.columns.index("warmup:MEDIUM")]
        first = (df["stint"] == 1).to_numpy()
        assert col[first].sum() == 0
        assert col[~first].sum() > 0


def replace_c(fit: DegFit, c_numbers: dict[str, int | None]) -> DegFit:
    from dataclasses import replace

    return replace(fit, c_numbers=c_numbers)


class TestBootstrap:
    def test_reproducible_for_a_seed(self) -> None:
        df = make_race(Truth(), seed=16)
        a = _fit(df, seed=123)
        b = _fit(df, seed=123)
        np.testing.assert_array_equal(a.draws, b.draws)
        c = _fit(df, seed=124)
        assert not np.array_equal(a.draws, c.draws)

    def test_resamples_whole_stints(self, monkeypatch: pytest.MonkeyPatch) -> None:
        import tyresim.models.degradation as deg

        seen: list[pd.DataFrame] = []
        real = deg.fit_params

        def spy(spec: DegSpec, df: pd.DataFrame, cfg: Settings) -> deg.FitOutcome:
            seen.append(df)
            return real(spec, df, cfg)

        data = make_race(Truth(), seed=17)
        monkeypatch.setattr(deg, "fit_params", spy)
        spec = _linear_spec(data)
        deg.bootstrap_params(spec, data, _cfg(), np.random.default_rng(0), 3)
        sizes = data.groupby("stint_id").size()
        for sample in seen:
            counts = sample.groupby("stint_id").size()
            # every stint appears a whole number of times (k * its length)
            assert ((counts % sizes[counts.index]) == 0).all()

    def test_interval_covers_truth(self) -> None:
        fit = _fit(make_race(Truth(), seed=18), _cfg(n_bootstrap=100))
        for c, b in Truth().beta.items():
            lo, hi = fit.interval(f"beta:{c}", 0.95)
            assert lo < b < hi, c

    def test_draws_are_read_only(self) -> None:
        fit = _fit(make_race(Truth(), seed=19))
        with pytest.raises(ValueError):
            fit.draws[0, 0] = 1.0


class TestHelpers:
    def test_design_and_predict_agree_with_fit(self) -> None:
        # Small but non-zero noise: with exactly zero noise Huber's scale
        # estimate collapses and the tiny L2 penalty can trade the intercept
        # against the driver offsets (a degenerate case real laps never hit).
        df = make_race(Truth(noise_sd=0.02, outlier_share=0.0), seed=20)
        spec = _linear_spec(df)
        params = fit_params(spec, df, _cfg()).params
        assert np.abs(predict(spec, params, df) - df["lap_time_s"]).max() < 0.1
        assert design_matrix(spec, df).shape == (len(df), len(spec.columns))

    def test_within_stint_shape_excludes_level_terms(self) -> None:
        df = make_race(Truth(noise_sd=0.0, outlier_share=0.0), seed=21)
        spec = _linear_spec(df)
        params = fit_params(spec, df, _cfg()).params
        resid = df["lap_time_s"].to_numpy() - within_stint_shape(spec, params, df)
        # What's left is constant within each stint (driver + compound + μ).
        spread = pd.Series(resid).groupby(df["stint_id"]).agg(lambda s: s.max() - s.min())
        assert spread.max() < 0.01

    def test_deg_curve(self) -> None:
        spec = DegSpec(
            compounds=("SOFT",),
            drivers=(1,),
            forms={"SOFT": CompoundForm(warmup=True, cliff_age=10.0)},
            warmup_laps=2,
        )
        params = np.zeros(len(spec.param_names))
        params[spec.param_names.index("beta:SOFT")] = 0.1
        params[spec.param_names.index("warmup:SOFT")] = 0.5
        params[spec.param_names.index("cliff:SOFT")] = 0.01
        curve = deg_curve(spec, params, "SOFT", [1, 5, 12])
        np.testing.assert_allclose(curve, [0.1 + 0.5, 0.5, 1.2 + 0.04])

    def test_form_names(self) -> None:
        assert CompoundForm().name == "linear"
        assert CompoundForm(warmup=True, cliff_age=18.0).name == "warm-up + linear + cliff@18"

    def test_spec_validation(self) -> None:
        with pytest.raises(ValueError, match="forms"):
            DegSpec(("HARD",), (1,), {"SOFT": CompoundForm()}, 2)
        with pytest.raises(ValueError, match="compound"):
            DegSpec((), (1,), {}, 2)
        with pytest.raises(ValueError, match="driver"):
            DegSpec(("HARD",), (), {"HARD": CompoundForm()}, 2)

    def test_robust_sigma(self) -> None:
        rng = np.random.default_rng(0)
        x = rng.normal(0, 0.3, 5000)
        x[:50] += 20.0  # gross outliers barely move it
        assert robust_sigma(x) == pytest.approx(0.3, rel=0.05)
        assert np.isnan(robust_sigma(np.array([])))


class TestPhysicsFlags:
    def _fit_with(self, **truth: object) -> DegFit:
        return _fit(make_race(Truth(**truth), seed=22))  # type: ignore[arg-type]

    def test_clean_fit_has_no_flags(self) -> None:
        assert physics_flags(self._fit_with(), _cfg()) == ()

    def test_positive_gamma(self) -> None:
        codes = {f.code for f in physics_flags(self._fit_with(gamma=0.05), _cfg())}
        assert {"gamma_positive", "gamma_out_of_range"} <= codes

    def test_negative_deg_and_soft_slower_than_hard(self) -> None:
        fit = self._fit_with(beta={"HARD": 0.10, "MEDIUM": 0.08, "SOFT": -0.03})
        codes = {f.code for f in physics_flags(fit, _cfg())}
        assert "negative_deg:SOFT" in codes
        assert "softer_degrades_slower:MEDIUM<HARD" in codes
        assert "softer_degrades_slower:SOFT<MEDIUM" in codes

    def test_high_sigma(self) -> None:
        fit = self._fit_with(noise_sd=1.5)
        assert any(f.code == "sigma_high" for f in physics_flags(fit, _cfg()))

    def test_messages_are_ascii(self) -> None:
        fit = self._fit_with(gamma=0.05, beta={"HARD": 0.1, "MEDIUM": 0.08, "SOFT": -0.03})
        for f in physics_flags(fit, _cfg()):
            assert f.message.isascii(), f.message


class TestPrReviewRegressions:
    """Cases from the Phase 2 PR review."""

    def test_full_pipeline_recovers_offsets_sigma_and_slopes(self) -> None:
        truth = Truth(outlier_share=0.0)
        fit = _fit(make_race(truth, seed=60, n_drivers=40, n_laps=70))
        for c, b in truth.beta.items():
            assert fit.beta(c) == pytest.approx(b, rel=0.08), c
        # Offsets are relative to the hardest compound fitted (HARD here).
        assert fit.value("offset:MEDIUM") == pytest.approx(truth.offset["MEDIUM"], abs=0.05)
        assert fit.value("offset:SOFT") == pytest.approx(truth.offset["SOFT"], abs=0.05)
        assert fit.sigma_pooled == pytest.approx(truth.noise_sd, rel=0.1)

    def test_offsets_relative_to_hardest_fitted_compound(self) -> None:
        df = make_race(Truth(), seed=61, strategies=(("MEDIUM", "SOFT"), ("SOFT", "MEDIUM")))
        fit = _fit(df)
        assert fit.spec.compounds[0] == "MEDIUM"
        assert "offset:SOFT" in fit.spec.columns
        assert fit.value("offset:SOFT") == pytest.approx(-0.4, abs=0.06)

    def test_unidentifiable_resamples_are_redrawn_and_counted(self) -> None:
        # Only 4 of 20 drivers stop: many resamples have < 3 multi-stint
        # drivers and can't separate gamma from tyre age.
        df = make_race(Truth(), seed=62, strategies=(("MEDIUM", "HARD"),) + (("HARD",),) * 4)
        fit = _fit(df, _cfg(n_bootstrap=40))
        assert fit.bootstrap_rejected > 0
        assert len(fit.draws) == 40

    def test_optimiser_failure_on_a_resample_is_redrawn(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        import tyresim.models.degradation as deg

        real = deg.fit_params
        calls = {"n": 0}

        def fail_first(spec: DegSpec, df: pd.DataFrame, cfg: Settings) -> deg.FitOutcome:
            calls["n"] += 1
            if calls["n"] == 1:
                raise DegFitError("lbfgs abnormal termination")
            return real(spec, df, cfg)

        df = make_race(Truth(), seed=65)
        monkeypatch.setattr(deg, "fit_params", fail_first)
        boot = deg.bootstrap_params(_linear_spec(df), df, _cfg(), np.random.default_rng(0), 5)
        assert boot.rejected == 1
        assert len(boot.draws) == 5
        assert np.isfinite(boot.draws).all()

    def test_bootstrap_gives_up_when_rarely_identifiable(self) -> None:
        import tyresim.models.degradation as deg

        df = make_race(Truth(), seed=63, strategies=(("MEDIUM", "HARD"),) + (("HARD",),) * 6)
        spec = _linear_spec(df)
        with pytest.raises(DegFitError, match="too weakly identified"):
            deg.bootstrap_params(
                spec,
                df,
                _cfg(bootstrap_max_attempts_factor=1, deg_min_multi_stint_drivers=3),
                np.random.default_rng(0),
                200,
            )

    def test_identifiable_requires_multi_stint_drivers_and_support(self) -> None:
        from tyresim.models.degradation import identifiable

        df = make_race(Truth(), seed=64)
        spec = _linear_spec(df)
        assert identifiable(spec, df, _cfg())
        one_stint = df[df["stint"] == 1]
        assert not identifiable(spec, one_stint, _cfg())
        no_soft = df[df["compound"] != "SOFT"]
        assert not identifiable(spec, no_soft, _cfg())  # SOFT columns all zero

    def test_flags_for_unconverged_fit_and_off_centre_draws(self) -> None:
        from dataclasses import replace

        fit = _fit(make_race(Truth(), seed=65))
        moved = fit.params.copy()
        moved[fit.spec.param_names.index("gamma")] += 1.0  # far outside its draws
        odd = replace(fit, fit_converged=False, params=moved)
        codes = {f.code for f in physics_flags(odd, _cfg())}
        assert "fit_not_converged" in codes
        assert "bootstrap_off_centre:gamma" in codes
        assert not any(
            c.startswith("bootstrap_off_centre")
            for c in (f.code for f in physics_flags(fit, _cfg()))
        )

    def test_driver_with_few_laps_uses_race_sigma(self) -> None:
        df = make_race(Truth(), seed=66)
        sparse = df[(df["driver_number"] != 7) | (df["lap_number"] > 50)]
        fit = _fit(sparse.reset_index(drop=True), _cfg(sigma_min_laps_per_driver=10))
        assert 7 in fit.sigma_fallback_drivers
        assert fit.sigma_by_driver[7] == fit.sigma_pooled
        assert all(v > 0 for v in fit.sigma_by_driver.values())
        assert any(f.code == "sigma_fallback" for f in physics_flags(fit, _cfg()))

    def test_deg_curve_matches_design_matrix_after_a_stop(self) -> None:
        df = make_race(Truth(), seed=67)
        spec = DegSpec(
            ("HARD", "MEDIUM", "SOFT"),
            tuple(sorted(df["driver_number"].unique())),
            {
                "HARD": CompoundForm(),
                "MEDIUM": CompoundForm(warmup=True, cliff_age=15.0),
                "SOFT": CompoundForm(),
            },
            2,
        )
        rng = np.random.default_rng(0)
        params = rng.normal(0, 0.1, len(spec.param_names))
        rows = df[(df["compound"] == "MEDIUM") & (df["stint"] > 1)]
        x = design_matrix(spec, rows)
        tyre = [
            i
            for i, n in enumerate(spec.columns)
            if n.split(":")[0] in ("beta", "warmup", "cliff") and n.endswith("MEDIUM")
        ]
        expected = x[:, tyre] @ params[1:][tyre]
        got = deg_curve(spec, params, "MEDIUM", rows["tyre_age"].to_numpy(dtype=float))
        np.testing.assert_allclose(got, expected, atol=1e-12)
        # The starting set gets no warm-up term, in the fit or in the curve.
        start = deg_curve(spec, params, "MEDIUM", [1.0], after_stop=False)
        assert start[0] == pytest.approx(params[1 + spec.columns.index("beta:MEDIUM")])

    def test_cliff_with_downhill_linear_phase_is_rejected(self) -> None:
        # Tyres that get faster with age and then fall off a cliff: the
        # cliff may fit, but beta < 0 makes it noise-fitting, not physics.
        truth = Truth(
            beta={"HARD": -0.03, "MEDIUM": 0.08, "SOFT": 0.12},
            cliff={"HARD": (22.0, 0.02)},
            outlier_share=0.0,
        )
        df = make_race(
            truth, seed=68, n_drivers=24, strategies=(("MEDIUM", "HARD"), ("HARD", "MEDIUM"))
        )
        fit = _fit(df)
        assert fit.spec.forms["HARD"].cliff_age is None or fit.beta("HARD") >= 0
