"""Partial pooling: shrinkage behaves as the empirical-Bayes formulas say."""

from __future__ import annotations

import numpy as np
import pytest

from tests.synthetic_race import Truth, make_race
from tyresim.config import Settings
from tyresim.models.degradation import fit_race
from tyresim.models.pooling import (
    RaceSlope,
    dersimonian_laird_tau2,
    pool_compound,
    pool_season,
    robust_se,
    shrink_draws,
)


class TestPoolCompound:
    def test_precise_race_keeps_its_own_value(self) -> None:
        slopes = [(1, "SOFT", 0.20, 0.001), (2, "SOFT", 0.10, 0.02), (3, "SOFT", 0.12, 0.02)]
        p = pool_compound(2024, 4, slopes, min_races=3)
        precise = p.for_round(1)
        assert precise is not None
        assert precise.weight > 0.95
        assert precise.pooled == pytest.approx(0.20, abs=0.005)

    def test_noisy_race_moves_towards_season_mean(self) -> None:
        slopes = [(1, "SOFT", 0.10, 0.005), (2, "SOFT", 0.11, 0.005), (3, "SOFT", 0.30, 0.2)]
        p = pool_compound(2024, 4, slopes, min_races=3)
        noisy = p.for_round(3)
        assert noisy is not None
        assert noisy.weight < 0.1
        assert abs(noisy.pooled - p.season_mean) < abs(0.30 - p.season_mean) / 5

    def test_tau2_floored_at_zero_gives_full_shrinkage(self) -> None:
        # Race slopes closer together than their noise explains => tau^2 = 0.
        slopes = [(1, "HARD", 0.10, 0.05), (2, "HARD", 0.101, 0.05), (3, "HARD", 0.099, 0.05)]
        p = pool_compound(2024, 2, slopes, min_races=3)
        assert p.tau2 == 0.0
        assert all(r.weight == 0.0 for r in p.races)
        assert all(r.pooled == pytest.approx(p.season_mean) for r in p.races)
        # ...but never with zero uncertainty: the season mean itself is
        # estimated from three noisy races (sd = 0.05 / sqrt(3)).
        assert all(r.pooled_se == pytest.approx(0.05 / np.sqrt(3)) for r in p.races)
        draws = np.random.default_rng(0).normal(0.10, 0.05, 2000)
        shrunk = shrink_draws(draws, p.races[0])
        assert shrunk.std() == pytest.approx(0.05 / np.sqrt(3), rel=0.05)

    def test_too_few_races_means_no_pooling(self) -> None:
        p = pool_compound(2024, 5, [(1, "SOFT", 0.2, 0.01), (2, "SOFT", 0.1, 0.05)], min_races=3)
        assert not p.pooled
        assert np.isnan(p.tau2)
        assert [r.pooled for r in p.races] == [0.2, 0.1]

    def test_formula(self) -> None:
        slopes = [(1, "M", 0.05, 0.01), (2, "M", 0.09, 0.02), (3, "M", 0.13, 0.01)]
        p = pool_compound(2024, 3, slopes, min_races=3)
        beta = np.array([0.05, 0.09, 0.13])
        se2 = np.array([0.01, 0.02, 0.01]) ** 2
        # DerSimonian-Laird, computed independently.
        w = 1 / se2
        mean_fe = np.sum(w * beta) / np.sum(w)
        q = np.sum(w * (beta - mean_fe) ** 2)
        tau2 = max(0.0, (q - 2) / (np.sum(w) - np.sum(w**2) / np.sum(w)))
        mean = np.average(beta, weights=1 / (se2 + tau2))
        assert p.tau2 == pytest.approx(tau2)
        assert p.season_mean == pytest.approx(mean)
        w1 = tau2 / (tau2 + se2[0])
        assert p.races[0].pooled == pytest.approx(w1 * 0.05 + (1 - w1) * mean)
        mean_var = 1 / np.sum(1 / (se2 + tau2))
        expected_se = np.sqrt(w1 * se2[0] + (1 - w1) ** 2 * mean_var)
        assert p.races[0].pooled_se == pytest.approx(expected_se)
        assert p.races[0].pooled_se < 0.01  # pooling narrows, never widens, a precise race

    def test_one_very_noisy_race_cannot_collapse_pooling(self) -> None:
        # Regression (PR review): precise races that clearly differ, plus one
        # race with a huge se. The old unweighted tau^2 (variance minus the
        # *average* se^2) floored at 0 here and replaced every race by the
        # season mean; DerSimonian-Laird must keep the precise races' values.
        slopes = [
            (1, "SOFT", 0.14, 0.012),
            (2, "SOFT", 0.15, 0.019),
            (3, "SOFT", 0.03, 0.005),
            (4, "SOFT", 0.07, 0.010),
            (5, "SOFT", 0.05, 0.163),  # a Monaco-like, barely identified race
        ]
        p = pool_compound(2024, 3, slopes, min_races=3)
        assert p.tau2 > 0
        for r in p.races[:4]:
            assert r.weight > 0.5, r
        assert p.races[4].weight < 0.2  # borrows most of its value from the season

    def test_min_races_guard(self) -> None:
        with pytest.raises(ValueError, match="min_races"):
            pool_compound(2024, 3, [(1, "M", 0.1, 0.01)], min_races=1)

    @pytest.mark.parametrize("bad_se", [0.0, -0.1, float("nan"), float("inf")])
    def test_bad_se_rejected(self, bad_se: float) -> None:
        with pytest.raises(ValueError, match="standard error"):
            pool_compound(2024, 3, [(1, "M", 0.1, bad_se)], min_races=3)

    def test_empty_rejected(self) -> None:
        with pytest.raises(ValueError, match="no slopes"):
            pool_compound(2024, 3, [], min_races=3)


class TestRobustSe:
    def test_a_few_extreme_draws_do_not_inflate_se(self) -> None:
        rng = np.random.default_rng(0)
        draws = np.concatenate([rng.normal(0.1, 0.01, 200), [1.0, 1.1, 0.9]])
        assert robust_se(draws, 0.8) == pytest.approx(0.01, rel=0.15)
        assert np.std(draws) > 0.1  # what the plain SD would have reported

    def test_matches_sd_for_normal_draws(self) -> None:
        draws = np.random.default_rng(1).normal(0.0, 0.02, 20_000)
        assert robust_se(draws, 0.8) == pytest.approx(0.02, rel=0.03)


class TestDerSimonianLaird:
    def test_recovers_between_race_variance(self) -> None:
        rng = np.random.default_rng(2)
        true_tau = 0.03
        se = np.full(400, 0.01)
        beta = 0.1 + rng.normal(0, true_tau, 400) + rng.normal(0, 0.01, 400)
        assert dersimonian_laird_tau2(beta, se**2) == pytest.approx(true_tau**2, rel=0.2)


class TestShrinkDraws:
    def test_centre_and_spread(self) -> None:
        rng = np.random.default_rng(0)
        draws = rng.normal(0.2, 0.02, 4000)
        slope = RaceSlope(1, "SOFT", 0.2, 0.02, weight=0.25, pooled=0.15, pooled_se=0.01)
        out = shrink_draws(draws, slope)
        assert out.mean() == pytest.approx(0.15, abs=1e-9)
        assert out.std() == pytest.approx(0.01, rel=0.05)


class TestPoolSeason:
    def _fits(self, n: int, season: int = 2024) -> list:
        cfg = Settings().with_overrides(n_bootstrap=30, cliff_age_grid_size=2, deg_warmup_laps=0)
        fits = []
        for i in range(n):
            df = make_race(Truth(), seed=200 + i)
            fits.append(
                fit_race(
                    df,
                    season=season,
                    round_num=i + 1,
                    race_name=f"R{i + 1}",
                    c_numbers={"HARD": 2, "MEDIUM": 3, "SOFT": 4},
                    cfg=cfg,
                    rng=np.random.default_rng(i),
                )
            )
        return fits

    def test_pools_by_c_number(self) -> None:
        pooled = pool_season(self._fits(3), min_races=3, se_level=0.8)
        assert sorted(pooled) == [2, 3, 4]
        assert pooled[4].season_mean == pytest.approx(0.12, rel=0.05)
        assert len(pooled[4].races) == 3

    def test_refuses_to_mix_seasons(self) -> None:
        fits = self._fits(1) + self._fits(1, season=2026)
        with pytest.raises(ValueError, match="across seasons"):
            pool_season(fits, min_races=2, se_level=0.8)

    def test_unknown_c_number_left_out(self) -> None:
        fits = self._fits(1)
        object.__setattr__(fits[0], "c_numbers", {"HARD": None, "MEDIUM": None, "SOFT": None})
        assert dict(pool_season(fits, min_races=2, se_level=0.8)) == {}
