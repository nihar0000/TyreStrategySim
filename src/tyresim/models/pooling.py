"""
Partial pooling of degradation slopes across a season's races (empirical Bayes).

Plain-language why: at some races a compound gets very few clean laps (2024
had 725 clean soft laps across the whole season). A slope from 40 laps is
noisy; on its own it could say the soft barely wears. Partial pooling pulls
each race's estimate towards the season average for the same rubber (same
C-number), by an amount that depends on how much we trust it:

    beta_pooled = w * beta_race + (1 - w) * beta_season,    w = tau^2 / (tau^2 + se^2)

  se^2   how uncertain this race's own estimate is (from its bootstrap)
  tau^2  how much races genuinely differ for this compound (estimated from
         the spread of the race estimates, minus the part noise explains)

A race with plenty of laps (small se) keeps its own value (w ~ 1); a race
with few laps borrows from the season (w ~ 0). If races genuinely differ a
lot (large tau^2, e.g. Bahrain's abrasive surface vs Monaco), little
pooling happens. Seasons are never pooled together (2026 regulation reset).
"""

from __future__ import annotations

from dataclasses import dataclass
from statistics import NormalDist
from types import MappingProxyType
from typing import TYPE_CHECKING

import numpy as np
import numpy.typing as npt

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from tyresim.models.degradation import DegFit

FloatArray = npt.NDArray[np.float64]


@dataclass(frozen=True)
class RaceSlope:
    """One race's estimate of one compound's slope, before and after pooling."""

    round: int
    compound: str
    beta: float
    se: float
    weight: float  # w: share of the pooled value that is the race's own estimate
    pooled: float
    pooled_se: float  # standard error after pooling (see shrink_draws)


@dataclass(frozen=True)
class PooledCompound:
    """Season-level summary for one C-number."""

    season: int
    c_number: int
    season_mean: float
    tau2: float
    pooled: bool  # False when fewer than min_races races: each race stands alone
    races: tuple[RaceSlope, ...]

    def for_round(self, round_num: int) -> RaceSlope | None:
        return next((r for r in self.races if r.round == round_num), None)


def pool_compound(
    season: int, c_number: int, slopes: Sequence[tuple[int, str, float, float]], min_races: int
) -> PooledCompound:
    """Pool (round, compound, beta, se) estimates for one C-number.

    tau^2 uses the DerSimonian-Laird estimator, the standard random-effects
    choice: it compares each race's distance from the precision-weighted mean
    to that race's own noise. An earlier unweighted version (variance of the
    slopes minus the *average* se^2) let one or two very noisy races (2024
    Monaco, Saudi) swamp the average and floor tau^2 at 0 for most
    C-numbers, replacing even precise races by the season mean. In DL a noisy
    race carries little weight in both terms, so it can't do that.
    The season mean is then precision-weighted (1 / (se^2 + tau^2)).
    """
    if not slopes:
        msg = "no slopes to pool"
        raise ValueError(msg)
    if min_races < 2:
        msg = "min_races must be >= 2 (between-race variance needs two races)"
        raise ValueError(msg)
    beta = np.array([s[2] for s in slopes], dtype=np.float64)
    se = np.array([s[3] for s in slopes], dtype=np.float64)
    se2 = se**2
    if not np.all(np.isfinite(se)) or np.any(se <= 0):
        msg = f"C{c_number}: every slope needs a positive, finite standard error"
        raise ValueError(msg)

    if len(slopes) < min_races:
        mean = float(np.average(beta, weights=1.0 / se2))
        races = tuple(RaceSlope(r, c, b, s, 1.0, b, s) for r, c, b, s in slopes)
        return PooledCompound(season, c_number, mean, float("nan"), False, races)

    tau2 = dersimonian_laird_tau2(beta, se2)
    mean = float(np.average(beta, weights=1.0 / (se2 + tau2)))
    # The season mean is itself estimated: keep its uncertainty, or a race
    # fully shrunk to it (w = 0, when tau^2 = 0) would claim zero spread.
    mean_var = 1.0 / float(np.sum(1.0 / (se2 + tau2)))
    w = tau2 / (tau2 + se2)
    pooled = w * beta + (1.0 - w) * mean
    pooled_se = np.sqrt(w * se2 + (1.0 - w) ** 2 * mean_var)
    races = tuple(
        RaceSlope(r, c, b, s, float(wi), float(pi), float(qi))
        for (r, c, b, s), wi, pi, qi in zip(slopes, w, pooled, pooled_se, strict=True)
    )
    return PooledCompound(season, c_number, mean, tau2, True, races)


def dersimonian_laird_tau2(beta: FloatArray, se2: FloatArray) -> float:
    """Between-race variance tau^2 (DerSimonian-Laird), floored at 0.

    Q = sum w_i (beta_i - mean_FE)^2 with w_i = 1 / se_i^2 measures how far the
    races scatter in units of their own noise; Q - (k - 1) is the excess
    beyond what noise alone would give, rescaled to slope units.
    """
    w = 1.0 / se2
    mean_fe = float(np.sum(w * beta) / np.sum(w))
    q = float(np.sum(w * (beta - mean_fe) ** 2))
    denom = float(np.sum(w) - np.sum(w**2) / np.sum(w))
    if denom <= 0.0:
        return 0.0
    return max(0.0, (q - (len(beta) - 1)) / denom)


def robust_se(draws: FloatArray, level: float) -> float:
    """Standard error from the central interval of the draws (half-width / z).

    The plain standard deviation of bootstrap draws is dominated by a few
    extreme resamples when a race is weakly identified; the interval-based
    version describes where most draws actually lie.
    """
    tail = (1.0 - level) / 2.0
    lo, hi = np.quantile(draws, [tail, 1.0 - tail])
    z = float(NormalDist().inv_cdf(1.0 - tail))
    return float((hi - lo) / (2.0 * z))


def pool_season(
    fits: Sequence[DegFit], min_races: int, se_level: float
) -> Mapping[int, PooledCompound]:
    """Pool every fitted compound with a known C-number, by C-number.

    Each race's se comes from its central `se_level` bootstrap interval
    (`deg_interval_level`), the same interval the reports show.

    Compounds at races missing from the nominations file have no C-number
    and are left out (they can't be matched to the right rubber).
    """
    seasons = {f.season for f in fits}
    if len(seasons) > 1:
        msg = f"never pool across seasons (regulation resets); got {sorted(seasons)}"
        raise ValueError(msg)
    by_c: dict[int, list[tuple[int, str, float, float]]] = {}
    for fit in fits:
        for compound in fit.spec.compounds:
            c = fit.c_numbers.get(compound)
            if c is None:
                continue
            se = robust_se(fit.draws_of(f"beta:{compound}"), se_level)
            by_c.setdefault(c, []).append((fit.round, compound, fit.beta(compound), se))
    if not by_c:
        return MappingProxyType({})
    season = seasons.pop()
    return MappingProxyType(
        {c: pool_compound(season, c, sorted(s), min_races) for c, s in sorted(by_c.items())}
    )


def shrink_draws(draws: FloatArray, slope: RaceSlope) -> FloatArray:
    """Bootstrap draws of beta moved to the pooled estimate.

    The centre moves to the pooled value and the spread is rescaled from se
    to pooled_se, where pooled_se^2 = w * se^2 + (1 - w)^2 * Var(season mean).
    The first part is the usual normal-normal posterior variance; the second
    keeps the uncertainty in the season mean itself, so even a race fully
    shrunk to the season mean (w = 0) keeps an honest, non-zero spread.
    """
    centre = float(np.mean(draws))
    out: FloatArray = slope.pooled + (slope.pooled_se / slope.se) * (draws - centre)
    return out
