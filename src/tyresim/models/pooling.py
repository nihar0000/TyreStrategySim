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

    tau^2 uses the method of moments: observed variance of the race slopes
    minus the average sampling variance, floored at 0. The season mean is
    precision-weighted (1 / (se^2 + tau^2)), so noisy races count for less.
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

    tau2 = max(0.0, float(np.var(beta, ddof=1) - se2.mean()))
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


def pool_season(fits: Sequence[DegFit], min_races: int) -> Mapping[int, PooledCompound]:
    """Pool every fitted compound with a known C-number, by C-number.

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
            se = float(np.std(fit.draws_of(f"beta:{compound}"), ddof=1))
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
