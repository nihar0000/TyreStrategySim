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
    beta = np.array([s[2] for s in slopes], dtype=np.float64)
    se = np.array([s[3] for s in slopes], dtype=np.float64)
    res = _pool(beta, se, min_races, f"C{c_number}")
    races = tuple(
        RaceSlope(r, c, b, s, float(wi), float(pi), float(qi))
        for (r, c, b, s), wi, pi, qi in zip(slopes, res.weight, res.values, res.se, strict=True)
    )
    return PooledCompound(season, c_number, res.mean, res.tau2, res.pooled, races)


@dataclass(frozen=True)
class _PoolResult:
    mean: float
    tau2: float  # NaN when not pooled
    pooled: bool
    weight: FloatArray  # w per race (1.0 when not pooled)
    values: FloatArray  # pooled estimate per race
    se: FloatArray  # standard error after pooling


def _pool(values: FloatArray, se: FloatArray, min_races: int, label: str) -> _PoolResult:
    """Empirical-Bayes partial pooling of one quantity across a season's races.

    Shared by the slope (per C-number) and fresh-tyre gap (per C-number
    pair) pooling, so both use the same maths: DerSimonian-Laird tau^2,
    precision-weighted season mean, w = tau^2 / (tau^2 + se^2). With fewer
    than `min_races` races there is no pooling (w = 1, each race stands alone).
    """
    if min_races < 2:
        msg = "min_races must be >= 2 (between-race variance needs two races)"
        raise ValueError(msg)
    if not np.all(np.isfinite(se)) or np.any(se <= 0):
        msg = f"{label}: every estimate needs a positive, finite standard error"
        raise ValueError(msg)
    se2 = se**2
    if values.size < min_races:
        mean = float(np.average(values, weights=1.0 / se2))
        ones = np.ones_like(values)
        return _PoolResult(mean, float("nan"), False, ones, values.copy(), se.copy())
    tau2 = dersimonian_laird_tau2(values, se2)
    mean = float(np.average(values, weights=1.0 / (se2 + tau2)))
    # The season mean is itself estimated: keep its uncertainty, or a race
    # fully shrunk to it (w = 0, when tau^2 = 0) would claim zero spread.
    mean_var = 1.0 / float(np.sum(1.0 / (se2 + tau2)))
    w = tau2 / (tau2 + se2)
    pooled = w * values + (1.0 - w) * mean
    pooled_se = np.sqrt(w * se2 + (1.0 - w) ** 2 * mean_var)
    return _PoolResult(mean, tau2, True, w, pooled, pooled_se)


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


# ---------------------------------------------------------------------------
# Fresh-tyre pace gaps between compounds (the soft-bias fix, ADR 0010)
# ---------------------------------------------------------------------------
#
# Plain-language why: on fresh tyres the softer rubber has more grip, so it is
# faster. A single race's fit sometimes says otherwise (2025 Bahrain: fresh
# MEDIUM 0.34 s/lap slower than fresh HARD), usually because the softer tyre
# ran few laps, in traffic or under tyre management. Those noisy gaps pushed
# the optimiser towards soft-heavy plans. So, as for the slopes, each race's
# gap is pulled towards the season's typical gap between the same two rubbers
# (same C-number pair, e.g. C3 -> C4), by an amount set by how precise the
# race's own estimate is.


@dataclass(frozen=True)
class RaceGap:
    """One race's fresh-tyre gap (softer minus harder, s/lap), before and after pooling.

    Negative = the softer compound is faster when new (the physical order).
    """

    round: int
    harder: str
    softer: str
    gap: float
    se: float
    weight: float
    pooled: float
    pooled_se: float


@dataclass(frozen=True)
class PooledGap:
    """Season-level summary for one C-number pair (harder, softer)."""

    season: int
    c_pair: tuple[int, int]
    season_mean: float
    tau2: float
    pooled: bool  # False when fewer than min_races races: each race stands alone
    races: tuple[RaceGap, ...]

    @property
    def inverted(self) -> bool:
        """The season's typical gap says the softer rubber is slower when new.

        Physically backwards, so it is not used as a shrinkage target (owner
        decision, 2026-11-27): the races keep their own gap, the order guard
        still applies, and the pair is flagged season_gap_inverted. Only a
        pooled pair (at least min_races races) is skipped and flagged; an
        unpooled pair isn't pooled anyway, so it gets no flag.
        """
        return self.season_mean > 0.0

    def for_round(self, round_num: int) -> RaceGap | None:
        return next((r for r in self.races if r.round == round_num), None)


def offset_draws(fit: DegFit) -> FloatArray:
    """(D, C) fresh-tyre offsets per draw; the reference (hardest) compound is 0."""
    cols = [
        np.zeros(fit.draws.shape[0], dtype=np.float64)
        if i == 0
        else fit.draws_of(f"offset:{c}").astype(np.float64)
        for i, c in enumerate(fit.spec.compounds)
    ]
    return np.column_stack(cols)


def offset_point(fit: DegFit) -> FloatArray:
    """(C,) fresh-tyre offsets at the point estimate; the reference compound is 0."""
    return np.array(
        [0.0 if i == 0 else fit.value(f"offset:{c}") for i, c in enumerate(fit.spec.compounds)],
        dtype=np.float64,
    )


def adjacent_pairs(fit: DegFit) -> list[tuple[int, str, str]]:
    """(index of the softer compound, harder, softer) for neighbouring fitted compounds.

    spec.compounds is ordered hardest first, so neighbours are one nomination
    step apart (H->M, M->S), or two when the middle compound was too thin to fit.
    """
    comps = fit.spec.compounds
    return [(k, comps[k - 1], comps[k]) for k in range(1, len(comps))]


def pool_gaps(
    fits: Sequence[DegFit], min_races: int, se_level: float
) -> Mapping[tuple[int, int], PooledGap]:
    """Pool every neighbouring-compound gap with known C-numbers, by C-number pair.

    Never across seasons (regulation resets). A pair seen at fewer than
    `min_races` races is kept but not pooled. Each race's se comes from its
    central `se_level` bootstrap interval of the gap, as for the slopes.
    """
    seasons = {f.season for f in fits}
    if len(seasons) > 1:
        msg = f"never pool across seasons (regulation resets); got {sorted(seasons)}"
        raise ValueError(msg)
    by_pair: dict[tuple[int, int], list[tuple[int, str, str, float, float]]] = {}
    for fit in fits:
        point = offset_point(fit)
        draws = offset_draws(fit)
        for k, harder, softer in adjacent_pairs(fit):
            ch, cs = fit.c_numbers.get(harder), fit.c_numbers.get(softer)
            if ch is None or cs is None:
                continue
            se = robust_se(draws[:, k] - draws[:, k - 1], se_level)
            if not np.isfinite(se) or se <= 0.0:
                # A degenerate bootstrap (every draw the same gap) has no usable
                # precision; leave that race's gap out rather than fail the season.
                continue
            gap = float(point[k] - point[k - 1])
            by_pair.setdefault((ch, cs), []).append((fit.round, harder, softer, gap, se))
    if not by_pair:
        return MappingProxyType({})
    season = seasons.pop()
    out: dict[tuple[int, int], PooledGap] = {}
    for pair, rows in sorted(by_pair.items()):
        rows.sort()
        res = _pool(
            np.array([r[3] for r in rows], dtype=np.float64),
            np.array([r[4] for r in rows], dtype=np.float64),
            min_races,
            f"C{pair[0]}->C{pair[1]}",
        )
        races = tuple(
            RaceGap(rd, h, so, g, e, float(w), float(v), float(q))
            for (rd, h, so, g, e), w, v, q in zip(rows, res.weight, res.values, res.se, strict=True)
        )
        out[pair] = PooledGap(season, pair, res.mean, res.tau2, res.pooled, races)
    return MappingProxyType(out)


def shrink_gap_draws(draws: FloatArray, gap: RaceGap) -> FloatArray:
    """Gap draws moved to the pooled estimate (same rescaling as shrink_draws)."""
    centre = float(np.mean(draws))
    out: FloatArray = gap.pooled + (gap.pooled_se / gap.se) * (draws - centre)
    return out


def _decreasing_projection(row: FloatArray) -> FloatArray:
    """Least-squares non-increasing fit to one row (pool-adjacent-violators)."""
    blocks: list[list[float]] = []  # [sum, count]
    for v in row:
        blocks.append([float(v), 1.0])
        # Non-increasing: a later block's mean may not exceed an earlier one's.
        while len(blocks) > 1 and blocks[-1][0] / blocks[-1][1] > blocks[-2][0] / blocks[-2][1]:
            total, count = blocks.pop()
            blocks[-1][0] += total
            blocks[-1][1] += count
    out: FloatArray = np.concatenate([np.full(int(n), t / n) for t, n in blocks])
    return out


def order_guard(offsets: FloatArray, tol: float = 1e-12) -> tuple[FloatArray, FloatArray]:
    """Make fresh-tyre offsets non-increasing from hardest to softest, per draw.

    Each draw (row of `offsets`, compounds hardest first, the hardest is the
    reference at 0) with a softer compound slower than a harder one when new
    is replaced by its least-squares projection onto 0 >= o_1 >= o_2 >= ...:
    the reference stays fixed, violating neighbours are averaged, and nothing
    may end up slower than the reference. (Isotonic regression of the
    non-reference offsets, then capped at 0: the capped isotonic fit is the
    projection with the bound.)

    Why the reference is held fixed: an earlier unanchored version moved the
    hardest compound too and then shifted everything back, which widened a
    soft's advantage that was already in the right order (QA, 2026-11-27):
    [0, 0.2, -0.3] became [0, 0, -0.4] instead of [0, 0, -0.3], favouring the
    soft, the very bias this fix targets.

    Returns the guarded offsets and, per compound, the share of draws the
    guard changed (reported, so the data's disagreements stay visible).
    """
    out = offsets.astype(np.float64, copy=True)
    for i in range(out.shape[0]):  # draws (hundreds) x compounds (<= 3): not the hot path
        row = out[i]
        if row.size > 1 and (np.any(np.diff(row) > tol) or np.any(row[1:] > row[0] + tol)):
            rest = _decreasing_projection(row[1:] - row[0])
            out[i, 1:] = row[0] + np.minimum(rest, 0.0)
    moved: FloatArray = (np.abs(out - offsets) > 1e-9).mean(axis=0).astype(np.float64)
    return out, moved
