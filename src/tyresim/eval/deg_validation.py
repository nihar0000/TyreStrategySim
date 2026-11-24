"""
Held-out validation of the degradation model against naive baselines
(PROJECT_SPEC §9). Every parameter used to score a stint is refitted
without that stint. The curve shape (warm-up/cliff and a*) was chosen once
on the full race, which slightly flatters the within-race scores (ADR 0003);
the previous-race, LORO and forward-chaining comparisons are fully
out-of-sample.

Scoring uses the anchored-stint protocol (eval/metrics.py): the first few
clean laps of a held-out stint set its level, then each model predicts the
rest of the stint from its within-stint shape.

What is compared, per race:
  structured    the selected model, refitted with that stint's whole
                driver-stint held out (grouped K-fold within the race)
  constant      baseline (a): pace stays at the anchor level
  no_progress   baseline (b): linear deg with no fuel/track term, so the
                tyre slope soaks up the fuel gain (the confound ignored)
  prev_race     baseline (c): the most recent earlier race that was fitted
                (an excluded wet race is skipped), matched on the same
                Pirelli C-number (by label only if neither race has C-numbers)
  gbm           challenger: gradient boosting on the structured model's
                residuals (structured + GBM vs structured alone)
  loro / fwd    cross-race transfer: linear curves from season averages
                (mean gamma, precision-weighted C-number slope) of the other
                races (leave-one-race-out) or of earlier races only (forward
                chaining: never the future to predict the past); compared
                with constant pace on the same stints

Calibration: the share of held-out stints whose observed slope falls inside
the bootstrap interval. The parameter interval only reflects uncertainty in
the model's average slope, so it is expected to under-cover individual
stints; the predictive interval adds the stint's own slope noise.
"""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass, field
from typing import TYPE_CHECKING

import numpy as np
import numpy.typing as npt
from scipy.stats import norm
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import GroupKFold

from tyresim.eval.metrics import anchored_prediction, coverage, mae, ols_slope, rmse
from tyresim.models.degradation import (
    CompoundForm,
    DegFit,
    DegFitError,
    DegSpec,
    bootstrap_params,
    design_matrix,
    fit_params,
    identifiable,
    predict,
    shape_columns,
    within_stint_shape,
)
from tyresim.models.pooling import pool_season

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    import pandas as pd

    from tyresim.config import Settings

FloatArray = npt.NDArray[np.float64]

MODELS = ("structured", "constant", "no_progress", "gbm")

# Distinguishes validation's random stream from the fit's for the same race.
VALIDATION_STREAM = 1


@dataclass(frozen=True)
class RaceInput:
    """One race for validation: its model-ready laps and its full-data fit."""

    round: int
    race_name: str
    frame: pd.DataFrame
    fit: DegFit | None


@dataclass
class RaceValidation:
    """Held-out scores for one race (NaN where a comparison isn't possible)."""

    round: int
    race_name: str
    n_stints: int = 0
    n_laps: int = 0
    mae: dict[str, float] = field(default_factory=dict)
    rmse_structured: float = math.nan
    slope_error: dict[str, float] = field(default_factory=dict)
    n_stints_prev: int = 0
    mae_prev: float = math.nan
    mae_structured_on_prev: float = math.nan
    n_stints_transfer: int = 0
    mae_loro: float = math.nan
    mae_fwd: float = math.nan
    mae_constant_on_fwd: float = math.nan
    mae_constant_on_transfer: float = math.nan
    n_stints_fwd: int = 0
    folds_skipped: int = 0  # CV folds whose training laps couldn't identify the model
    calibration_folds_skipped: int = 0  # scored folds whose bootstrap couldn't give an interval
    fits_not_converged: int = 0  # fold and calibration fits that hit huber_max_iter
    coverage_param: float = math.nan
    coverage_predictive: float = math.nan
    n_coverage: int = 0
    note: str = ""


@dataclass
class SeasonValidation:
    season: int
    races: list[RaceValidation]
    summary: dict[str, float | int]

    def to_json(self) -> str:
        return json.dumps(_finite(asdict(self)), indent=2, sort_keys=True) + "\n"


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def scored_stints(df: pd.DataFrame, cfg: Settings) -> list[npt.NDArray[np.intp]]:
    """Row indices (in lap order) of stints long enough to anchor and score."""
    need = cfg.validation_anchor_laps + cfg.validation_min_eval_laps
    laps = df["lap_number"].to_numpy()
    out: list[npt.NDArray[np.intp]] = []
    for _, group in sorted(df.groupby("stint_id").indices.items()):
        rows = np.asarray(group, dtype=np.intp)
        ordered = rows[np.argsort(laps[rows])]
        if ordered.size >= need:
            out.append(ordered)
    return out


@dataclass
class _Scores:
    errors: list[FloatArray] = field(default_factory=list)
    slope_err: list[float] = field(default_factory=list)

    def add(self, actual: FloatArray, shape: FloatArray, x: FloatArray, k: int) -> None:
        pred = anchored_prediction(actual, shape, k)
        self.errors.append(actual[k:] - pred)
        err = abs(ols_slope(x[k:], pred) - ols_slope(x[k:], actual[k:]))
        if not math.isnan(err):
            self.slope_err.append(err)

    @property
    def mae(self) -> float:
        return mae(np.concatenate(self.errors)) if self.errors else math.nan

    @property
    def rmse(self) -> float:
        return rmse(np.concatenate(self.errors)) if self.errors else math.nan

    @property
    def slope_error(self) -> float:
        return float(np.mean(self.slope_err)) if self.slope_err else math.nan


def _gbm_features(df: pd.DataFrame, drivers: Sequence[int], compounds: Sequence[str]) -> FloatArray:
    return np.column_stack(
        [
            df["lap_number"].to_numpy(dtype=np.float64),
            df["tyre_age"].to_numpy(dtype=np.float64),
            df["laps_in_stint"].to_numpy(dtype=np.float64),
            df["compound"].map({c: i for i, c in enumerate(compounds)}).to_numpy(dtype=np.float64),
            df["driver_number"]
            .map({d: i for i, d in enumerate(drivers)})
            .to_numpy(dtype=np.float64),
        ]
    ).astype(np.float64)


def _curve_shape(
    gamma: float,
    beta: float,
    df: pd.DataFrame,
    form: CompoundForm | None = None,
    params: dict[str, float] | None = None,
    warmup_laps: int = 0,
) -> FloatArray:
    """gamma*lap + beta*age (+ warm-up and cliff when a full form is given)."""
    age = df["tyre_age"].to_numpy(dtype=np.float64)
    out = gamma * df["lap_number"].to_numpy(dtype=np.float64) + beta * age
    if form is not None and params is not None:
        if form.warmup:
            lis = df["laps_in_stint"].to_numpy(dtype=np.float64)
            after_stop = df["stint"].to_numpy() > 1  # same rule as the model
            out = out + params["warmup"] * ((lis <= warmup_laps) & after_stop)
        if form.cliff_age is not None:
            out = out + params["cliff"] * np.maximum(0.0, age - form.cliff_age) ** 2
    result: FloatArray = np.asarray(out, dtype=np.float64)
    return result


def _matching_compound(source: DegFit, target: DegFit, compound: str) -> str | None:
    """The compound in `source` that is the same rubber as `compound` in `target`."""
    c = target.c_numbers.get(compound)
    for other in source.spec.compounds:
        oc = source.c_numbers.get(other)
        if c is not None and oc == c:
            return other
        if c is None and oc is None and other == compound:
            return other
    return None


def _prev_race_shape(prev: DegFit, fit: DegFit, df: pd.DataFrame) -> FloatArray:
    """Shape from the previous race's full model; NaN where no matching rubber."""
    out = np.full(len(df), np.nan)
    for compound in fit.spec.compounds:
        src = _matching_compound(prev, fit, compound)
        if src is None:
            continue
        rows = (df["compound"] == compound).to_numpy()
        form = prev.spec.forms[src]
        extra = {
            "warmup": prev.get(f"warmup:{src}") or 0.0,
            "cliff": prev.get(f"cliff:{src}") or 0.0,
        }
        out[rows] = _curve_shape(
            prev.gamma, prev.beta(src), df[rows], form, extra, prev.spec.warmup_laps
        )
    return out


def _transfer_shape(
    train: Sequence[DegFit], fit: DegFit, df: pd.DataFrame, cfg: Settings
) -> FloatArray:
    """Season-average gamma and pooled C-number slopes from other races."""
    out = np.full(len(df), np.nan)
    if not train:
        return out
    gamma = float(np.mean([f.gamma for f in train]))
    pooled = pool_season(train, cfg.pooling_min_races, cfg.deg_interval_level)
    for compound in fit.spec.compounds:
        c = fit.c_numbers.get(compound)
        if c is None or c not in pooled:
            continue
        rows = (df["compound"] == compound).to_numpy()
        out[rows] = _curve_shape(gamma, pooled[c].season_mean, df[rows])
    return out


def _score_subset(
    df: pd.DataFrame, stints: Sequence[npt.NDArray[np.intp]], shapes: dict[str, FloatArray], k: int
) -> tuple[dict[str, _Scores], int, int]:
    """Score several shapes on the stints where every one of them is defined.

    Returns (scores, stints scored, laps scored).
    """
    scores = {name: _Scores() for name in shapes}
    y = df["lap_time_s"].to_numpy(dtype=np.float64)
    x = df["laps_in_stint"].to_numpy(dtype=np.float64)
    used = laps = 0
    for rows in stints:
        if any(np.isnan(s[rows]).any() for s in shapes.values()):
            continue
        used += 1
        laps += len(rows) - k
        for name, s in shapes.items():
            scores[name].add(y[rows], s[rows], x[rows], k)
    return scores, used, laps


# ---------------------------------------------------------------------------
# Per-race validation
# ---------------------------------------------------------------------------


def validate_race(
    race: RaceInput,
    prev: DegFit | None,
    loro_train: Sequence[DegFit],
    fwd_train: Sequence[DegFit],
    cfg: Settings,
    rng: np.random.Generator,
) -> RaceValidation:
    """Score one race. See the module docstring for what each column means."""
    out = RaceValidation(round=race.round, race_name=race.race_name)
    fit = race.fit
    if fit is None:
        out.note = "not fitted"
        return out
    df = race.frame[race.frame["compound"].isin(fit.spec.compounds)].reset_index(drop=True)
    stints = scored_stints(df, cfg)
    k = cfg.validation_anchor_laps
    if not stints:
        out.note = "no stint long enough to score"
        return out

    spec = fit.spec
    no_progress = DegSpec(
        spec.compounds,
        spec.drivers,
        {c: CompoundForm() for c in spec.compounds},
        spec.warmup_laps,
        progress=False,
    )
    n = len(df)
    shapes = {name: np.zeros(n) for name in MODELS}
    y = df["lap_time_s"].to_numpy(dtype=np.float64)
    x = df["laps_in_stint"].to_numpy(dtype=np.float64)
    gbm_x = _gbm_features(df, spec.drivers, spec.compounds)
    slopes_actual: list[float] = []
    lower_p: list[float] = []
    upper_p: list[float] = []
    lower_q: list[float] = []
    upper_q: list[float] = []
    tail = (1.0 - cfg.deg_interval_level) / 2.0
    z_tail = float(norm.ppf(1.0 - tail))

    groups = df["stint_id"].to_numpy()
    n_splits = min(cfg.deg_cv_folds, len(np.unique(groups)))
    keep = shape_columns(spec)
    for train_idx, test_idx in GroupKFold(n_splits=n_splits).split(df, groups=groups):
        train, test = df.iloc[train_idx], df.iloc[test_idx]
        fold_fits = None
        if identifiable(spec, train, cfg):
            try:
                fold_fits = (fit_params(spec, train, cfg), fit_params(no_progress, train, cfg))
            except DegFitError:
                fold_fits = None  # the optimiser failed on this fold; skipped below
        if fold_fits is None:
            # The training laps can't estimate some term (a compound, a cliff
            # or warm-up with no support, too few multi-stint drivers), or the
            # optimiser failed on them: leave this whole fold's held-out
            # stints unscored, and out of the calibration, rather than score
            # them with a term zeroed or crash the whole season's validation.
            for name in shapes:
                shapes[name][test_idx] = np.nan
            out.folds_skipped += 1
            continue
        fold_fit, np_fit = fold_fits
        params = fold_fit.params
        shapes["structured"][test_idx] = within_stint_shape(spec, params, test)
        np_params = np_fit.params
        out.fits_not_converged += int(not fold_fit.converged) + int(not np_fit.converged)
        shapes["no_progress"][test_idx] = within_stint_shape(no_progress, np_params, test)

        gbm = HistGradientBoostingRegressor(
            max_iter=cfg.gbm_max_iter,
            learning_rate=cfg.gbm_learning_rate,
            min_samples_leaf=cfg.gbm_min_samples_leaf,
            categorical_features=[3, 4],
            early_stopping=False,
            random_state=cfg.random_seed,
        )
        train_resid = y[train_idx] - predict(spec, params, train)
        gbm.fit(gbm_x[train_idx], train_resid)
        # Lap noise for the predictive interval: the *plain* residual SD of
        # the training fold, with a degrees-of-freedom correction. The
        # observed stint slope is an ordinary least-squares slope over raw
        # laps (outlier laps included), so its sampling spread follows the
        # plain variance; a robust (MAD) sigma understates it. Checked by
        # test_predictive_interval_is_calibrated_when_the_model_is_right.
        dof = max(len(train_idx) - len(params), 1)
        centred = train_resid - train_resid.mean()
        lap_sigma = math.sqrt(float(centred @ centred) / dof)
        shapes["gbm"][test_idx] = shapes["structured"][test_idx] + np.asarray(
            gbm.predict(gbm_x[test_idx]), dtype=np.float64
        )

        # Calibration of the stint-slope interval, from a bootstrap on the
        # training fold only (the held-out stints never inform it).
        try:
            boot = bootstrap_params(spec, train, cfg, rng, cfg.validation_bootstrap)
        except DegFitError:
            # Too weakly identified for an interval: this fold's stints are
            # still scored for MAE but left out of the coverage, and counted.
            out.calibration_folds_skipped += 1
            continue
        out.fits_not_converged += boot.not_converged
        draws = boot.draws
        draw_shapes = design_matrix(spec, test)[:, keep] @ draws[:, 1:][:, keep].T
        local = {int(r): i for i, r in enumerate(test_idx)}
        for rows in stints:
            if int(rows[0]) not in local:  # stint not in this fold's test set
                continue
            idx = np.array([local[int(r)] for r in rows[k:]])
            xs = x[rows[k:]]
            dx = xs - xs.mean()
            sxx = float(dx @ dx)
            if sxx == 0.0:
                continue
            s = draw_shapes[idx]
            draw_slopes = dx @ (s - s.mean(axis=0)) / sxx
            slopes_actual.append(ols_slope(xs, y[rows[k:]]))
            lo, hi = np.quantile(draw_slopes, [tail, 1 - tail])
            lower_p.append(float(lo))
            upper_p.append(float(hi))
            # Predictive: model uncertainty plus this stint's own slope noise,
            # combined as variances (normal approximation; steadier than
            # quantiles of a few dozen noisy draws).
            spread = math.sqrt(float(np.var(draw_slopes, ddof=1)) + lap_sigma**2 / sxx)
            centre = float(np.mean(draw_slopes))
            lower_q.append(centre - z_tail * spread)
            upper_q.append(centre + z_tail * spread)

    scores, used, used_laps = _score_subset(df, stints, shapes, k)
    out.n_stints = used
    out.n_laps = used_laps
    if used == 0:
        out.note = f"all {len(stints)} scorable stints were in skipped folds"
    out.mae = {name: s.mae for name, s in scores.items()}
    out.slope_error = {name: s.slope_error for name, s in scores.items()}
    out.rmse_structured = scores["structured"].rmse

    actual = np.array(slopes_actual)
    out.coverage_param = coverage(actual, np.array(lower_p), np.array(upper_p))
    out.coverage_predictive = coverage(actual, np.array(lower_q), np.array(upper_q))
    out.n_coverage = int(actual.size)

    if prev is not None:
        prev_scores, n_prev, _ = _score_subset(
            df,
            stints,
            {"prev": _prev_race_shape(prev, fit, df), "structured": shapes["structured"]},
            k,
        )
        out.n_stints_prev = n_prev
        out.mae_prev = prev_scores["prev"].mae
        out.mae_structured_on_prev = prev_scores["structured"].mae

    transfer, n_transfer, _ = _score_subset(
        df,
        stints,
        {
            "loro": _transfer_shape(loro_train, fit, df, cfg),
            "constant": shapes["constant"],
        },
        k,
    )
    out.n_stints_transfer = n_transfer
    out.mae_loro = transfer["loro"].mae
    out.mae_constant_on_transfer = transfer["constant"].mae
    if fwd_train:
        fwd, n_fwd, _ = _score_subset(
            df,
            stints,
            {"fwd": _transfer_shape(fwd_train, fit, df, cfg), "constant": shapes["constant"]},
            k,
        )
        out.n_stints_fwd = n_fwd
        out.mae_fwd = fwd["fwd"].mae
        out.mae_constant_on_fwd = fwd["constant"].mae
    return out


# ---------------------------------------------------------------------------
# Season
# ---------------------------------------------------------------------------


def validate_season(
    season: int,
    races: Sequence[RaceInput],
    cfg: Settings,
    progress: Callable[[RaceValidation], None] | None = None,
) -> SeasonValidation:
    """Validate every race of a season, in round order.

    Each race gets its own random stream, seeded from (seed, season, round),
    so its calibration numbers don't depend on which races ran before it.
    """
    ordered = sorted(races, key=lambda r: r.round)
    fitted = [r.fit for r in ordered if r.fit is not None]
    results: list[RaceValidation] = []
    for race in ordered:
        earlier = [f for f in fitted if f.round < race.round]
        others = [f for f in fitted if f.round != race.round]
        prev = earlier[-1] if earlier else None
        rng = np.random.default_rng([cfg.random_seed, season, race.round, VALIDATION_STREAM])
        result = validate_race(race, prev, others, earlier, cfg, rng)
        results.append(result)
        if progress is not None:
            progress(result)
    summary = summarise(results, cfg.validation_min_compare_stints)
    summary["interval_level"] = cfg.deg_interval_level
    summary["min_compare_stints"] = cfg.validation_min_compare_stints
    return SeasonValidation(season, results, summary)


def _wins(
    results: Sequence[RaceValidation],
    ours: Callable[[RaceValidation], float],
    theirs: Callable[[RaceValidation], float],
) -> tuple[int, int]:
    pairs = [(ours(r), theirs(r)) for r in results]
    valid = [(a, b) for a, b in pairs if not (math.isnan(a) or math.isnan(b))]
    return sum(a < b for a, b in valid), len(valid)


def summarise(
    results: Sequence[RaceValidation], min_compare_stints: int = 1
) -> dict[str, float | int]:
    """Headline numbers: in how many races the model beats each baseline.

    A race only counts in a comparison when at least min_compare_stints
    stints were scored for it (a win or loss on two stints says little).
    """
    scored = [r for r in results if r.n_stints > 0]
    summary: dict[str, float | int] = {"races_scored": len(scored)}

    def m(name: str) -> Callable[[RaceValidation], float]:
        return lambda r: r.mae.get(name, math.nan)

    within = [r for r in scored if r.n_stints >= min_compare_stints]
    for name in ("constant", "no_progress"):
        won, of = _wins(within, m("structured"), m(name))
        summary[f"beats_{name}"] = won
        summary[f"compared_{name}"] = of
    prev_ok = [r for r in scored if r.n_stints_prev >= min_compare_stints]
    won, of = _wins(prev_ok, lambda r: r.mae_structured_on_prev, lambda r: r.mae_prev)
    summary["beats_prev_race"], summary["compared_prev_race"] = won, of
    won, of = _wins(within, m("gbm"), m("structured"))
    summary["gbm_beats_structured"], summary["compared_gbm"] = won, of
    loro_ok = [r for r in scored if r.n_stints_transfer >= min_compare_stints]
    won, of = _wins(loro_ok, lambda r: r.mae_loro, lambda r: r.mae_constant_on_transfer)
    summary["loro_beats_constant"], summary["compared_loro"] = won, of
    fwd_ok = [r for r in scored if r.n_stints_fwd >= min_compare_stints]
    won, of = _wins(fwd_ok, lambda r: r.mae_fwd, lambda r: r.mae_constant_on_fwd)
    summary["fwd_beats_constant"], summary["compared_fwd"] = won, of
    summary["folds_skipped"] = sum(r.folds_skipped for r in results)
    summary["calibration_folds_skipped"] = sum(r.calibration_folds_skipped for r in results)
    summary["fits_not_converged"] = sum(r.fits_not_converged for r in results)

    for name in MODELS:
        vals = [r.mae[name] for r in scored if not math.isnan(r.mae.get(name, math.nan))]
        summary[f"median_mae_{name}"] = float(np.median(vals)) if vals else math.nan
    n_cov = sum(r.n_coverage for r in scored)
    summary["n_coverage"] = n_cov
    for kind in ("param", "predictive"):
        num = sum(getattr(r, f"coverage_{kind}") * r.n_coverage for r in scored if r.n_coverage)
        summary[f"coverage_{kind}"] = num / n_cov if n_cov else math.nan
    return summary


def _finite(obj: object) -> object:
    """Replace NaN (comparison not possible) with None so the JSON is standard.

    inf is never a legitimate score, so it fails loudly instead.
    """
    if isinstance(obj, float):
        if math.isinf(obj):
            msg = "infinite value in validation results"
            raise ValueError(msg)
        return None if math.isnan(obj) else round(obj, 6)
    if isinstance(obj, dict):
        return {k: _finite(v) for k, v in obj.items()}
    if isinstance(obj, list | tuple):
        return [_finite(v) for v in obj]
    return obj
