"""
Tyre-degradation model: how much slower each compound gets per lap of age,
separated from the car getting faster as fuel burns off.

The model, for one race (PROJECT_SPEC §7.1):

    lap_time = μ + b_driver + o_compound + γ·race_lap + f_compound(tyre_age) + ε

  μ           base pace of the event (intercept)
  b_driver    each driver/car's own pace (fixed effect, ADR 0004)
  o_compound  each compound's pace on a fresh set (the soft starts faster)
  γ           race-progress slope: fuel burn + track rubbering-in, s per lap.
              Expected negative (the car gets faster).
  f_compound  the degradation curve, s lost versus a fresh set. One of
                linear              β·a
                warm-up + linear    w·𝟙[laps_in_stint ≤ k, stint > 1] + β·a
                                    (only sets fitted at a pit stop; see
                                    _warmup_indicator)
                linear + cliff      β·a + δ·max(0, a − a*)²
              (warm-up and cliff can both be present.)
  ε           lap-to-lap noise, σ per driver.

Why the fit is joint across every stint of every driver ("the confound"):
inside one stint tyre age and race lap rise together, one lap at a time, so
from that stint alone "tyres got 0.08 s slower per lap" and "tyres got
0.13 s slower but fuel made the car 0.05 s faster" fit equally well. At a pit
stop tyre age drops back to ~0 while race lap keeps going, and that reset is
what separates γ from β. So the model is fitted on all stints of all
drivers in the race at once, and refuses to fit a race where too few
drivers have two or more stints.

Why Huber regression: it behaves like least squares for ordinary lap-to-lap
scatter but gives far less weight to the occasional slow lap the cleaning
rules missed (a lock-up, a lift for a backmarker), so one bad lap can't drag
the degradation slope.
"""

from __future__ import annotations

import math
import warnings
from dataclasses import dataclass
from types import MappingProxyType
from typing import TYPE_CHECKING

import numpy as np
import numpy.typing as npt
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import HuberRegressor
from sklearn.model_selection import GroupKFold

from tyresim.data.schemas import Compound

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    import pandas as pd

    from tyresim.config import Settings

FloatArray = npt.NDArray[np.float64]

# Hardest first: the hardest compound fitted is the reference for the
# compound pace offsets, and "softer" means later in this tuple.
DRY_ORDER: tuple[str, ...] = (Compound.HARD.value, Compound.MEDIUM.value, Compound.SOFT.value)

# 1.4826 × MAD estimates σ for normally distributed noise (robust to outliers).
MAD_TO_SIGMA = 1.4826

MODEL_VERSION = "deg-1"

# Columns of the model-ready frame (features.stints.model_frame) the fit reads.
MODEL_COLUMNS: tuple[str, ...] = (
    "driver_number",
    "lap_number",
    "lap_time_s",
    "stint",
    "stint_id",
    "compound",
    "laps_in_stint",
    "tyre_age",
)


class DegFitError(RuntimeError):
    """A race can't be fitted honestly (too little or unidentifiable data)."""


def _plain_state(state: Mapping[str, object]) -> dict[str, object]:
    return {k: dict(v) if isinstance(v, MappingProxyType) else v for k, v in state.items()}


def _restore_state(
    obj: object, state: Mapping[str, object], mappings: Sequence[str], arrays: Sequence[str]
) -> None:
    """Rebuild a frozen dataclass after unpickling, with its read-only guarantees."""
    for key, value in state.items():
        if key in mappings and isinstance(value, dict):
            value = MappingProxyType(value)
        if key in arrays and isinstance(value, np.ndarray):
            value.setflags(write=False)
        object.__setattr__(obj, key, value)


# ---------------------------------------------------------------------------
# Model specification and design matrix
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class CompoundForm:
    """The shape of one compound's degradation curve."""

    warmup: bool = False
    cliff_age: float | None = None  # a*: tyre age where the cliff starts

    @property
    def name(self) -> str:
        parts = (["warm-up"] if self.warmup else []) + ["linear"]
        if self.cliff_age is not None:
            parts.append(f"cliff@{self.cliff_age:g}")
        return " + ".join(parts)


@dataclass(frozen=True)
class DegSpec:
    """What columns the design matrix has, so fitting and predicting agree.

    The driver list is fixed from the full race, so a bootstrap resample or
    CV fold that happens to miss a driver still produces the same columns
    (that driver's column is all zeros and its coefficient stays ~0).
    """

    compounds: tuple[str, ...]
    drivers: tuple[int, ...]
    forms: Mapping[str, CompoundForm]
    warmup_laps: int
    # False drops the race-progress term (gamma). Only the validation
    # baseline "linear deg without fuel/track correction" uses it, to show
    # what ignoring the confound costs.
    progress: bool = True

    def __post_init__(self) -> None:
        if not self.compounds:
            msg = "a spec needs at least one compound"
            raise ValueError(msg)
        if set(self.forms) != set(self.compounds):
            msg = f"forms {sorted(self.forms)} don't match compounds {list(self.compounds)}"
            raise ValueError(msg)
        if not self.drivers:
            msg = "a spec needs at least one driver"
            raise ValueError(msg)
        object.__setattr__(self, "forms", MappingProxyType(dict(self.forms)))

    # Read-only mappings can't be pickled; store plain dicts, restore proxies.
    def __getstate__(self) -> dict[str, object]:
        return _plain_state(self.__dict__)

    def __setstate__(self, state: dict[str, object]) -> None:
        _restore_state(self, state, mappings=("forms",), arrays=())

    def with_form(self, compound: str, form: CompoundForm) -> DegSpec:
        forms = dict(self.forms)
        forms[compound] = form
        return DegSpec(self.compounds, self.drivers, forms, self.warmup_laps, self.progress)

    @property
    def columns(self) -> tuple[str, ...]:
        cols = ["gamma"] if self.progress else []
        cols += [f"offset:{c}" for c in self.compounds[1:]]
        for c in self.compounds:
            cols.append(f"beta:{c}")
            if self.forms[c].warmup:
                cols.append(f"warmup:{c}")
            if self.forms[c].cliff_age is not None:
                cols.append(f"cliff:{c}")
        cols += [f"driver:{d}" for d in self.drivers[1:]]
        return tuple(cols)

    @property
    def param_names(self) -> tuple[str, ...]:
        """Every fitted number: the intercept, then the design columns."""
        return ("intercept", *self.columns)


def _warmup_indicator(df: pd.DataFrame, lis: FloatArray, k: int) -> FloatArray:
    """1 for a set's first k flying laps after a pit stop.

    The first stint is excluded: by race lap 2 its tyres have already done
    the formation lap and the standing-start lap 1 (which cleaning removes),
    so they are no longer cold.
    """
    after_stop = df["stint"].to_numpy() > 1
    out: FloatArray = ((lis <= k) & after_stop).astype(np.float64)
    return out


def design_matrix(spec: DegSpec, df: pd.DataFrame) -> FloatArray:
    """Build the design matrix (no intercept column) for model-ready laps."""
    lap = df["lap_number"].to_numpy(dtype=np.float64)
    age = df["tyre_age"].to_numpy(dtype=np.float64)
    lis = df["laps_in_stint"].to_numpy(dtype=np.float64)
    comp = df["compound"].to_numpy(dtype=object)
    drv = df["driver_number"].to_numpy()

    cols: list[FloatArray] = [lap] if spec.progress else []
    is_c = {c: (comp == c).astype(np.float64) for c in spec.compounds}
    cols += [is_c[c] for c in spec.compounds[1:]]
    for c in spec.compounds:
        form = spec.forms[c]
        cols.append(is_c[c] * age)
        if form.warmup:
            cols.append(is_c[c] * _warmup_indicator(df, lis, spec.warmup_laps))
        if form.cliff_age is not None:
            cols.append(is_c[c] * np.maximum(0.0, age - form.cliff_age) ** 2)
    cols += [(drv == d).astype(np.float64) for d in spec.drivers[1:]]
    return np.column_stack(cols).astype(np.float64)


def predict(spec: DegSpec, params: FloatArray, df: pd.DataFrame) -> FloatArray:
    """Predicted lap times. `params` is ordered as spec.param_names."""
    out: FloatArray = params[0] + design_matrix(spec, df) @ params[1:]
    return out


def within_stint_shape(spec: DegSpec, params: FloatArray, df: pd.DataFrame) -> FloatArray:
    """The part of the prediction that changes lap to lap inside a stint.

    That is γ·race_lap + f_compound(age): driver, compound offset and
    intercept are constant within a stint. Used by the anchored validation,
    where a stint's level comes from its first laps and only the shape is
    predicted.
    """
    keep = shape_columns(spec)
    out: FloatArray = design_matrix(spec, df)[:, keep] @ params[1:][keep]
    return out


def shape_columns(spec: DegSpec) -> npt.NDArray[np.bool_]:
    """Mask over spec.columns: True for terms that vary within a stint."""
    return np.array(
        [n == "gamma" or n.split(":")[0] in ("beta", "warmup", "cliff") for n in spec.columns],
        dtype=bool,
    )


# ---------------------------------------------------------------------------
# Fitting
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class FitOutcome:
    params: FloatArray
    converged: bool


def fit_params(spec: DegSpec, df: pd.DataFrame, cfg: Settings) -> FitOutcome:
    """Huber fit of the spec on these laps. Returns params in spec.param_names order.

    Columns are scaled to unit spread before fitting (race lap runs to 70,
    a squared cliff term to hundreds, a dummy is 0/1), which keeps the
    optimiser well conditioned; coefficients are scaled back afterwards.
    """
    x = design_matrix(spec, df)
    y = df["lap_time_s"].to_numpy(dtype=np.float64)
    scale = x.std(axis=0)
    scale[scale == 0] = 1.0
    centre = float(np.median(y))
    model = HuberRegressor(
        epsilon=cfg.huber_epsilon, alpha=cfg.huber_alpha, max_iter=cfg.huber_max_iter
    )
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        try:
            model.fit(x / scale, y - centre)
        except ValueError as exc:  # sklearn raises this when lbfgs fails outright
            msg = f"Huber optimiser failed: {exc}"
            raise DegFitError(msg) from exc
    converged = True
    for w in caught:
        if issubclass(w.category, ConvergenceWarning):
            converged = False
        else:  # numerical or library warnings must stay visible
            warnings.warn_explicit(w.message, w.category, w.filename, w.lineno)
    coef = np.asarray(model.coef_, dtype=np.float64) / scale
    params = np.concatenate([[float(model.intercept_) + centre], coef]).astype(np.float64)
    return FitOutcome(params=params, converged=converged)


def identifiable(spec: DegSpec, df: pd.DataFrame, cfg: Settings) -> bool:
    """Can these laps estimate every non-driver term of the spec?

    Requires enough drivers with 2+ stints (what separates gamma from tyre
    age) and a full-rank design for the intercept, gamma, compound offsets
    and curve terms. Driver dummies are left out: a driver missing from a
    resample only blurs that driver's own level, a nuisance parameter.
    Used on every bootstrap resample and CV training fold, so a subset that
    can't tell fuel from tyre wear never produces a draw or a score.
    """
    multi = int(df.groupby("driver_number")["stint_id"].nunique().ge(2).sum())
    if multi < cfg.deg_min_multi_stint_drivers:
        return False
    x = design_matrix(spec, df)
    keep = [i for i, n in enumerate(spec.columns) if not n.startswith("driver:")]
    core = np.column_stack([np.ones(len(df)), x[:, keep]])
    return bool(int(np.linalg.matrix_rank(core)) == core.shape[1])


def cv_mae(spec: DegSpec, df: pd.DataFrame, cfg: Settings) -> float:
    """Held-out mean absolute error with whole driver-stints held out.

    Holding out whole stints (not single laps) matters: a lap's neighbours in
    the same stint would otherwise give away its level, flattering any model.
    A fold whose training laps can't identify the spec (e.g. no laps past a
    cliff onset left) is skipped rather than scored with that term silently
    zeroed; if every fold is skipped the spec scores +inf (never selected).
    """
    groups = df["stint_id"].to_numpy()
    n_splits = min(cfg.deg_cv_folds, len(np.unique(groups)))
    errors: list[FloatArray] = []
    for train, test in GroupKFold(n_splits=n_splits).split(df, groups=groups):
        train_df = df.iloc[train]
        if not identifiable(spec, train_df, cfg):
            continue
        params = fit_params(spec, train_df, cfg).params
        held = df.iloc[test]
        errors.append(np.abs(held["lap_time_s"].to_numpy() - predict(spec, params, held)))
    return float(np.concatenate(errors).mean()) if errors else float("inf")


def _warmup_supported(df: pd.DataFrame, compound: str, cfg: Settings) -> bool:
    """Enough stints show early laps (to measure warm-up) and later laps (to contrast)."""
    sub = df[df["compound"] == compound]
    after_stop = sub["stint"] > 1
    early = sub.loc[
        (sub["laps_in_stint"] <= cfg.deg_warmup_laps) & after_stop, "stint_id"
    ].nunique()
    late = sub.loc[sub["laps_in_stint"] > cfg.deg_warmup_laps, "stint_id"].nunique()
    return cfg.deg_warmup_laps > 0 and min(early, late) >= cfg.warmup_min_stints


def cliff_candidates(df: pd.DataFrame, compound: str, cfg: Settings) -> list[float]:
    """Onset ages a* with enough evidence beyond them to judge a cliff.

    Candidates are quantiles (cliff_age_quantile_lo to _hi) of the compound's
    observed tyre ages; each must leave at least cliff_min_laps clean laps
    from cliff_min_stints different stints past it.
    """
    sub = df[df["compound"] == compound]
    ages = sub["tyre_age"].to_numpy(dtype=np.float64)
    if ages.size == 0:
        return []
    quantiles = np.linspace(
        cfg.cliff_age_quantile_lo, cfg.cliff_age_quantile_hi, cfg.cliff_age_grid_size
    )
    grid = np.unique(np.round(np.quantile(ages, quantiles)))
    out = []
    for a_star in grid:
        beyond = sub[sub["tyre_age"] > a_star]
        if (
            len(beyond) >= cfg.cliff_min_laps
            and beyond["stint_id"].nunique() >= cfg.cliff_min_stints
        ):
            out.append(float(a_star))
    return out


@dataclass(frozen=True)
class SelectionStep:
    """One candidate tried during form selection (kept for the report)."""

    compound: str
    form: str
    cv_mae: float
    accepted: bool


def select_forms(
    spec: DegSpec, df: pd.DataFrame, cfg: Settings
) -> tuple[DegSpec, float, float, tuple[SelectionStep, ...]]:
    """Choose each compound's curve shape by grouped cross-validation.

    Nested and greedy: every compound starts linear; then, compound by
    compound (most laps first):
      - warm-up is tried only if _warmup_supported passes, and kept if it
        cuts held-out MAE by at least deg_min_cv_gain_s and w > 0 (cold tyres
        are slower, never faster);
      - then the cliff candidate a* with the lowest CV MAE (candidates must
        pass the evidence rule in cliff_candidates) is kept if it cuts MAE by
        at least deg_min_cv_gain_s, delta > 0 and the linear phase stays
        non-negative (beta >= 0).
    Returns (spec, cv_mae, cv_mae_all_linear, steps).
    """
    best = spec
    linear_mae = best_mae = cv_mae(best, df, cfg)
    steps: list[SelectionStep] = []
    by_laps = sorted(spec.compounds, key=lambda c: -int((df["compound"] == c).sum()))
    for c in by_laps:
        if _warmup_supported(df, c, cfg):
            trial = best.with_form(c, CompoundForm(warmup=True))
            mae = cv_mae(trial, df, cfg)
            # A warm-up term must be a penalty: fresh rubber can't be faster
            # *because* it is cold, so a negative w is noise, not physics.
            w = fit_params(trial, df, cfg).params[1 + trial.columns.index(f"warmup:{c}")]
            ok = best_mae - mae >= cfg.deg_min_cv_gain_s and w > 0
            steps.append(SelectionStep(c, trial.forms[c].name, mae, ok))
            if ok:
                best, best_mae = trial, mae
        cliff_best: tuple[DegSpec, float] | None = None
        for a_star in cliff_candidates(df, c, cfg):
            trial = best.with_form(c, CompoundForm(best.forms[c].warmup, a_star))
            mae = cv_mae(trial, df, cfg)
            if cliff_best is None or mae < cliff_best[1]:
                cliff_best = (trial, mae)
        if cliff_best is not None:
            trial, mae = cliff_best
            p = fit_params(trial, df, cfg).params
            delta = p[1 + trial.columns.index(f"cliff:{c}")]
            beta = p[1 + trial.columns.index(f"beta:{c}")]
            # A cliff must slow the car (delta > 0) without bending the linear
            # phase downhill (beta >= 0): "faster with age, then a cliff" is a
            # curve fitted to noise (an early fit of 2024 Singapore C5 did that).
            ok = best_mae - mae >= cfg.deg_min_cv_gain_s and delta > 0 and beta >= 0
            steps.append(SelectionStep(c, trial.forms[c].name, mae, ok))
            if ok:
                best, best_mae = trial, mae
    return best, best_mae, linear_mae, tuple(steps)


@dataclass(frozen=True)
class BootstrapResult:
    draws: FloatArray
    not_converged: int
    rejected: int  # resamples redrawn because they couldn't identify the spec


def bootstrap_params(
    spec: DegSpec,
    df: pd.DataFrame,
    cfg: Settings,
    rng: np.random.Generator,
    n_resamples: int,
) -> BootstrapResult:
    """Block bootstrap: resample whole driver-stints with replacement and refit.

    Why stints, not laps: laps in a stint share the driver's pace that day,
    the car's set-up and the tyre's condition, so they are not independent.
    Resampling single laps would pretend there is far more information than
    there is and give intervals that are too narrow.

    Stratified by compound: each compound's stints are resampled among
    themselves, keeping its stint count. An unstratified resample can miss
    every stint of a thin compound; its columns are then all zero and its
    slope silently comes out as 0, a fake "no degradation" draw the
    simulator would sample.

    Each resample must pass `identifiable`: one with too few multi-stint
    drivers lets gamma and the tyre slopes trade off freely, producing wild
    draws far from the fit (2024 Monaco had gamma/beta draws correlated at
    -0.999 before this check). Such resamples are redrawn and counted; if
    more than bootstrap_max_attempts_factor * n_resamples attempts are
    needed, the race is too weakly identified to quote an interval and
    DegFitError is raised.

    The curve forms stay fixed at the full-data choice.
    """
    stint_ids = df["stint_id"].to_numpy()
    rows_of = {s: np.flatnonzero(stint_ids == s) for s in np.unique(stint_ids)}
    stint_compound = df.groupby("stint_id")["compound"].first()
    strata = [stint_compound.index[stint_compound == c].to_numpy() for c in spec.compounds]
    draws = np.empty((n_resamples, len(spec.param_names)), dtype=np.float64)
    not_converged = rejected = 0
    budget = cfg.bootstrap_max_attempts_factor * n_resamples
    i = 0
    while i < n_resamples:
        if i + rejected >= budget:
            msg = (
                f"only {i} of {i + rejected} bootstrap resamples could separate fuel/track "
                "from tyre age (or be fitted at all); too weakly identified for an honest "
                "interval"
            )
            raise DegFitError(msg)
        picked = [s[rng.integers(0, len(s), size=len(s))] for s in strata if len(s)]
        sample = df.iloc[np.concatenate([rows_of[sid] for sid in np.concatenate(picked)])]
        if not identifiable(spec, sample, cfg):
            rejected += 1
            continue
        try:
            outcome = fit_params(spec, sample, cfg)
        except DegFitError:
            # The optimiser failed on this resample: redraw it like an
            # unidentifiable one (same budget), rather than lose the race.
            rejected += 1
            continue
        draws[i] = outcome.params
        not_converged += int(not outcome.converged)
        i += 1
    return BootstrapResult(draws, not_converged, rejected)


def robust_sigma(residuals: FloatArray) -> float:
    """σ from the median absolute deviation (a few outliers can't inflate it)."""
    if residuals.size == 0:
        return float("nan")
    return float(MAD_TO_SIGMA * np.median(np.abs(residuals - np.median(residuals))))


# ---------------------------------------------------------------------------
# Result
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class DegFit:
    """A fitted degradation model for one race, with bootstrap uncertainty."""

    season: int
    round: int
    race_name: str
    spec: DegSpec
    params: FloatArray
    draws: FloatArray
    c_numbers: Mapping[str, int | None]
    n_laps: Mapping[str, int]
    n_stints: Mapping[str, int]
    thin_compounds: tuple[str, ...]
    sigma_by_driver: Mapping[int, float]
    sigma_pooled: float
    cv_mae: float
    cv_mae_linear: float
    selection: tuple[SelectionStep, ...]
    n_multi_stint_drivers: int
    bootstrap_not_converged: int
    model_version: str = MODEL_VERSION
    fit_converged: bool = True
    bootstrap_rejected: int = 0
    # Drivers with too few laps for their own sigma; they use sigma_pooled.
    sigma_fallback_drivers: tuple[int, ...] = ()

    def __post_init__(self) -> None:
        if self.params.shape != (len(self.spec.param_names),):
            msg = "params don't match the spec"
            raise ValueError(msg)
        if self.draws.ndim != 2 or self.draws.shape[1] != len(self.spec.param_names):
            msg = "draws don't match the spec"
            raise ValueError(msg)
        for name in ("c_numbers", "n_laps", "n_stints", "sigma_by_driver"):
            object.__setattr__(self, name, MappingProxyType(dict(getattr(self, name))))
        self.params.setflags(write=False)
        self.draws.setflags(write=False)

    def __getstate__(self) -> dict[str, object]:
        return _plain_state(self.__dict__)

    def __setstate__(self, state: dict[str, object]) -> None:
        _restore_state(
            self,
            state,
            mappings=("c_numbers", "n_laps", "n_stints", "sigma_by_driver"),
            arrays=("params", "draws"),
        )

    def value(self, name: str) -> float:
        return float(self.params[self.spec.param_names.index(name)])

    def get(self, name: str) -> float | None:
        """A parameter's point estimate, or None if this fit doesn't have it."""
        return self.value(name) if name in self.spec.param_names else None

    def draws_of(self, name: str) -> FloatArray:
        out: FloatArray = self.draws[:, self.spec.param_names.index(name)]
        return out

    def interval(self, name: str, level: float) -> tuple[float, float]:
        """Equal-tailed bootstrap percentile interval."""
        tail = (1.0 - level) / 2.0
        lo, hi = np.quantile(self.draws_of(name), [tail, 1.0 - tail])
        return float(lo), float(hi)

    @property
    def gamma(self) -> float:
        return self.value("gamma")

    def beta(self, compound: str) -> float:
        return self.value(f"beta:{compound}")


def deg_curve(
    spec: DegSpec,
    params: FloatArray,
    compound: str,
    ages: Sequence[float] | FloatArray,
    *,
    after_stop: bool = True,
) -> FloatArray:
    """Seconds lost versus a fresh set, at each tyre age, for a new set.

    after_stop=True (default) is a new set fitted at a pit stop: then
    laps_in_stint equals tyre age and the warm-up term applies for ages <= k,
    exactly as in the fit. after_stop=False is the starting set, which the
    model never gives a warm-up term (it is warm after the formation lap and
    lap 1), so the warm-up is left out. Excludes fuel/track (gamma) and the
    compound's fresh-tyre offset: this is the pure tyre effect a strategist
    reasons about.
    """
    a = np.asarray(ages, dtype=np.float64)
    names = spec.param_names
    form = spec.forms[compound]
    out = params[names.index(f"beta:{compound}")] * a
    if form.warmup and after_stop:
        out = out + params[names.index(f"warmup:{compound}")] * (a <= spec.warmup_laps)
    if form.cliff_age is not None:
        delta = params[names.index(f"cliff:{compound}")]
        out = out + delta * np.maximum(0.0, a - form.cliff_age) ** 2
    result: FloatArray = np.asarray(out, dtype=np.float64)
    return result


def sim_warmup(
    laps_in_stint: npt.NDArray[np.int64], stint: npt.NDArray[np.int64], warmup_laps: int
) -> FloatArray:
    """Warm-up indicator as the simulator and pit-loss model apply it.

    1 for a set's first k *flying* laps after a pit stop (1 <= laps_in_stint
    <= k, stint > 1), else 0. The out-lap (laps_in_stint 0) never gets it:
    the fit never saw an out-lap (cleaning removes them), and the out-lap's
    cold-tyre time is already inside the measured pit loss, so adding the
    warm-up there too would count it twice. For every lap the fit did see,
    this equals the fit's own indicator.
    """
    lis = np.asarray(laps_in_stint)
    out: FloatArray = ((lis >= 1) & (lis <= warmup_laps) & (np.asarray(stint) > 1)).astype(
        np.float64
    )
    return out


def normal_lap_time(
    spec: DegSpec,
    params: FloatArray,
    *,
    driver: int,
    lap_number: int,
    compound: str,
    tyre_age: int,
    laps_in_stint: int,
    stint: int,
) -> float:
    """The model's lap time for one car on one lap, with no pit stop in it.

    Same terms as `predict`, but the warm-up follows `sim_warmup`, so the
    out-lap of a stop gets no warm-up. The pit-loss model subtracts this from
    real in-laps and out-laps; the simulator adds the measured loss back on
    top of exactly this lap, so the two stay consistent.
    """
    names = spec.param_names
    t = float(params[0])
    if spec.progress:
        t += float(params[names.index("gamma")]) * lap_number
    if compound != spec.compounds[0]:
        t += float(params[names.index(f"offset:{compound}")])
    if driver != spec.drivers[0]:
        t += float(params[names.index(f"driver:{driver}")])
    form = spec.forms[compound]
    t += float(params[names.index(f"beta:{compound}")]) * tyre_age
    if form.warmup:
        warm = sim_warmup(np.array([laps_in_stint]), np.array([stint]), spec.warmup_laps)[0]
        t += float(params[names.index(f"warmup:{compound}")]) * float(warm)
    if form.cliff_age is not None:
        t += (
            float(params[names.index(f"cliff:{compound}")])
            * max(0.0, tyre_age - form.cliff_age) ** 2
        )
    return t


def fit_race(
    df: pd.DataFrame,
    *,
    season: int,
    round_num: int,
    race_name: str,
    c_numbers: Mapping[str, int | None],
    cfg: Settings,
    rng: np.random.Generator,
) -> DegFit:
    """Select curve forms, fit, bootstrap and summarise one race.

    `df` is the race's model-ready laps (features.stints.model_frame).
    Compounds with fewer than deg_min_laps_per_compound laps or
    deg_min_stints_per_compound stints are dropped from the fit and listed in
    thin_compounds.

    Raises DegFitError when the race can't be fitted honestly: missing
    columns or values, no compound with enough laps and stints, too few
    drivers with 2+ stints to separate gamma from tyre age, a rank-deficient
    design, an optimiser failure, or a bootstrap that can rarely find an
    identifiable resample.
    """
    missing = [c for c in MODEL_COLUMNS if c not in df.columns]
    if missing:
        msg = f"model frame lacks column(s) {missing}"
        raise DegFitError(msg)
    if df[list(MODEL_COLUMNS)].isna().any().any():
        msg = "model frame has missing values; build it with features.stints.model_frame"
        raise DegFitError(msg)
    counts = df.groupby("compound").size()
    stint_counts = df.groupby("compound")["stint_id"].nunique()
    present = [c for c in DRY_ORDER if c in counts.index]
    # Laps alone aren't enough: one driver's 35-lap stint is 35 laps but a
    # single observation of that compound's behaviour.
    compounds = tuple(
        c
        for c in present
        if counts[c] >= cfg.deg_min_laps_per_compound
        and stint_counts[c] >= cfg.deg_min_stints_per_compound
    )
    thin = tuple(c for c in present if c not in compounds)
    if not compounds:
        msg = (
            f"no compound has {cfg.deg_min_laps_per_compound}+ clean laps from "
            f"{cfg.deg_min_stints_per_compound}+ stints"
        )
        raise DegFitError(msg)
    data = df[df["compound"].isin(compounds)].reset_index(drop=True)

    multi = int(data.groupby("driver_number")["stint_id"].nunique().ge(2).sum())
    if multi < cfg.deg_min_multi_stint_drivers:
        msg = (
            f"only {multi} driver(s) have 2+ clean stints; need "
            f"{cfg.deg_min_multi_stint_drivers} to separate fuel/track from tyre age"
        )
        raise DegFitError(msg)

    drivers = tuple(sorted(int(d) for d in data["driver_number"].unique()))
    spec = DegSpec(
        compounds=compounds,
        drivers=drivers,
        forms={c: CompoundForm() for c in compounds},
        warmup_laps=cfg.deg_warmup_laps,
    )
    _check_rank(spec, data)
    spec, best_mae, linear_mae, steps = select_forms(spec, data, cfg)
    _check_rank(spec, data)

    main = fit_params(spec, data, cfg)
    params = main.params
    boot = bootstrap_params(spec, data, cfg, rng, cfg.n_bootstrap)

    residuals = data["lap_time_s"].to_numpy() - predict(spec, params, data)
    pooled_sigma = robust_sigma(residuals)
    # A driver's own noise needs enough laps: the MAD of one lap is exactly 0,
    # which the simulator would read as a perfectly consistent driver.
    by_driver: dict[int, float] = {}
    fallback: list[int] = []
    for d in drivers:
        own = residuals[(data["driver_number"] == d).to_numpy()]
        if own.size >= cfg.sigma_min_laps_per_driver:
            by_driver[d] = robust_sigma(own)
        else:
            by_driver[d] = pooled_sigma
            fallback.append(d)
    return DegFit(
        season=season,
        round=round_num,
        race_name=race_name,
        spec=spec,
        params=params,
        draws=boot.draws,
        c_numbers={c: c_numbers.get(c) for c in compounds},
        n_laps={c: int(counts[c]) for c in present},
        n_stints={c: int(df.loc[df["compound"] == c, "stint_id"].nunique()) for c in present},
        thin_compounds=thin,
        sigma_by_driver=by_driver,
        sigma_pooled=pooled_sigma,
        cv_mae=best_mae,
        cv_mae_linear=linear_mae,
        selection=steps,
        n_multi_stint_drivers=multi,
        bootstrap_not_converged=boot.not_converged,
        fit_converged=main.converged,
        bootstrap_rejected=boot.rejected,
        sigma_fallback_drivers=tuple(fallback),
    )


def _check_rank(spec: DegSpec, df: pd.DataFrame) -> None:
    x = design_matrix(spec, df)
    full = np.column_stack([np.ones(len(df)), x])
    rank = int(np.linalg.matrix_rank(full))
    if rank < full.shape[1]:
        msg = (
            f"design matrix is rank-deficient ({rank} < {full.shape[1]} columns): "
            "the data can't separate every effect"
        )
        raise DegFitError(msg)


# ---------------------------------------------------------------------------
# Physics sanity flags (CLAUDE.md hard rule 10)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class PhysicsFlag:
    """Something in a fit that a race engineer would query (ASCII message for the CLI)."""

    code: str
    message: str


def softness(fit: DegFit, compound: str) -> float:
    """Rank for 'softer than': C-numbers if every fitted compound has one, else labels.

    Never mixes the two scales (C1-C6 vs label index 0-2), which could put a
    soft below a medium.
    """
    known = all(fit.c_numbers.get(c) is not None for c in fit.spec.compounds)
    c = fit.c_numbers.get(compound)
    return float(c) if known and c is not None else float(DRY_ORDER.index(compound))


def physics_flags(fit: DegFit, cfg: Settings) -> tuple[PhysicsFlag, ...]:
    """Flag fits that break physical expectations. Never changes the fit."""
    flags: list[PhysicsFlag] = []
    lo, hi = cfg.gamma_plausible_range
    g = fit.gamma
    if g > 0:
        flags.append(
            PhysicsFlag(
                "gamma_positive",
                f"race-progress slope gamma = {g:+.3f} s/lap: the car got slower as fuel burned",
            )
        )
    if not lo <= g <= hi:
        flags.append(
            PhysicsFlag("gamma_out_of_range", f"gamma = {g:+.3f} s/lap outside [{lo}, {hi}]")
        )
    for c in fit.spec.compounds:
        b = fit.beta(c)
        if b < 0:
            flags.append(
                PhysicsFlag(
                    f"negative_deg:{c}", f"{c} gets faster with age (beta = {b:+.3f} s/lap)"
                )
            )
    ordered = sorted(fit.spec.compounds, key=lambda c: softness(fit, c))
    for harder, softer in zip(ordered, ordered[1:], strict=False):
        if fit.beta(softer) < fit.beta(harder):
            p = float(np.mean(fit.draws_of(f"beta:{softer}") < fit.draws_of(f"beta:{harder}")))
            flags.append(
                PhysicsFlag(
                    f"softer_degrades_slower:{softer}<{harder}",
                    f"{softer} beta = {fit.beta(softer):.3f} below {harder} beta = "
                    f"{fit.beta(harder):.3f} s/lap (bootstrap P = {p:.2f})",
                )
            )
    if not fit.fit_converged:
        flags.append(
            PhysicsFlag(
                "fit_not_converged",
                f"main fit hit huber_max_iter ({cfg.huber_max_iter}); estimates may be off",
            )
        )
    for name in ("gamma", *(f"beta:{c}" for c in fit.spec.compounds)):
        lo, hi = fit.interval(name, cfg.deg_interval_level)
        if not lo <= fit.value(name) <= hi:
            flags.append(
                PhysicsFlag(
                    f"bootstrap_off_centre:{name}",
                    f"{name} = {fit.value(name):+.3f} lies outside its own "
                    f"{round(cfg.deg_interval_level * 100)} % bootstrap interval "
                    f"[{lo:+.3f}, {hi:+.3f}]: weakly identified",
                )
            )
    if math.isnan(fit.sigma_pooled):
        flags.append(PhysicsFlag("sigma_unknown", "residual sigma could not be computed"))
    elif fit.sigma_pooled > cfg.residual_sigma_warn_s:
        flags.append(
            PhysicsFlag(
                "sigma_high",
                f"residual sigma = {fit.sigma_pooled:.2f} s > {cfg.residual_sigma_warn_s}",
            )
        )
    for c in fit.thin_compounds:
        flags.append(
            PhysicsFlag(
                f"thin_data:{c}",
                f"{c}: only {fit.n_laps[c]} clean laps from {fit.n_stints[c]} stint(s) "
                f"(need {cfg.deg_min_laps_per_compound} laps, "
                f"{cfg.deg_min_stints_per_compound} stints), not fitted",
            )
        )
    if fit.sigma_fallback_drivers:
        flags.append(
            PhysicsFlag(
                "sigma_fallback",
                f"{len(fit.sigma_fallback_drivers)} driver(s) with < "
                f"{cfg.sigma_min_laps_per_driver} laps use the race-wide sigma",
            )
        )
    if fit.bootstrap_not_converged:
        flags.append(
            PhysicsFlag(
                "bootstrap_not_converged",
                f"{fit.bootstrap_not_converged} of {len(fit.draws)} bootstrap fits hit max_iter",
            )
        )
    return tuple(flags)
