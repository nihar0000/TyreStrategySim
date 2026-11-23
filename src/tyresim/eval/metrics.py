"""
Error metrics and the anchored-stint protocol used to score degradation models.

The anchored protocol (why it exists): a model can't know a held-out
stint's absolute pace in advance (that depends on the driver's day, the
car's set-up, the track temperature). What a strategist needs from a
degradation model is the *shape*: how much slower lap 15 of the stint is
than lap 3. So every model and baseline is given the same information: the
first few clean laps of the stint set its level, and the model predicts the
rest. A model that predicts the shape better scores a lower error. This
also makes models with and without driver effects directly comparable.
"""

from __future__ import annotations

import math

import numpy as np
import numpy.typing as npt

FloatArray = npt.NDArray[np.float64]


def mae(errors: FloatArray) -> float:
    return float(np.mean(np.abs(errors))) if errors.size else math.nan


def rmse(errors: FloatArray) -> float:
    return float(np.sqrt(np.mean(errors**2))) if errors.size else math.nan


def ols_slope(x: FloatArray, y: FloatArray) -> float:
    """Least-squares slope of y on x; NaN if it isn't defined (< 2 distinct x)."""
    if x.size < 2:
        return math.nan
    dx = x - x.mean()
    sxx = float(dx @ dx)
    if sxx == 0.0:
        return math.nan
    return float(dx @ (y - y.mean()) / sxx)


def anchored_prediction(actual: FloatArray, shape: FloatArray, anchor_laps: int) -> FloatArray:
    """Predict laps after the anchor from the model's within-stint shape.

    `actual` and `shape` are one stint's laps in lap order. The level is
    the mean of (actual - shape) over the first `anchor_laps` laps; the
    prediction for every later lap is level + shape. Returns predictions
    for the laps after the anchor only.
    """
    if actual.shape != shape.shape:
        msg = "actual and shape must have the same length"
        raise ValueError(msg)
    if actual.size <= anchor_laps:
        msg = f"a stint needs more than {anchor_laps} laps to be scored"
        raise ValueError(msg)
    level = float(np.mean(actual[:anchor_laps] - shape[:anchor_laps]))
    out: FloatArray = level + shape[anchor_laps:]
    return out


def coverage(values: FloatArray, lower: FloatArray, upper: FloatArray) -> float:
    """Share of values inside [lower, upper]; NaN if there are none."""
    if values.size == 0:
        return math.nan
    return float(np.mean((values >= lower) & (values <= upper)))
