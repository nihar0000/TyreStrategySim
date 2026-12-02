"""
Plotly figures shared by the reports and (Phase 5) the Streamlit app.

Compound colours follow the familiar sidewall convention (soft red, medium
yellow, hard white/grey), defined here as our own constants.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import plotly.graph_objects as go

from tyresim.models.degradation import DegFit, deg_curve, design_matrix, predict

if TYPE_CHECKING:
    import pandas as pd

COMPOUND_COLOURS: dict[str, str] = {
    "SOFT": "#d62728",
    "MEDIUM": "#e6b800",
    "HARD": "#9a9a9a",
}


def tyre_effect(fit: DegFit, df: pd.DataFrame) -> np.ndarray:
    """Each lap with everything but the tyre removed.

    lap time minus (intercept + driver + compound offset + gamma * race lap),
    i.e. the measured degradation f(age) plus noise. The fitted curve (drawn
    for a new set fitted at a pit stop) should pass through these points,
    which makes the plot an honest check of the fit. Exception: at warm-up
    ages, laps of the starting set or of used sets carry no warm-up penalty,
    so for compounds with a warm-up form they sit below the curve's step.
    """
    names = fit.spec.param_names
    tyre_terms = [
        i for i, n in enumerate(names[1:]) if n.split(":")[0] in ("beta", "warmup", "cliff")
    ]
    x = design_matrix(fit.spec, df)
    tyre = x[:, tyre_terms] @ fit.params[1:][tyre_terms]
    return df["lap_time_s"].to_numpy() - predict(fit.spec, fit.params, df) + tyre


def deg_curve_figure(fit: DegFit, df: pd.DataFrame, level: float = 0.8) -> go.Figure:
    """Fitted degradation curve per compound, bootstrap band, clean laps by driver."""
    fig = go.Figure()
    data = df[df["compound"].isin(fit.spec.compounds)]
    effect = tyre_effect(fit, data)
    tail = (1.0 - level) / 2.0
    for compound in fit.spec.compounds:
        colour = COMPOUND_COLOURS.get(compound, "#1f77b4")
        rows = (data["compound"] == compound).to_numpy()
        sub = data[rows]
        cn = fit.c_numbers.get(compound)
        label = f"{compound.title()} (C{cn})" if cn is not None else compound.title()
        # Compact encodings (int16 ages and car numbers, float32 seconds) keep a
        # season's page a few hundred KB: float64 plus a "car N" string per
        # point doubled it, with no visible difference at plotting precision.
        fig.add_trace(
            go.Scatter(
                x=sub["tyre_age"].to_numpy(dtype=np.int16),
                y=effect[rows].astype(np.float32),
                mode="markers",
                marker={"size": 5, "opacity": 0.35, "color": colour},
                name=f"{label} laps",
                customdata=sub["driver_number"].to_numpy(dtype=np.int16),
                hovertemplate="age %{x}: %{y:.2f} s (car %{customdata})<extra></extra>",
            )
        )
        ages = np.arange(1, int(sub["tyre_age"].max()) + 1, dtype=np.float64)
        curves = np.array([deg_curve(fit.spec, d, compound, ages) for d in fit.draws])
        lo, hi = np.quantile(curves, [tail, 1 - tail], axis=0)
        fig.add_trace(
            go.Scatter(
                x=np.concatenate([ages, ages[::-1]]).astype(np.float32),
                y=np.concatenate([hi, lo[::-1]]).astype(np.float32),
                fill="toself",
                fillcolor=colour,
                opacity=0.2,
                line={"width": 0},
                hoverinfo="skip",
                name=f"{label} {round(level * 100)} % band",
            )
        )
        fig.add_trace(
            go.Scatter(
                x=ages.astype(np.float32),
                y=deg_curve(fit.spec, fit.params, compound, ages).astype(np.float32),
                mode="lines",
                line={"color": colour, "width": 3},
                name=f"{label}: {fit.spec.forms[compound].name}, {fit.beta(compound):.3f} s/lap",
            )
        )
    fig.update_layout(
        title=f"{fit.season} {fit.race_name}: tyre degradation "
        f"(fuel/track removed, gamma = {fit.gamma:+.3f} s/lap)",
        xaxis_title="Tyre age (laps on the set)",
        yaxis_title="Seconds lost vs a fresh set",
        template="plotly_white",
        legend={"orientation": "h", "y": -0.2},
    )
    return fig


def figures_html(figures: list[go.Figure], title: str) -> str:
    """Several figures in one self-contained page (Plotly JS from its CDN).

    Fixed div ids (Plotly would pick random ones) keep the page byte-identical
    across re-runs, like every other report file.
    """
    parts = [
        fig.to_html(
            full_html=False,
            include_plotlyjs="cdn" if i == 0 else False,
            div_id=f"figure-{i}",
        )
        for i, fig in enumerate(figures)
    ]
    body = "\n".join(f"<section>{p}</section>" for p in parts)
    return (
        "<!doctype html>\n<html><head><meta charset='utf-8'>"
        f"<title>{title}</title></head><body><h1>{title}</h1>\n{body}\n</body></html>\n"
    )
