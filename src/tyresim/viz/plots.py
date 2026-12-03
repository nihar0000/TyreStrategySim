"""
Plotly figures shared by the reports and (Phase 5) the Streamlit app.

Compound colours follow the familiar sidewall convention (soft red, medium
yellow, hard white/grey), defined here as our own constants.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np
import plotly.graph_objects as go
from plotly.colors import qualitative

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


# Qualitative palette for colouring laps by car (26 distinct colours, a full grid).
DRIVER_COLOURS: tuple[str, ...] = tuple(qualitative.Alphabet)


def deg_curve_figure(
    fit: DegFit, df: pd.DataFrame, level: float = 0.8, *, colour_by_driver: bool = False
) -> go.Figure:
    """Fitted degradation curve per compound, bootstrap band, clean laps.

    Laps are coloured by compound, or by car (colour_by_driver), which shows
    whether one driver's laps sit apart from the curve; the curves and bands
    always keep the compound colours.
    """
    fig = go.Figure()
    data = df[df["compound"].isin(fit.spec.compounds)]
    effect = tyre_effect(fit, data)
    # One colour per car of this race (a grid is at most 22-24 cars, the palette has 26).
    car_colour = {
        int(d): DRIVER_COLOURS[i % len(DRIVER_COLOURS)]
        for i, d in enumerate(sorted(data["driver_number"].unique()))
    }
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
        cars = sub["driver_number"].to_numpy(dtype=np.int16)
        point_colour: Any = [car_colour[int(d)] for d in cars] if colour_by_driver else colour
        fig.add_trace(
            go.Scatter(
                x=sub["tyre_age"].to_numpy(dtype=np.int16),
                y=effect[rows].astype(np.float32),
                mode="markers",
                marker={"size": 5, "opacity": 0.35, "color": point_colour},
                name=f"{label} laps",
                customdata=cars,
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


# ---------------------------------------------------------------------------
# Backtest figures (built from the rows of reports/backtest/<season>/backtest.json)
# ---------------------------------------------------------------------------

# Two neutral series colours (not compound colours): the SC scoring modes.
MODE_COLOURS: dict[str, str] = {"model": "#1f77b4", "replay": "#ff7f0e"}


def regret_figure(races: list[dict[str, Any]], title: str) -> go.Figure:
    """Median top-10 regret per race, modelled vs replayed Safety Cars."""
    fig = go.Figure()
    names = [f"R{r['round']:02d}" for r in races]
    for mode, label in (("model", "modelled Safety Cars"), ("replay", "real Safety Cars")):
        fig.add_bar(
            x=names,
            y=[r["median_regret_s"][mode] for r in races],
            name=label,
            marker_color=MODE_COLOURS[mode],
            hovertext=[r["race_name"] for r in races],
        )
    fig.update_layout(
        title=title,
        barmode="group",
        yaxis_title="Median regret of the top 10 (s): real plan - recommended",
        template="plotly_white",
        legend={"orientation": "h", "y": -0.2},
    )
    return fig


def windows_figure(races: list[dict[str, Any]], title: str) -> go.Figure:
    """The recommended plan's pit windows (bars) against the top 10's real stop laps (dots).

    The bars are the recommended sequence's windows only; the timing metric
    judges each driver against the window of the sequence they ran, so a
    driver on another sequence can sit outside a bar and still be on time.
    """
    fig = go.Figure()
    names = [f"R{r['round']:02d}" for r in races]
    for stop in (1, 2, 3):
        rows = [
            (n, w) for n, r in zip(names, races, strict=True) for w in r["windows"] if w[0] == stop
        ]
        if not rows:
            continue
        fig.add_bar(
            x=[n for n, _ in rows],
            y=[w[2] - w[1] + 1 for _, w in rows],
            base=[w[1] - 0.5 for _, w in rows],
            name=f"recommended window, stop {stop}",
            opacity=0.35,
        )
    xs, ys, text = [], [], []
    for n, r in zip(names, races, strict=True):
        for p in r["top"]:
            if p["plan"] is None:
                continue
            laps = [int(x) for x in p["plan"].split("-")[1::2]]
            xs += [n] * len(laps)
            ys += laps
            text += [f"P{p['position']} car {p['driver']}: {p['plan']}"] * len(laps)
    fig.add_scatter(
        x=xs,
        y=ys,
        mode="markers",
        name="top-10 real stops",
        text=text,
        marker={"color": "black", "size": 6},
    )
    fig.update_layout(
        title=title,
        barmode="overlay",
        yaxis_title="Lap",
        template="plotly_white",
        legend={"orientation": "h", "y": -0.2},
    )
    return fig


def stops_figure(races: list[dict[str, Any]], title: str) -> go.Figure:
    """Recommended stop count against the top 10's stop counts, as a count matrix."""
    counts = np.zeros((4, 4), dtype=np.int64)  # [recommended, real] for 0..3 stops
    for r in races:
        for p in r["top"]:
            counts[min(r["recommended_stops"], 3), min(p["stops"], 3)] += 1
        for p in r["unscored"]:
            counts[min(r["recommended_stops"], 3), min(p["stops"], 3)] += 1
    labels = ["0", "1", "2", "3+"]
    # Real 0-stop plans (a red-flag tyre change) are shown, not dropped; the
    # optimiser never recommends 0 stops in a dry race, so that row is left out.
    fig = go.Figure(
        go.Heatmap(z=counts[1:, :], x=labels, y=labels[1:], colorscale="Blues", texttemplate="%{z}")
    )
    fig.update_layout(
        title=title,
        xaxis_title="Stops by a top-10 finisher",
        yaxis_title="Recommended stops",
        template="plotly_white",
    )
    return fig


# ---------------------------------------------------------------------------
# Strategy simulator figures (the Streamlit Strategy page)
# ---------------------------------------------------------------------------

# Neutral series colour for the baseline (the most common real plan).
BASELINE_COLOUR = "#555555"


def distribution_figure(
    times: np.ndarray, labels: list[str], baseline: str | None, *, paired: bool = False
) -> go.Figure:
    """Simulated race-time distribution of each plan, as box plots.

    times: (n_plans, n_sims), the same simulated races for every plan (CRN).
    paired=False: each plan's race time relative to the best median, so the
    axis reads "seconds slower" rather than a two-hour total. Safety Cars
    move every plan together, so these boxes are wide and overlap.
    paired=True: race by race, each plan minus the first plan (the caller
    passes the recommended plan first):
    the shared Safety Car swing cancels and what is left is the difference
    the choice of plan makes, which is what a strategist compares.
    """
    if paired:
        values = times - times[0][None, :]
        title = f"Race-by-race gap to {labels[0]} (same simulated races)"
        axis = f"Seconds slower than {labels[0]} in the same race (whiskers: full range)"
    else:
        values = times - float(np.median(times, axis=1).min())
        title = "Simulated race time, relative to the best median"
        axis = "Seconds slower than the best plan's median (whiskers: full range)"
    fig = go.Figure()
    for row, label in zip(values, labels, strict=True):
        is_base = label == baseline
        fig.add_trace(
            go.Box(
                x=row.astype(np.float32),
                name=f"{label} (baseline)" if is_base else label,
                boxpoints=False,
                marker_color=BASELINE_COLOUR if is_base else None,
            )
        )
    fig.update_layout(
        title=title,
        xaxis_title=axis,
        template="plotly_white",
        showlegend=False,
    )
    fig.update_yaxes(autorange="reversed")
    return fig


def cumulative_gap_figure(gaps: dict[str, np.ndarray], reference: str) -> go.Figure:
    """Expected cumulative time of each plan minus the reference plan, lap by lap."""
    fig = go.Figure()
    for label, gap in gaps.items():
        laps = np.arange(1, gap.size + 1, dtype=np.int16)
        fig.add_scatter(x=laps, y=gap.astype(np.float32), mode="lines", name=label)
    fig.add_hline(y=0.0, line={"color": BASELINE_COLOUR, "dash": "dash"})
    fig.update_layout(
        title=f"Expected gap to {reference}, lap by lap (no Safety Car, no traffic)",
        xaxis_title="Lap",
        yaxis_title=f"Cumulative time vs {reference} (s, negative = ahead)",
        template="plotly_white",
        legend={"orientation": "h", "y": -0.2},
    )
    return fig


def pit_window_figure(
    plans: list[tuple[str, list[tuple[str, int]], list[tuple[int, int, int]]]], n_laps: int
) -> go.Figure:
    """Each plan's stints in compound colours, with each stop's pit window shaded.

    plans: (label, [(compound, stint laps), ...], [(stop, first lap, last lap), ...]).
    A window is the range of in-laps for that stop within the configured
    tolerance of the sequence's best expected time: teams plan a window, not a lap.
    """
    fig = go.Figure()
    seen: set[str] = set()
    for label, stints, windows in plans:
        start = 0
        for compound, length in stints:
            fig.add_bar(
                y=[label],
                x=[length],
                base=[start],
                orientation="h",
                marker_color=COMPOUND_COLOURS.get(compound, "#1f77b4"),
                marker_line={"color": "white", "width": 1},
                name=compound.title(),
                legendgroup=compound,
                showlegend=compound not in seen,
                hovertemplate=(
                    f"{compound.title()}: laps {start + 1}-{start + length}<extra></extra>"
                ),
            )
            seen.add(compound)
            start += length
        for stop, first, last in windows:
            fig.add_scatter(
                y=[label, label],
                x=[first - 0.5, last + 0.5],
                mode="lines",
                line={"color": "black", "width": 6},
                opacity=0.45,
                name="pit window",
                legendgroup="window",
                showlegend="window" not in seen,
                hovertemplate=f"stop {stop}: in-lap {first}-{last}<extra></extra>",
            )
            seen.add("window")
    fig.update_layout(
        title="Plans and pit windows (dark band: in-laps within tolerance of the best)",
        barmode="overlay",
        xaxis={"title": "Lap", "range": [0, n_laps]},
        template="plotly_white",
        legend={"orientation": "h", "y": -0.2},
    )
    fig.update_yaxes(autorange="reversed")
    return fig


def sc_sensitivity_figure(rows: list[tuple[str, float, float, float]]) -> go.Figure:
    """Mean race time per plan with Safety Cars off, modelled and one forced.

    rows: (label, mean with no SC, mean with modelled SC, mean with one SC forced),
    absolute mean race times; each column is plotted relative to its own best plan.
    """
    fig = go.Figure()
    labels = [r[0] for r in rows]
    columns = {
        "No Safety Car": [r[1] for r in rows],
        "Modelled risk": [r[2] for r in rows],
        "One Safety Car forced": [r[3] for r in rows],
    }
    for name, values in columns.items():
        best = min(values)
        fig.add_bar(x=labels, y=[v - best for v in values], name=name)
    fig.update_layout(
        title="Safety Car sensitivity: seconds behind the best plan in each scenario",
        barmode="group",
        yaxis_title="Mean time behind the best plan (s)",
        template="plotly_white",
        legend={"orientation": "h", "y": -0.2},
    )
    return fig


def policy_gain_figure(rows: list[tuple[str, float, float | None, float]]) -> go.Figure:
    """What a "box under the Safety Car" rule buys each plan (Phase 6).

    rows: (plan label, mean saving per race, mean saving in the races where
    the rule fired or None, share of races where it fired). Two bars per
    plan, because the average over all races is small (most races have no
    Safety Car in the window) even when a reaction is worth seconds.
    """
    labels = [r[0] for r in rows]
    fig = go.Figure()
    fig.add_bar(x=labels, y=[r[1] for r in rows], name="Average saving per race")
    fig.add_bar(
        x=labels,
        # None leaves a gap: "never reacts" must not look like "reacts and saves 0 s".
        y=[r[2] for r in rows],
        name="Saving in races where it reacts",
        text=["no rule" if r[2] is None else f"reacts in {r[3]:.0%}" for r in rows],
        textposition="outside",
    )
    fig.update_layout(
        title="Boxing under a Safety Car: seconds saved vs the fixed plan",
        barmode="group",
        yaxis_title="Seconds saved (positive = faster)",
        template="plotly_white",
        legend={"orientation": "h", "y": -0.2},
    )
    return fig
