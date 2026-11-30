"""Degradation: the fitted tyre curve per race and compound, over the real clean laps."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402

from _shared import footer, pick_race, settings  # noqa: E402
from tyresim.app_data import (  # noqa: E402
    AppDataError,
    DegView,
    deg_comparison_rows,
    deg_skipped,
    load_deg,
)
from tyresim.viz.plots import deg_curve_figure  # noqa: E402

st.set_page_config(page_title="Degradation", page_icon="🏁", layout="wide")
st.title("Tyre degradation")
st.markdown(
    "Each point is one clean lap with everything except the tyre removed: the car's base "
    "pace, the driver, and the **race-progress effect** (fuel burning off and rubber going "
    "down make every lap faster). What is left is how much time the set has lost with age. "
    "The line is the fitted curve for a new set, and the band is the spread of 200 bootstrap "
    "refits that resample whole stints."
)

cfg = settings()


@st.cache_data(max_entries=16)
def _deg(season: int, round_num: int) -> DegView:
    return load_deg(cfg, season, round_num)


race = pick_race("deg", need_deg=True)
if race is not None:
    try:
        view = _deg(race.season, race.round)
    except AppDataError as exc:
        st.error(str(exc))
        st.stop()
    fit, summary = view.fit, view.summary or {}
    compounds = list(fit.spec.compounds)
    shown = st.sidebar.multiselect("Compounds", compounds, default=compounds, key="deg-compounds")

    if view.laps is None:
        st.warning(
            "The clean laps for this race aren't shipped (data/features is missing), so only "
            "the fitted parameters are shown."
        )
    else:
        fig = deg_curve_figure(fit, view.laps, cfg.deg_interval_level)
        for trace in fig.data:
            if not any(trace.name.startswith(c.title()) for c in shown):
                trace.visible = "legendonly"
        st.plotly_chart(fig, width="stretch")

    gamma = summary.get("gamma") or {}
    if gamma:
        st.markdown(
            f"**Race-progress effect** gamma = {gamma['estimate']:+.3f} s/lap "
            f"(bootstrap {cfg.deg_interval_level:.0%} interval {gamma['lo']:+.3f} to "
            f"{gamma['hi']:+.3f}): negative means the car gets faster every lap as fuel burns "
            "off and the track rubbers in."
        )

    rows = []
    for c, info in (summary.get("compounds") or {}).items():
        if c not in shown:
            continue
        rows.append(
            {
                "Compound": c.title(),
                "C-number": f"C{info['c_number']}" if info.get("c_number") else "-",
                "Curve form": info["form"],
                "Slope (s/lap)": info["beta"],
                f"{cfg.deg_interval_level:.0%} low": info["beta_lo"],
                f"{cfg.deg_interval_level:.0%} high": info["beta_hi"],
                "Season-pooled slope": info.get("pooled_beta"),
                "Stints": info["stints"],
                "Laps": info["laps"],
            }
        )
    if rows:
        st.subheader("Fitted parameters")
        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
        st.caption(
            "Slope: seconds lost per lap of tyre age in the linear phase. The season-pooled "
            "slope shrinks this race towards the season's average for the same C-number, "
            "weighted by how precise each is; the simulator uses the pooled value."
        )

    flags = summary.get("flags") or []
    thin = summary.get("thin_compounds") or []
    st.subheader("Physics checks")
    if flags:
        for f in flags:
            st.warning(f"**{f['code']}**: {f['message']}")
    else:
        st.success("No physics flags for this race.")
    if thin:
        st.info(
            f"Not modelled (too few clean laps): {', '.join(thin)}. Thin data usually means "
            "teams judged that compound uncompetitive here."
        )
    if summary:
        st.caption(
            f"{summary['model_ready_laps']} clean laps, {summary['multi_stint_drivers']} drivers "
            "with more than one stint (what separates tyre age from race progress)."
        )

    st.subheader("Held-out accuracy vs baselines")
    comp = deg_comparison_rows(view.validation)
    if comp:
        st.dataframe(
            pd.DataFrame(comp, columns=["Model", "MAE (s)", "Stint slope error (s/lap)"]),
            hide_index=True,
            width="stretch",
        )
        st.caption(
            "Each held-out driver-stint is predicted by models refitted without it (grouped "
            "K-fold within the race): the stint's first few laps set its level, the model "
            "predicts the rest. Lower is better; a baseline that wins is reported as is."
        )
    else:
        st.info("No held-out validation for this race.")

    skipped = deg_skipped(cfg, race.season)
    if skipped:
        with st.expander(f"{race.season} races without a degradation model ({len(skipped)})"):
            st.dataframe(
                pd.DataFrame(skipped, columns=["Race", "Why"]), hide_index=True, width="stretch"
            )
footer()
