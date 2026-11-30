"""Backtest: per race, the recommendation against what the top 10 actually did."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402

from _shared import footer, settings  # noqa: E402
from tyresim.eval.backtest_report import (  # noqa: E402
    CAVEATS,
    VARIANT_NOTE,
    ReportError,
    figures,
    headline_rows,
    load_inputs,
    race_rows,
    skipped_rows,
    variant_rows,
)

st.set_page_config(page_title="Backtest", page_icon="🏁", layout="wide")
st.title("Hindsight backtest")
st.markdown(
    "For every dry race the simulator can model (an official result and enough green-flag "
    "stops to measure pit loss; the others are listed below), the optimiser's recommendation "
    "is compared "
    "with the plans the **top 10 finishers** actually ran: did they stop inside the model's "
    "pit window, and how much slower (in simulated race time) was their plan than the "
    "recommendation? That difference is the **regret**."
)

cfg = settings()
seasons = sorted(
    (int(p.name) for p in (cfg.reports_dir / "backtest").glob("*") if p.name.isdigit()),
    reverse=True,
)
if not seasons:
    st.error("No backtest reports. Run `tyresim backtest --season <year>`.")
    footer()
    st.stop()
season = st.sidebar.selectbox("Season", seasons, key="bt-season")
try:
    inputs = load_inputs(cfg.reports_dir, season)
except ReportError as exc:
    st.error(str(exc))
    footer()
    st.stop()

bt = inputs["backtest"]
default = bt["variants"][bt["default_variant"]]
st.subheader(f"{season} headline")
st.dataframe(
    pd.DataFrame(headline_rows(default["summary"]), columns=["Measure", "Value"]),
    hide_index=True,
    width="stretch",
)

regret, regret_other, windows, stops = figures(inputs)
st.plotly_chart(regret, width="stretch")
st.plotly_chart(windows, width="stretch")
st.plotly_chart(stops, width="stretch")

st.subheader("Per race")
head, rows = race_rows(default["races"])
st.dataframe(pd.DataFrame(rows, columns=head), hide_index=True, width="stretch")

skipped = skipped_rows(inputs)
if skipped:
    with st.expander(f"Races not backtested ({len(skipped)})"):
        st.dataframe(
            pd.DataFrame(skipped, columns=["Race", "Why"]), hide_index=True, width="stretch"
        )

with st.expander("Soft-bias fix on vs off (ADR 0010)"):
    st.markdown(VARIANT_NOTE)
    head, rows = variant_rows(bt["variants"])
    st.dataframe(pd.DataFrame(rows, columns=head), hide_index=True, width="stretch")
    st.plotly_chart(regret_other, width="stretch")

st.subheader("How to read this")
for caveat in CAVEATS:
    st.markdown(f"- {caveat}")
st.caption(
    f"Seed {bt['seed']}, {bt['n_sims']:,} simulated races per race, config {bt['config_hash']}."
)
footer()
