"""F1 tyre strategy simulator: home page."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import streamlit as st  # noqa: E402

from _shared import footer, settings  # noqa: E402
from tyresim.eval.backtest_report import (  # noqa: E402
    ReportError,
    figures,
    load_inputs,
    rate_text,
)

st.set_page_config(page_title="F1 Tyre Strategy Simulator", page_icon="🏁", layout="wide")

st.title("F1 tyre strategy simulator")
st.markdown(
    "How fast does each tyre compound lose pace, and when should a car stop? This app "
    "measures **tyre degradation** per compound from real timing data, separating it from "
    "the fuel burn and track grip that make every lap faster, then **simulates each race "
    "thousands of times** (Safety Cars, slow stops, lap-to-lap noise) to rank pit "
    "strategies with their uncertainty. Every number below comes from a pipeline run "
    "committed with the code."
)

cfg = settings()


def _sec(value: float | None) -> str:
    return "-" if value is None else f"{value:+.1f} s"


st.subheader("Hindsight backtest: the recommendation vs what the top 10 did")
seasons = sorted(
    (int(p.name) for p in (cfg.reports_dir / "backtest").glob("*") if p.name.isdigit()),
    reverse=True,
)
loaded: dict[int, dict] = {}
for season in seasons:
    try:
        loaded[season] = load_inputs(cfg.reports_dir, season)
    except ReportError as exc:
        st.warning(f"{season}: {exc}")

for season, inputs in loaded.items():
    bt = inputs["backtest"]
    s = bt["variants"][bt["default_variant"]]["summary"]
    cols = st.columns(5)
    cols[0].metric(f"{season}: races", s["n_races"])
    cols[1].metric(
        "Median regret",
        _sec(s["regret_model"]["median_s"]),
        help="Simulated race time of a top-10 finisher's real plan minus the recommended "
        "plan's, on the same simulated races; median over drivers, then over races.",
    )
    cols[2].metric(
        "Regret, real SCs",
        _sec(s["regret_replay"]["median_s"]),
        help="The same, with the race's real Safety Cars replayed in every simulated race.",
    )
    cols[3].metric(
        "In pit window",
        rate_text(s["window_hit_drivers"]),
        help="Top-10 drivers whose stops fell inside the model's pit window "
        "for the compound sequence they ran.",
    )
    cols[4].metric("Stop count agrees", rate_text(s["stop_agreement"]))

if not loaded:
    st.warning(
        "No backtest reports in this deployment (reports/backtest/). "
        "Run `tyresim backtest --season <year>`."
    )
else:
    st.caption("A dash means no race of that season could be judged on that measure.")
    latest = max(loaded)
    st.plotly_chart(figures(loaded[latest])[0], width="stretch")

st.markdown(
    """
**Pages**
- **Degradation**: the fitted tyre curve of every race and compound, with its bootstrap
  band over the real clean laps, and how it compares with naive baselines on held-out laps.
- **Strategy Simulator**: rank every legal plan for a race; change the Safety Car risk,
  the pit loss and the seed and see whether the answer survives.
- **Backtest**: per race, the recommendation against the plans the top 10 actually ran.
- **Methodology**: how and why, in plain language.

**Read the results with this in mind:** the model minimises one car's race time with no
traffic. Teams race for position (track position, undercuts, rivals), so a team plan the
model calls slower is not proof the team was wrong.
"""
)
footer()
