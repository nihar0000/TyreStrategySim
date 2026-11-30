"""Shared helpers for the Streamlit pages: settings, cached loaders, selectors, footer.

The app reads only what is committed to the repo (artifacts/, reports/,
data/features/, docs/) and never calls an API.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import TYPE_CHECKING

import streamlit as st

REPO_ROOT = Path(__file__).resolve().parent.parent

# Streamlit Community Cloud installs app/requirements.txt (the locked
# third-party dependencies) but not this package itself, so the source tree
# goes on the path. Locally, `uv sync` has installed it and this is a no-op.
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from tyresim.app_data import RaceEntry, available_races  # noqa: E402
from tyresim.config import CONFIG_FILE_ENV_VAR, Settings  # noqa: E402

if TYPE_CHECKING:
    from tyresim.sim.race import RaceModel

# Widget ranges for the Strategy page. These are UI limits, not model
# thresholds: 2,000 simulated races keep a page refresh to a few seconds on
# a one-CPU host; 10,000 is the CLI default and the benchmarked budget.
N_SIMS_DEFAULT = 2_000
N_SIMS_MAX = 10_000
N_SIMS_STEP = 1_000
SC_MULTIPLIER_MAX = 3.0

DISCLAIMER = (
    "Unofficial data (OpenF1, Jolpica), for non-commercial use. Not affiliated with "
    "Formula 1, the FIA, Pirelli or any team."
)


@st.cache_resource
def settings() -> Settings:
    """The pipeline's settings with every path anchored at the repo, whatever the cwd."""
    os.environ.setdefault(CONFIG_FILE_ENV_VAR, str(REPO_ROOT / "configs" / "default.yaml"))
    return Settings().with_overrides(
        data_dir=REPO_ROOT / "data",
        artifacts_dir=REPO_ROOT / "artifacts",
        reports_dir=REPO_ROOT / "reports",
    )


@st.cache_data
def races() -> list[RaceEntry]:
    return available_races(settings().artifacts_dir)


@st.cache_resource(max_entries=8)
def race_model(season: int, round_num: int) -> RaceModel:
    from tyresim.sim.race import load_race_model

    return load_race_model(season, str(round_num), settings())


def pick_race(key: str, *, need_deg: bool = False, need_sim: bool = False) -> RaceEntry | None:
    """Season and race selectors in the sidebar; returns the chosen race."""
    entries = [r for r in races() if (not need_deg or r.has_deg) and (not need_sim or r.simulable)]
    if not entries:
        st.error("No races in the committed artifacts. Run `tyresim fit` first.")
        return None
    seasons = sorted({r.season for r in entries}, reverse=True)
    season = st.sidebar.selectbox("Season", seasons, key=f"{key}-season")
    options = [r for r in entries if r.season == season]
    return st.sidebar.selectbox("Race", options, format_func=lambda r: r.label, key=f"{key}-race")


def footer() -> None:
    st.divider()
    st.caption(DISCLAIMER)
