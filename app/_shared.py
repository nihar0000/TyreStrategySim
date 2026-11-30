"""Shared helpers for the Streamlit pages: settings, cached loaders, selectors, footer.

The app reads only what is committed to the repo (configs/, artifacts/, reports/,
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
# goes on the path. Harmless locally, where `uv sync` already installed it.
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from tyresim.app_data import AppDataError, RaceEntry, available_races  # noqa: E402
from tyresim.config import CONFIG_FILE_ENV_VAR, Settings  # noqa: E402

if TYPE_CHECKING:
    from tyresim.sim.race import RaceModel

# Widget ranges for the Strategy page. These are UI limits, not model
# thresholds: 2,000 simulated races keep a refresh responsive on a small host;
# 10,000 is the CLI default and the benchmarked budget.
N_SIMS_DEFAULT = 2_000
N_SIMS_MAX = 10_000
N_SIMS_STEP = 1_000
SC_MULTIPLIER_MAX = 3.0
SC_MULTIPLIER_STEP = 0.25
# Range of the pit-loss override input. Wider than the 10-40 s physics check
# (pit_loss_min_s / pit_loss_max_s) so a flagged fitted value can still be shown
# and changed; the page warns when the fitted value is outside that check.
PIT_LOSS_INPUT_MIN_S = 5.0
PIT_LOSS_INPUT_MAX_S = 60.0
PIT_LOSS_INPUT_STEP_S = 0.5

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


def _missing(race: RaceEntry, need_deg: bool, need_sim: bool) -> str:
    """Why a race can't be offered on this page ("" if it can)."""
    missing = []
    if (need_deg or need_sim) and not race.has_deg:
        missing.append("no degradation model")
    if need_sim and not race.has_pit:
        missing.append("no pit-loss model")
    return ", ".join(missing)


def pick_race(key: str, *, need_deg: bool = False, need_sim: bool = False) -> RaceEntry | None:
    """Season and race selectors in the sidebar; returns the chosen race.

    Races left out for a missing model are listed under the selectors, so a
    gap in the menu is explained rather than silent.
    """
    try:
        known = races()
    except AppDataError as exc:
        st.error(f"The committed artifacts are unreadable: {exc}. Re-run `tyresim fit`.")
        return None
    if not known:
        st.error("No races in artifacts/race: this deployment has no artifacts. Run `tyresim fit`.")
        return None
    entries = [r for r in known if not _missing(r, need_deg, need_sim)]
    if not entries:
        st.error("No race has the models this page needs. Run `tyresim fit`.")
        return None
    seasons = sorted({r.season for r in entries}, reverse=True)
    season = st.sidebar.selectbox("Season", seasons, key=f"{key}-season")
    options = [r for r in entries if r.season == season]
    left_out = [
        f"{r.label} ({why})"
        for r in known
        if r.season == season and (why := _missing(r, need_deg, need_sim))
    ]
    choice = st.sidebar.selectbox("Race", options, format_func=lambda r: r.label, key=f"{key}-race")
    if left_out:
        st.sidebar.caption("Not available here: " + "; ".join(left_out))
    return choice


def footer() -> None:
    st.divider()
    cfg = settings()
    st.caption(
        f"{DISCLAIMER} Config {os.environ.get(CONFIG_FILE_ENV_VAR)} (hash {cfg.config_hash()})."
    )
