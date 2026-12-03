"""Every Streamlit page runs on the committed artifacts, without errors or network.

Streamlit's AppTest runs a page script in-process (no server, no browser). A
loopback-only socket guard (below) replaces conftest's socket block, so a page
that tried to reach an API would fail here.
"""

from __future__ import annotations

import pytest
from streamlit.testing.v1 import AppTest

from tests.conftest import REPO_ROOT

APP = REPO_ROOT / "app"
TIMEOUT_S = 120

pytestmark = pytest.mark.integration

LOOPBACK = frozenset({"127.0.0.1", "::1", "localhost"})


@pytest.fixture(autouse=True)
def _no_network(monkeypatch: pytest.MonkeyPatch) -> None:
    """Overrides conftest's guard: loopback only.

    Streamlit's in-process runner creates an asyncio event loop, which on
    Windows connects a socket pair over 127.0.0.1. Any other address is
    still refused, so a page calling an API fails the test.
    """
    import socket

    # A proxy on localhost would turn "loopback only" into "anywhere".
    for var in ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "http_proxy", "https_proxy", "all_proxy"):
        monkeypatch.delenv(var, raising=False)
    real_connect = socket.socket.connect

    def _loopback_only(self: socket.socket, address: object) -> None:
        host = address[0] if isinstance(address, tuple) else address
        if host not in LOOPBACK:
            msg = f"Network access is disabled in tests (tried {address!r})."
            raise RuntimeError(msg)
        real_connect(self, address)

    monkeypatch.setattr(socket.socket, "connect", _loopback_only)


def _run(page: str) -> AppTest:
    at = AppTest.from_file(str(APP / page), default_timeout=TIMEOUT_S)
    at.run()
    assert not at.exception, [e.value for e in at.exception]
    assert not at.error, [e.value for e in at.error]
    return at


def test_home_shows_the_headline_numbers() -> None:
    at = _run("Home.py")
    labels = [m.label for m in at.metric]
    assert any("races" in label for label in labels)
    assert any(label == "Median regret" for label in labels)


def test_degradation_page_renders_a_race() -> None:
    at = _run("pages/1_Degradation.py")
    assert at.selectbox(key="deg-season").value is not None
    assert any("Physics checks" in h.value for h in at.subheader)


def test_degradation_page_every_season() -> None:
    at = _run("pages/1_Degradation.py")
    for season in at.selectbox(key="deg-season").options:
        at.selectbox(key="deg-season").set_value(int(season)).run()
        assert not at.exception and not at.error


def test_guard_still_blocks_non_loopback() -> None:
    import socket

    with pytest.raises(RuntimeError, match="Network access is disabled"):
        socket.create_connection(("192.0.2.1", 80), timeout=1)


def _strategy(
    season: int | None = None,
    race_prefix: str | None = None,
    *,
    sc_mult: float | None = None,
    pit: float | None = None,
    sc_mode: str | None = None,
) -> AppTest:
    """The Strategy page with fewer simulated races, optionally another race and overrides."""
    at = AppTest.from_file(str(APP / "pages/2_Strategy_Simulator.py"), default_timeout=TIMEOUT_S)
    at.run()
    assert not at.exception, [e.value for e in at.exception]
    if season is not None:
        at.selectbox(key="sim-season").set_value(season).run()
    if race_prefix is not None:
        race = at.selectbox(key="sim-race")
        hits = [i for i, o in enumerate(race.options) if o.startswith(race_prefix)]
        assert len(hits) == 1, race.options
        race.select_index(hits[0]).run()
        if at.error:  # the race can't be simulated: no form to submit
            return at
    at.slider(key="sim-n-sims").set_value(1000)  # fewer simulated races keeps the test quick
    if sc_mult is not None:
        at.slider(key="sim-sc-mult").set_value(sc_mult)
    if pit is not None:
        at.checkbox(key="sim-use-pit").check()
        at.number_input(key="sim-pit").set_value(pit)
    if sc_mode is not None:
        at.selectbox(key="sim-sc-mode").set_value(sc_mode)
    at.button[0].click().run()
    assert not at.exception, [e.value for e in at.exception]
    return at


def _metric(at: AppTest, label: str) -> str:
    return next(m.value for m in at.metric if m.label == label)


def test_strategy_page_ranks_plans_with_overrides() -> None:
    default = _strategy()
    assert not default.error, [e.value for e in default.error]
    assert default.success and "Recommended:" in default.success[0].value
    at = _strategy(sc_mult=2.0, pit=30.0)
    assert not at.error, [e.value for e in at.error]
    assert len(at.dataframe) >= 1
    assert _metric(at, "Median pit loss") == "30.0 s"
    p_default = float(_metric(default, "P(Safety Car or VSC)").rstrip("%"))
    p_double = float(_metric(at, "P(Safety Car or VSC)").rstrip("%"))
    assert p_double >= p_default


def test_strategy_page_shows_safety_car_reactions() -> None:
    at = _strategy()
    assert not at.error, [e.value for e in at.error]
    assert any(h.value == "React to a Safety Car?" for h in at.subheader)
    reactions = next(d.value for d in at.dataframe if "Reaction rule" in d.value.columns)
    assert len(reactions) >= 1
    assert reactions["Reacts in"].between(0, 1).all()
    assert any("judged on seed" in c.value for c in at.caption)
    assert any(i.value.startswith("Fastest") for i in at.info)  # the verdict line
    # With no Safety Cars at all, no rule can help: every plan keeps its fixed
    # stops, and the table says why instead of an unexplained "no reaction".
    clean = _strategy(sc_mult=0.0)
    rules = next(d.value for d in clean.dataframe if "Reaction rule" in d.value.columns)
    assert rules["Reaction rule"].str.startswith("no reaction: ").all()
    assert (rules["Average saving (s)"] == "+0.00 ± 0.00").all()
    assert any("Safety Car risk is set to 0" in i.value for i in clean.info)


def test_pit_loss_override_reaches_the_ranking() -> None:
    # 2026 R1: a cheap stop makes a two-stop plan win, a dear one a one-stop plan.
    cheap = _strategy(2026, "R1 ", pit=12.0)
    dear = _strategy(2026, "R1 ", pit=45.0)
    assert cheap.dataframe[0].value["Plan"].iloc[0] != dear.dataframe[0].value["Plan"].iloc[0]
    assert cheap.success[0].value != dear.success[0].value


def test_race_without_a_baseline() -> None:
    at = _strategy(2026, "R9 ")
    assert not at.error, [e.value for e in at.error]
    assert any(c.value.startswith("No baseline:") for c in at.caption)
    assert "most common real plan" not in at.success[0].value


def test_race_that_cannot_be_simulated_says_why() -> None:
    at = _strategy(2026, "R13 ")
    assert not at.exception
    assert at.error and at.error[0].value.startswith("This race can't be simulated")


@pytest.mark.parametrize("mode", ["off", "forced", "replay"])
def test_every_safety_car_mode_renders(mode) -> None:
    at = _strategy(sc_mode=mode)
    assert not at.error, [e.value for e in at.error]
    shown = [c.value for c in at.caption] + [i.value for i in at.info]
    assert any("ranking above uses the modelled" in text for text in shown)


def test_degradation_page_without_shipped_laps(monkeypatch, tmp_path) -> None:
    import streamlit as st

    st.cache_data.clear()
    monkeypatch.setattr(
        "tyresim.app_data.features_laps_path", lambda *_a: tmp_path / "missing.parquet"
    )
    at = _run("pages/1_Degradation.py")
    assert any("aren't shipped" in w.value for w in at.warning)
    assert any("Physics checks" in h.value for h in at.subheader)
    st.cache_data.clear()


def test_degradation_page_driver_colours() -> None:
    at = _run("pages/1_Degradation.py")
    at.radio(key="deg-colour").set_value("driver").run()
    assert not at.exception and not at.error


def test_backtest_page_every_season() -> None:
    at = _run("pages/3_Backtest.py")
    for season in at.selectbox(key="bt-season").options:
        at.selectbox(key="bt-season").set_value(int(season)).run()
        assert not at.exception and not at.error


def test_methodology_page_renders_the_docs() -> None:
    at = _run("pages/4_Methodology.py")
    assert at.markdown and len(at.expander) >= 5  # at least five ADRs
