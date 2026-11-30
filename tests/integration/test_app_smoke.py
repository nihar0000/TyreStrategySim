"""Every Streamlit page runs on the committed artifacts, without errors or network.

Streamlit's AppTest runs a page script in-process (no server, no browser). The
autouse fixtures in conftest.py still block sockets, so a page that tried to
reach an API would fail here.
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
    assert any(label == "Median regret, top 10" for label in labels)


def test_degradation_page_renders_a_race() -> None:
    at = _run("pages/1_Degradation.py")
    assert at.selectbox(key="deg-season").value is not None
    assert any("Physics checks" in h.value for h in at.subheader)


def test_degradation_page_every_season() -> None:
    at = _run("pages/1_Degradation.py")
    for season in at.selectbox(key="deg-season").options:
        at.selectbox(key="deg-season").set_value(int(season)).run()
        assert not at.exception and not at.error


def test_strategy_page_ranks_plans() -> None:
    at = AppTest.from_file(str(APP / "pages/2_Strategy_Simulator.py"), default_timeout=TIMEOUT_S)
    at.run()
    assert not at.exception, [e.value for e in at.exception]
    at.slider[0].set_value(1000)  # fewer simulated races keeps the test quick
    at.slider[1].set_value(2.0)  # Safety Car risk doubled
    at.checkbox[0].check()
    at.number_input[0].set_value(30.0)
    at.button[0].click().run()
    assert not at.exception, [e.value for e in at.exception]
    assert not at.error, [e.value for e in at.error]
    assert at.success and "Recommended:" in at.success[0].value
    assert len(at.dataframe) >= 1
    assert any("30.0 s" in m.value for m in at.metric)


def test_backtest_page_every_season() -> None:
    at = _run("pages/3_Backtest.py")
    for season in at.selectbox(key="bt-season").options:
        at.selectbox(key="bt-season").set_value(int(season)).run()
        assert not at.exception and not at.error


def test_methodology_page_renders_the_docs() -> None:
    at = _run("pages/4_Methodology.py")
    assert at.markdown and len(at.expander) >= 5  # at least five ADRs
