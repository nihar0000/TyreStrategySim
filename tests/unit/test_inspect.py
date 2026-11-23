"""Unit tests for the data-inspection report (src/tyresim/data/inspect.py)."""

from __future__ import annotations

from datetime import date
from typing import Any

import pytest

from tests.unit.test_ingest import FakeJolpica, FakeOpenF1, entry, openf1_records
from tyresim.data.ingest import IngestError
from tyresim.data.inspect import inspect_round


def _inspect(round_num: int = 1, sessions: dict[int, Any] | None = None) -> str:
    sessions = sessions if sessions is not None else {1: openf1_records()}
    return inspect_round(
        2024,
        round_num,
        jolpica=FakeJolpica([entry(1)]),  # type: ignore[arg-type]
        openf1=FakeOpenF1(sessions),  # type: ignore[arg-type]
        tolerance_days=1,
    )


def test_report_covers_every_endpoint_and_value_sets() -> None:
    text = _inspect()
    for endpoint in ("laps", "stints", "pit", "intervals", "race_control", "weather"):
        assert f"`/{endpoint}`" in text
    assert "`SOFT`" in text
    assert "`HARD`" in text
    assert "+1 LAP" in text
    assert "SESSION STARTED" in text


def test_empty_endpoint_is_reported() -> None:
    records = openf1_records()
    records["pit"] = []
    assert "_No rows returned._" in _inspect(sessions={1: records})


def test_unknown_round_raises() -> None:
    with pytest.raises(ValueError, match="not in the 2024 schedule"):
        _inspect(round_num=7)


def test_no_session_raises() -> None:
    with pytest.raises(IngestError, match="no OpenF1 race session"):
        _inspect(sessions={9: openf1_records()})


def test_entry_helper_dates() -> None:
    assert entry(3).race_date == date(2024, 3, 3)
