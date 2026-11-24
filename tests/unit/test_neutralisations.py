"""Typed Safety Car / VSC / red-flag periods (data/clean.py neutralisations).

The Safety Car model and the pit-loss classification read these. They must
cover exactly the windows cleaning rule 3 removes, and give each one the
right kind, including the 2026 "VSC DEPLOYED" wording and escalations.
"""

from __future__ import annotations

from dataclasses import replace

import pandas as pd
import pytest

from tests.conftest import FIXTURE_DIR
from tests.synthetic import RaceSpec, build, lap_end, lap_start, rc
from tyresim.data.clean import (
    NEUTRAL_RED,
    NEUTRAL_SC,
    NEUTRAL_VSC,
    Neutralisation,
    lap_neutral_kind,
    neutralisations,
)


def _periods(spec: RaceSpec) -> list[Neutralisation]:
    data = build(spec)
    return neutralisations(data.laps, data.race_control, restart_link_laps=6)


def _t(spec: RaceSpec, lap: int, s: float = 5.0) -> pd.Timestamp:
    return lap_start(spec, 1, lap) + pd.Timedelta(s, unit="s")


class TestKinds:
    @pytest.mark.parametrize(
        ("deployed", "ending", "kind"),
        [
            ("SAFETY CAR DEPLOYED", "SAFETY CAR IN THIS LAP", NEUTRAL_SC),
            ("VIRTUAL SAFETY CAR DEPLOYED", "VIRTUAL SAFETY CAR ENDING", NEUTRAL_VSC),
            # 2026 wording (observed in every 2026 race with a VSC).
            ("VSC DEPLOYED", "VSC ENDING", NEUTRAL_VSC),
        ],
    )
    def test_kind_and_laps_from_race_control(self, deployed: str, ending: str, kind: str) -> None:
        spec = RaceSpec()
        spec = replace(
            spec,
            race_control=[
                rc(_t(spec, 7), "SafetyCar", deployed, lap=7),
                rc(_t(spec, 9), "SafetyCar", ending, lap=9),
                rc(_t(spec, 9, 60), "Flag", "TRACK CLEAR", "CLEAR", "Track", lap=9),
            ],
        )
        (period,) = _periods(spec)
        assert period.kind == kind
        assert (period.start_lap, period.end_lap) == (7, 9)
        assert period.start == _t(spec, 7)
        assert period.end == _t(spec, 9, 60)

    def test_vsc_escalating_to_sc_counts_as_sc(self) -> None:
        spec = RaceSpec()
        spec = replace(
            spec,
            race_control=[
                rc(_t(spec, 5), "SafetyCar", "VSC DEPLOYED", lap=5),
                rc(_t(spec, 6), "SafetyCar", "SAFETY CAR DEPLOYED", lap=6),
                rc(_t(spec, 9), "SafetyCar", "SAFETY CAR IN THIS LAP", lap=9),
                rc(_t(spec, 9, 60), "Flag", "TRACK CLEAR", "CLEAR", "Track", lap=9),
            ],
        )
        (period,) = _periods(spec)
        assert period.kind == NEUTRAL_SC
        assert (period.start_lap, period.end_lap) == (5, 9)  # starts at the VSC

    def test_sc_then_red_flag_is_red_and_runs_to_the_restart(self) -> None:
        spec = RaceSpec()
        spec = replace(
            spec,
            race_control=[
                rc(_t(spec, 5), "SafetyCar", "SAFETY CAR DEPLOYED", lap=5),
                rc(_t(spec, 6), "Flag", "RED FLAG", "RED", "Track", lap=6),
                rc(_t(spec, 7), "Flag", "TRACK CLEAR", "CLEAR", "Track", lap=6),
                rc(_t(spec, 8), "SessionStatus", "SESSION STARTED", lap=7),
            ],
        )
        (period,) = _periods(spec)
        assert period.kind == NEUTRAL_RED
        assert (period.start_lap, period.end_lap) == (5, 7)
        assert period.end == _t(spec, 8)

    def test_2026_red_flag_wording_is_red(self) -> None:
        spec = RaceSpec()
        spec = replace(
            spec,
            race_control=[
                rc(_t(spec, 5), "SafetyCar", "SAFETY CAR DEPLOYED", lap=5),
                rc(_t(spec, 6), "SessionStatus", "SESSION ABORTED", lap=6),
                rc(_t(spec, 6, 6), "Other", "RED FLAG - RACE SUSPENDED", lap=6),
                rc(_t(spec, 7), "Flag", "TRACK CLEAR", "CLEAR", "Track", lap=6),
                rc(_t(spec, 9), "SessionStatus", "SESSION STARTED", lap=6),
            ],
        )
        (period,) = _periods(spec)
        assert period.kind == NEUTRAL_RED
        assert period.end == _t(spec, 9)  # not the TRACK CLEAR sent while stopped

    def test_orphan_sc_after_restart_starts_at_the_restart(self) -> None:
        spec = RaceSpec()
        spec = replace(
            spec,
            race_control=[
                rc(_t(spec, 3), "Flag", "RED FLAG", "RED", "Track", lap=3),
                rc(_t(spec, 4), "SessionStatus", "SESSION STARTED", lap=4),
                rc(_t(spec, 6), "SafetyCar", "SAFETY CAR IN THIS LAP", lap=6),
                rc(_t(spec, 7, 80), "Flag", "TRACK CLEAR", "CLEAR", "Track", lap=7),
            ],
        )
        red, sc = _periods(spec)
        assert red.kind == NEUTRAL_RED
        assert sc.kind == NEUTRAL_SC
        assert (sc.start_lap, sc.end_lap) == (4, 7)  # from the restart, as rule 3 does

    def test_race_finishing_under_vsc_has_no_end_lap(self) -> None:
        spec = RaceSpec()
        spec = replace(spec, race_control=[rc(_t(spec, 29), "SafetyCar", "VSC DEPLOYED", lap=29)])
        (period,) = _periods(spec)
        assert period.kind == NEUTRAL_VSC
        assert period.start_lap == 29
        assert period.end_lap is None

    def test_yellow_flags_are_not_neutralisations(self) -> None:
        spec = RaceSpec()
        spec = replace(
            spec,
            race_control=[
                rc(_t(spec, 4), "Flag", "YELLOW IN TRACK SECTOR 3", "YELLOW", "Sector", 3),
                rc(_t(spec, 5), "Flag", "CLEAR IN TRACK SECTOR 3", "CLEAR", "Sector", 3),
            ],
        )
        assert _periods(spec) == []

    def test_messages_before_the_start_are_ignored(self) -> None:
        spec = RaceSpec()
        before = lap_start(spec, 1, 1) - pd.Timedelta(10, unit="min")
        spec = replace(
            spec,
            race_control=[
                rc(before, "SafetyCar", "SAFETY CAR DEPLOYED", lap=0),
                rc(before + pd.Timedelta(1, unit="min"), "Flag", "TRACK CLEAR", "CLEAR", "Track"),
            ],
        )
        assert _periods(spec) == []


class TestLapKind:
    def test_laps_overlapping_a_period_get_its_kind(self) -> None:
        spec = RaceSpec()
        start = lap_start(spec, 1, 10) + pd.Timedelta(1, unit="s")
        end = lap_end(spec, 1, 12) - pd.Timedelta(1, unit="s")
        spec = replace(
            spec,
            race_control=[
                rc(start, "SafetyCar", "VIRTUAL SAFETY CAR DEPLOYED", lap=10),
                rc(end, "Flag", "TRACK CLEAR", "CLEAR", "Track", lap=12),
            ],
        )
        data = build(spec)
        periods = neutralisations(data.laps, data.race_control, restart_link_laps=6)
        kinds = lap_neutral_kind(data.laps, periods, end_pad_s=0.0)
        lead = data.laps["driver_number"] == 1
        hit = set(data.laps.loc[lead & kinds.notna(), "lap_number"])
        assert hit == {10, 11, 12}
        assert set(kinds.dropna()) == {NEUTRAL_VSC}

    def test_most_severe_overlapping_kind_wins(self) -> None:
        spec = RaceSpec()
        laps = build(spec).laps
        t0 = laps["date_start"].min()
        far = t0 + pd.Timedelta(10, unit="h")
        periods = [
            Neutralisation(NEUTRAL_VSC, t0, far, 1, 30),
            Neutralisation(NEUTRAL_SC, t0, far, 1, 30),
        ]
        kinds = lap_neutral_kind(laps, periods, end_pad_s=0.0)
        assert set(kinds) == {NEUTRAL_SC}

    def test_lap_without_a_time_is_never_placed(self) -> None:
        spec = replace(RaceSpec(), missing_time={(1, 10)})
        laps = build(spec).laps
        t0 = laps["date_start"].min()
        periods = [Neutralisation(NEUTRAL_SC, t0, t0 + pd.Timedelta(10, unit="h"), 1, None)]
        kinds = lap_neutral_kind(laps, periods, end_pad_s=0.0)
        missing = (laps["driver_number"] == 1) & (laps["lap_number"] == 10)
        assert kinds[missing].isna().all()
        assert kinds[~missing].notna().all()


class TestRealFixture:
    def test_saudi_2024_safety_car_laps_7_to_9(self) -> None:
        # Stroll's crash: SC deployed on lap 7, in this lap 9, track clear on lap 9.
        round_dir = FIXTURE_DIR / "raw" / "2024" / "r02"
        laps = pd.read_parquet(round_dir / "laps.parquet")
        race_control = pd.read_parquet(round_dir / "race_control.parquet")
        (period,) = neutralisations(laps, race_control, restart_link_laps=6)
        assert period.kind == NEUTRAL_SC
        assert (period.start_lap, period.end_lap) == (7, 9)

    def test_bahrain_2024_had_no_neutralisation(self) -> None:
        round_dir = FIXTURE_DIR / "raw" / "2024" / "r01"
        laps = pd.read_parquet(round_dir / "laps.parquet")
        race_control = pd.read_parquet(round_dir / "race_control.parquet")
        assert neutralisations(laps, race_control, restart_link_laps=6) == []
