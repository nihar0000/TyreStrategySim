"""Unit tests for the lap-cleaning rules (src/tyresim/data/clean.py)."""

from __future__ import annotations

import json
import shutil
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest
import structlog

from tests.synthetic import RaceSpec, build, lap_end, lap_start, lap_time, rc
from tyresim.config import Settings
from tyresim.data.clean import (
    CleaningError,
    CleaningReport,
    RoundData,
    _neighbour_median,
    apply_cleaning_rules,
    clean_season,
)
from tyresim.data.io import clean_laps_path, cleaning_report_path, raw_table_path
from tyresim.data.schemas import FLAG_COLUMNS, validate_clean_laps

LOG = structlog.get_logger("test")


def run(spec: RaceSpec | None = None, **cfg: object) -> tuple[pd.DataFrame, CleaningReport]:
    laps, report = apply_cleaning_rules(build(spec), Settings(**cfg), LOG)
    validate_clean_laps(laps)
    return laps, report


def flagged(laps: pd.DataFrame, flag: str) -> set[tuple[int, int]]:
    rows = laps[laps[flag]]
    return set(zip(rows["driver_number"], rows["lap_number"], strict=True))


def at(laps: pd.DataFrame, driver: int, lap: int) -> pd.Series:
    return laps[(laps["driver_number"] == driver) & (laps["lap_number"] == lap)].iloc[0]


# ---------------------------------------------------------------------------
# Baseline
# ---------------------------------------------------------------------------


class TestBaselineRace:
    def test_no_rows_dropped_and_schema_valid(self) -> None:
        laps, report = run()
        assert len(laps) == 4 * 30 == report.total_laps

    def test_green_dry_race_is_mostly_clean(self) -> None:
        laps, report = run()
        assert not report.race_excluded
        assert laps["is_clean"].mean() > 0.85

    def test_stint_and_compound_attached(self) -> None:
        laps, _ = run()
        assert at(laps, 1, 15)["stint"] == 1
        assert at(laps, 1, 15)["compound"] == "SOFT"
        assert at(laps, 1, 16)["stint"] == 2
        assert at(laps, 1, 16)["compound"] == "HARD"

    def test_is_clean_is_exactly_no_flag_and_not_excluded(self) -> None:
        laps, _ = run()
        expected = ~laps[list(FLAG_COLUMNS)].any(axis=1) & ~laps["race_excluded"]
        assert (laps["is_clean"] == expected).all()


# ---------------------------------------------------------------------------
# Rule 1-2: pit laps and lap 1
# ---------------------------------------------------------------------------


class TestPitLapsAndLap1:
    def test_inlap_and_outlap_flagged_for_every_driver(self) -> None:
        laps, report = run()
        assert flagged(laps, "flag_inlap") == {(d, 15) for d in range(1, 5)}
        assert flagged(laps, "flag_outlap") == {(d, 16) for d in range(1, 5)}
        assert report.diagnostics["pit_record_mismatches"] == 0

    def test_outlap_recovered_when_pit_record_missing(self) -> None:
        data = build()
        pits = data.pits[data.pits["driver_number"] != 2]
        laps, report = apply_cleaning_rules(replace(data, pits=pits), Settings(), LOG)
        # The is_pit_out_lap flag alone still identifies both pit laps.
        assert at(laps, 2, 15)["flag_inlap"]
        assert at(laps, 2, 16)["flag_outlap"]
        assert report.diagnostics["pit_record_mismatches"] == 1

    def test_inlap_recovered_when_out_lap_flag_missing(self) -> None:
        data = build()
        laps_in = data.laps.copy()
        laps_in.loc[laps_in["driver_number"] == 3, "is_pit_out_lap"] = False
        laps, report = apply_cleaning_rules(replace(data, laps=laps_in), Settings(), LOG)
        assert at(laps, 3, 15)["flag_inlap"]
        assert at(laps, 3, 16)["flag_outlap"]
        assert report.diagnostics["pit_record_mismatches"] == 1

    def test_lap1_flagged(self) -> None:
        laps, _ = run()
        assert flagged(laps, "flag_lap1") == {(d, 1) for d in range(1, 5)}


# ---------------------------------------------------------------------------
# Rule 3: track status from race control
# ---------------------------------------------------------------------------


def _sc_spec(first: int, n_laps: int, kind: str = "SC") -> RaceSpec:
    spec = RaceSpec()
    start = lap_start(spec, 1, first) + pd.Timedelta(1, unit="s")
    end = lap_end(spec, 1, first + n_laps - 1) - pd.Timedelta(1, unit="s")
    if kind == "SC":
        msgs = [
            rc(start, "SafetyCar", "SAFETY CAR DEPLOYED"),
            rc(end - pd.Timedelta(30, unit="s"), "SafetyCar", "SAFETY CAR IN THIS LAP"),
            rc(end, "Flag", "TRACK CLEAR", "CLEAR", "Track"),
        ]
    elif kind == "VSC":
        msgs = [
            rc(start, "SafetyCar", "VIRTUAL SAFETY CAR DEPLOYED"),
            rc(end - pd.Timedelta(10, unit="s"), "SafetyCar", "VIRTUAL SAFETY CAR ENDING"),
            rc(end, "Flag", "TRACK CLEAR", "CLEAR", "Track"),
        ]
    else:  # red flag
        msgs = [
            rc(start, "Flag", "RED FLAG", "RED", "Track"),
            rc(end, "Flag", "TRACK CLEAR", "CLEAR", "Track"),
        ]
    return replace(spec, race_control=msgs)


class TestTrackStatus:
    @pytest.mark.parametrize("sc_laps", [1, 3, 5, 8])
    def test_safety_car_of_any_length_flags_every_lap_under_it(self, sc_laps: int) -> None:
        # Regression: the old rolling-median heuristic missed SCs of 3+ laps.
        first = 5 if sc_laps < 8 else 4
        laps, report = run(_sc_spec(first, sc_laps))
        hit = flagged(laps, "flag_track_status")
        for d in range(1, 5):
            for lap in range(first, first + sc_laps):
                assert (d, lap) in hit, f"driver {d} lap {lap} under SC not flagged"
        # Green laps well away from the window are untouched.
        assert not any(lap < first - 1 or lap > first + sc_laps for _, lap in hit)
        assert report.diagnostics["unclosed_neutralisations"] == 0

    @pytest.mark.parametrize("kind", ["VSC", "RED"])
    def test_vsc_and_red_flag_windows(self, kind: str) -> None:
        laps, _ = run(_sc_spec(6, 2, kind))
        hit = flagged(laps, "flag_track_status")
        assert {(d, lap) for d in range(1, 5) for lap in (6, 7)} <= hit

    def test_sector_yellow_flags_overlapping_laps_only(self) -> None:
        spec = RaceSpec()
        t = lap_start(spec, 4, 10) + pd.Timedelta(10, unit="s")  # every car is on lap 10
        spec = replace(
            spec,
            race_control=[
                rc(t, "Flag", "YELLOW IN TRACK SECTOR 4", "YELLOW", "Sector", 4),
                rc(
                    t + pd.Timedelta(3, unit="s"),
                    "Flag",
                    "DOUBLE YELLOW IN TRACK SECTOR 4",
                    "DOUBLE YELLOW",
                    "Sector",
                    4,
                ),
                rc(
                    t + pd.Timedelta(8, unit="s"),
                    "Flag",
                    "CLEAR IN TRACK SECTOR 4",
                    "CLEAR",
                    "Sector",
                    4,
                ),
            ],
        )
        laps, report = run(spec)
        assert flagged(laps, "flag_track_status") == {(d, 10) for d in range(1, 5)}
        assert report.diagnostics["unclosed_yellows"] == 0

    def test_yellows_ignored_when_disabled(self) -> None:
        spec = RaceSpec()
        t = lap_start(spec, 4, 10) + pd.Timedelta(10, unit="s")  # every car is on lap 10
        spec = replace(
            spec,
            race_control=[
                rc(t, "Flag", "YELLOW IN TRACK SECTOR 4", "YELLOW", "Sector", 4),
                rc(
                    t + pd.Timedelta(8, unit="s"),
                    "Flag",
                    "CLEAR IN TRACK SECTOR 4",
                    "CLEAR",
                    "Sector",
                    4,
                ),
            ],
        )
        laps, _ = run(spec, track_status_include_yellow=False)
        assert not laps["flag_track_status"].any()

    def test_track_clear_closes_open_yellows(self) -> None:
        spec = RaceSpec()
        t = lap_start(spec, 4, 10) + pd.Timedelta(10, unit="s")  # every car is on lap 10
        spec = replace(
            spec,
            race_control=[
                rc(t, "Flag", "YELLOW IN TRACK SECTOR 4", "YELLOW", "Sector", 4),
                rc(t + pd.Timedelta(8, unit="s"), "Flag", "TRACK CLEAR", "CLEAR", "Track"),
            ],
        )
        laps, report = run(spec)
        assert flagged(laps, "flag_track_status") == {(d, 10) for d in range(1, 5)}
        assert report.diagnostics["unclosed_yellows"] == 0

    def test_unclosed_window_runs_to_end_and_is_reported(self) -> None:
        # A truncated feed: SC deployed, then no TRACK CLEAR and no CHEQUERED flag.
        spec = RaceSpec()
        t = lap_start(spec, 1, 25) + pd.Timedelta(5, unit="s")
        data = build(replace(spec, race_control=[rc(t, "SafetyCar", "SAFETY CAR DEPLOYED")]))
        rc_in = data.race_control[data.race_control["flag"] != "CHEQUERED"]
        laps, report = apply_cleaning_rules(replace(data, race_control=rc_in), Settings(), LOG)
        assert report.diagnostics["unclosed_neutralisations"] == 1
        assert all(at(laps, d, 30)["flag_track_status"] for d in range(1, 5))

    def test_pad_extends_window(self) -> None:
        spec = RaceSpec()
        end = lap_end(spec, 4, 9) - pd.Timedelta(1, unit="s")  # last car's lap 9 ends here
        start = lap_start(spec, 1, 9) + pd.Timedelta(1, unit="s")
        spec = replace(
            spec,
            race_control=[
                rc(start, "SafetyCar", "SAFETY CAR DEPLOYED"),
                rc(end, "Flag", "TRACK CLEAR", "CLEAR", "Track"),
            ],
        )
        no_pad, _ = run(spec, track_status_laps_after=0)
        padded, _ = run(spec, track_status_end_pad_s=10.0, track_status_laps_after=0)
        assert not at(no_pad, 4, 10)["flag_track_status"]
        assert at(padded, 4, 10)["flag_track_status"]

    def test_restart_lap_after_safety_car_is_flagged(self) -> None:
        spec = _sc_spec(5, 3)  # SC laps 5-7; TRACK CLEAR just before leader ends lap 7
        flagged_laps, _ = run(spec)
        unflagged, _ = run(spec, track_status_laps_after=0)
        # Each driver's first lap starting after the TRACK CLEAR is the restart lap.
        assert all(at(flagged_laps, d, 8)["flag_track_status"] for d in range(1, 5))
        assert not at(unflagged, 1, 8)["flag_track_status"]
        assert not at(flagged_laps, 1, 9)["flag_track_status"]

    def test_red_flag_window_ignores_track_clear_until_restart(self) -> None:
        spec = RaceSpec()
        red = lap_start(spec, 1, 6) + pd.Timedelta(5, unit="s")
        clear_while_stopped = lap_start(spec, 1, 8) + pd.Timedelta(5, unit="s")
        restart = lap_start(spec, 1, 10) + pd.Timedelta(5, unit="s")
        spec = replace(
            spec,
            race_control=[
                rc(red, "Flag", "RED FLAG", "RED", "Track"),
                rc(clear_while_stopped, "Flag", "TRACK CLEAR", "CLEAR", "Track"),
                rc(restart, "SessionStatus", "SESSION STARTED"),
            ],
        )
        laps, _ = run(spec, track_status_laps_after=0)
        hit = {lap for d, lap in flagged(laps, "flag_track_status") if d == 1}
        assert {6, 7, 8, 9, 10} <= hit  # window runs to the restart, not the early clear
        assert 12 not in hit

    def test_2026_red_flag_wording_runs_the_window_to_the_restart(self) -> None:
        # 2026 sends no flag=RED: only "RED FLAG - RACE SUSPENDED" (category
        # Other) and "SESSION ABORTED". The early TRACK CLEAR (cars stopped)
        # must not close the window.
        spec = RaceSpec()
        t = lambda lap, s=5: lap_start(spec, 1, lap) + pd.Timedelta(s, unit="s")  # noqa: E731
        spec = replace(
            spec,
            race_control=[
                rc(t(6), "SessionStatus", "SESSION ABORTED"),
                rc(t(6, 6), "Other", "RED FLAG - RACE SUSPENDED"),
                rc(t(8), "Flag", "TRACK CLEAR", "CLEAR", "Track"),
                rc(t(10), "SessionStatus", "SESSION STARTED"),
            ],
        )
        laps, _ = run(spec, track_status_laps_after=0)
        hit = {lap for d, lap in flagged(laps, "flag_track_status") if d == 1}
        assert {6, 7, 8, 9, 10} <= hit
        assert 12 not in hit

    def test_a_note_mentioning_a_red_flag_is_not_one(self) -> None:
        spec = RaceSpec()
        note = "INCIDENT INVOLVING CAR 6 (HAD) NOTED - RED FLAG INFRINGEMENT"
        spec = replace(spec, race_control=[rc(lap_start(spec, 1, 6), "Other", note)])
        laps, _ = run(spec, track_status_laps_after=0)
        assert not laps["flag_track_status"].any()

    def test_standing_restart_lap_after_a_formation_lap_is_flagged(self) -> None:
        # 2026 Monaco: red flag, restart (SESSION STARTED), a formation lap,
        # then the standing start one lap later. "First lap after" catches the
        # formation lap only; the STANDING START message marks the real start.
        spec = RaceSpec()
        t = lambda lap, s=5: lap_start(spec, 1, lap) + pd.Timedelta(s, unit="s")  # noqa: E731
        # Synthetic cars keep their gaps; place the start inside every car's lap 10.
        start = lap_start(spec, 4, 10) + pd.Timedelta(5, unit="s")
        assert start < lap_end(spec, 1, 10)
        spec = replace(
            spec,
            race_control=[
                rc(t(6), "Flag", "RED FLAG", "RED", "Track"),
                rc(t(9, -3), "SessionStatus", "SESSION STARTED"),
                rc(start, "Other", "STANDING START"),
            ],
        )
        laps, _ = run(spec, track_status_laps_after=1)
        for driver in (1, 2, 3, 4):
            hit = {lap for d, lap in flagged(laps, "flag_track_status") if d == driver}
            assert 10 in hit, driver  # the standing-start lap
            assert 11 not in hit, driver

    def test_restart_announcement_alone_flags_nothing(self) -> None:
        # "... STANDING START PROCEDURE" is announced while the cars are
        # stopped; it is not the start itself.
        spec = RaceSpec()
        msg = "RACE WILL RESUME AT 15:44 - STANDING START PROCEDURE"
        spec = replace(spec, race_control=[rc(lap_start(spec, 1, 12), "Other", msg)])
        laps, _ = run(spec, track_status_laps_after=1)
        assert not laps["flag_track_status"].any()

    def test_restart_lap_for_a_car_with_no_lap_in_progress(self) -> None:
        # Car 2 has no timed lap spanning the start message (its lap time is
        # missing): its first lap starting afterwards is the restart lap.
        spec = replace(RaceSpec(), missing_time={(2, 10)})
        when = lap_start(spec, 1, 10) + pd.Timedelta(20, unit="s")
        spec = replace(spec, race_control=[rc(when, "Other", "ROLLING START")])
        laps, _ = run(spec, track_status_laps_after=0)
        hit2 = {lap for d, lap in flagged(laps, "flag_track_status") if d == 2}
        assert 11 in hit2
        hit1 = {lap for d, lap in flagged(laps, "flag_track_status") if d == 1}
        assert hit1 == {10}

    def test_safety_car_after_restart_without_deployed_message(self) -> None:
        # São Paulo-style: SC, RED, TRACK CLEAR (stopped), SESSION STARTED, then
        # "SAFETY CAR IN THIS LAP" with no new DEPLOYED, then TRACK CLEAR.
        spec = RaceSpec()
        t = lambda lap, s=5: lap_start(spec, 1, lap) + pd.Timedelta(s, unit="s")  # noqa: E731
        spec = replace(
            spec,
            race_control=[
                rc(t(5), "SafetyCar", "SAFETY CAR DEPLOYED"),
                rc(t(6), "Flag", "RED FLAG", "RED", "Track"),
                rc(t(7), "Flag", "TRACK CLEAR", "CLEAR", "Track"),
                rc(t(8), "SessionStatus", "SESSION STARTED"),
                rc(t(11), "SafetyCar", "SAFETY CAR IN THIS LAP"),
                rc(t(12, 80), "Flag", "TRACK CLEAR", "CLEAR", "Track"),
            ],
        )
        laps, report = run(spec, track_status_laps_after=0)
        hit = {lap for d, lap in flagged(laps, "flag_track_status") if d == 1}
        assert {8, 9, 10, 11, 12} <= hit  # laps behind the SC after the restart
        assert report.diagnostics["orphan_sc_endings"] == 1

    def test_stale_restart_does_not_stretch_a_late_orphan_window(self) -> None:
        # Red flag + standing restart early on; an orphan SC ending much later
        # must open its window at the message, not at the old restart.
        spec = RaceSpec()
        t = lambda lap, s=5: lap_start(spec, 1, lap) + pd.Timedelta(s, unit="s")  # noqa: E731
        spec = replace(
            spec,
            race_control=[
                rc(t(3), "Flag", "RED FLAG", "RED", "Track"),
                rc(t(4), "SessionStatus", "SESSION STARTED"),
                rc(t(22), "SafetyCar", "SAFETY CAR IN THIS LAP"),
                rc(t(23, 80), "Flag", "TRACK CLEAR", "CLEAR", "Track"),
            ],
        )
        laps, report = run(spec, track_status_laps_after=0)
        hit = {lap for d, lap in flagged(laps, "flag_track_status") if d == 1}
        assert {22, 23} <= hit
        assert not hit & set(range(6, 21))
        assert not report.race_excluded

    def test_race_finishing_under_vsc_is_not_reported_unclosed(self) -> None:
        # 2024 Australia / Azerbaijan: VSC to the flag, TRACK CLEAR after it.
        spec = RaceSpec()
        start = lap_start(spec, 1, 29) + pd.Timedelta(5, unit="s")
        spec = replace(spec, race_control=[rc(start, "SafetyCar", "VIRTUAL SAFETY CAR DEPLOYED")])
        laps, report = run(spec)  # the builder adds a CHEQUERED FLAG at the end
        assert all(at(laps, d, 30)["flag_track_status"] for d in range(1, 5))
        assert report.diagnostics["unclosed_neutralisations"] == 0

    def test_lap1_safety_car_kept_when_lap1_start_times_missing(self) -> None:
        spec = RaceSpec()
        t = lap_start(spec, 1, 1) + pd.Timedelta(30, unit="s")
        clear = lap_end(spec, 1, 3) - pd.Timedelta(1, unit="s")
        spec = replace(
            spec,
            race_control=[
                rc(t, "SafetyCar", "SAFETY CAR DEPLOYED"),
                rc(clear, "Flag", "TRACK CLEAR", "CLEAR", "Track"),
            ],
        )
        data = build(spec)
        laps_in = data.laps.copy()
        laps_in.loc[laps_in["lap_number"] == 1, "date_start"] = pd.NaT
        laps, _ = apply_cleaning_rules(replace(data, laps=laps_in), Settings(), LOG)
        assert all(at(laps, d, 2)["flag_track_status"] for d in range(1, 5))

    def test_messages_outside_the_race_are_ignored(self) -> None:
        from tests.synthetic import T0

        spec = RaceSpec()
        end = lap_end(spec, 4, 30)
        spec = replace(
            spec,
            race_control=[
                rc(
                    T0 - pd.Timedelta(10, unit="min"),
                    "Flag",
                    "YELLOW IN TRACK SECTOR 2",
                    "YELLOW",
                    "Sector",
                    2,
                ),
                rc(
                    end + pd.Timedelta(30, unit="s"),
                    "Flag",
                    "DOUBLE YELLOW IN TRACK SECTOR 5",
                    "DOUBLE YELLOW",
                    "Sector",
                    5,
                ),
            ],
        )
        laps, report = run(spec)
        assert not laps["flag_track_status"].any()
        assert report.diagnostics["unclosed_yellows"] == 0
        assert report.diagnostics["track_status_windows"] == 0


# ---------------------------------------------------------------------------
# Rule 4: deleted laps and missing data
# ---------------------------------------------------------------------------


def _fmt(seconds: float) -> str:
    minutes, rest = divmod(seconds, 60)
    return f"{int(minutes)}:{rest:06.3f}"


class TestDeletedAndMissing:
    def test_deleted_lap_matched_by_time(self) -> None:
        spec = RaceSpec()
        t = round(lap_time(spec, 2, 8), 3)
        msg = f"CAR 2 (DRV) TIME {_fmt(t)} DELETED - TRACK LIMITS AT TURN 4 LAP 8 15:20:00"
        spec = replace(spec, race_control=[rc(lap_end(spec, 2, 9), "Other", msg)])
        laps, report = run(spec)
        assert flagged(laps, "flag_deleted") == {(2, 8)}
        assert report.diagnostics["deleted_messages_unmatched"] == 0

    def test_next_lap_form_matched_by_time(self) -> None:
        spec = RaceSpec()
        t = round(lap_time(spec, 3, 12), 3)
        msg = f"CAR 3 (DRV) TIME {_fmt(t)} DELETED - TRACK LIMITS AT TURN 15 (NEXT LAP)"
        spec = replace(spec, race_control=[rc(lap_end(spec, 3, 12), "Other", msg)])
        laps, _ = run(spec)
        assert flagged(laps, "flag_deleted") == {(3, 12)}

    def test_lap_number_fallback_when_time_does_not_match(self) -> None:
        spec = RaceSpec()
        msg = "CAR 4 (DRV) TIME 9:59.999 DELETED - TRACK LIMITS AT TURN 1 LAP 20 16:00:00"
        spec = replace(spec, race_control=[rc(lap_end(spec, 4, 21), "Other", msg)])
        laps, _ = run(spec)
        assert flagged(laps, "flag_deleted") == {(4, 20)}

    def test_unmatched_deleted_message_is_counted(self) -> None:
        spec = RaceSpec()
        msg = "CAR 4 (DRV) TIME 9:59.999 DELETED - TRACK LIMITS AT TURN 1 (NEXT LAP)"
        spec = replace(spec, race_control=[rc(lap_end(spec, 4, 21), "Other", msg)])
        laps, report = run(spec)
        assert not laps["flag_deleted"].any()
        assert report.diagnostics["deleted_messages_unmatched"] == 1

    def test_duplicate_lap_time_prefers_stated_lap(self) -> None:
        spec = RaceSpec(extra_s={(2, 20): 0.0})
        same = lap_time(spec, 2, 8)
        spec = replace(spec, extra_s={(2, 20): same - lap_time(spec, 2, 20)})
        msg = f"CAR 2 (DRV) TIME {_fmt(round(same, 3))} DELETED - TRACK LIMITS AT TURN 1 LAP 20 X"
        spec = replace(spec, race_control=[rc(lap_end(spec, 2, 21), "Other", msg)])
        laps, _ = run(spec)
        assert flagged(laps, "flag_deleted") == {(2, 20)}

    def test_duplicate_lap_time_without_lap_number_picks_latest_before_message(self) -> None:
        spec = RaceSpec()
        same = lap_time(spec, 2, 8)
        spec = replace(spec, extra_s={(2, 20): same - lap_time(spec, 2, 20)})
        msg = f"CAR 2 (DRV) TIME {_fmt(round(same, 3))} DELETED - TRACK LIMITS AT TURN 1 (NEXT LAP)"
        spec = replace(spec, race_control=[rc(lap_end(spec, 2, 9), "Other", msg)])
        laps, _ = run(spec)
        assert flagged(laps, "flag_deleted") == {(2, 8)}

    def test_nan_lap_time_is_never_clean(self) -> None:
        laps, _ = run(RaceSpec(missing_time={(2, 10)}))
        row = at(laps, 2, 10)
        assert row["flag_missing_data"]
        assert not row["is_clean"]

    def test_lap_without_stint_has_no_compound_and_is_flagged(self) -> None:
        data = build()
        stints = data.stints.copy()
        stints.loc[(stints["driver_number"] == 1) & (stints["stint"] == 2), "lap_start"] = 20
        laps, _ = apply_cleaning_rules(replace(data, stints=stints), Settings(), LOG)
        row = at(laps, 1, 18)
        assert row["compound"] is None
        assert pd.isna(row["stint"])
        assert row["flag_missing_data"]

    def test_zero_lap_stint_covers_no_laps(self) -> None:
        data = build()
        first = data.stints[data.stints["driver_number"] == 1].iloc[[0]]
        zero = first.assign(stint=0 + 3, lap_start=1, lap_end=0, compound="MEDIUM")
        stints = pd.concat([data.stints, zero], ignore_index=True)
        laps, _ = apply_cleaning_rules(replace(data, stints=stints), Settings(), LOG)
        assert at(laps, 1, 1)["compound"] == "SOFT"

    def test_overlapping_stints_raise(self) -> None:
        data = build()
        stints = data.stints.copy()
        stints.loc[(stints["driver_number"] == 1) & (stints["stint"] == 2), "lap_start"] = 10
        with pytest.raises(CleaningError, match="overlapping"):
            apply_cleaning_rules(replace(data, stints=stints), Settings(), LOG)


# ---------------------------------------------------------------------------
# Rule 5: traffic from intervals
# ---------------------------------------------------------------------------


class TestTraffic:
    def test_only_the_laps_spent_close_behind_are_traffic(self) -> None:
        # Driver 3 is 0.8 s behind only on laps 10-12, 5 s behind otherwise.
        spec = RaceSpec(interval_by_lap={(3, lap): 0.8 for lap in (10, 11, 12)})
        laps, _ = run(spec)
        assert flagged(laps, "flag_traffic") == {(3, 10), (3, 11), (3, 12)}

    def test_lap_uses_mean_gap_over_its_own_window(self) -> None:
        # Half the lap at 0.5 s and half at 3.0 s: mean 1.75 s, not traffic.
        # Half at 0.5 s and half at 1.9 s: mean 1.2 s, traffic.
        spec = RaceSpec(interval_by_lap={(3, 10): (0.5, 3.0), (3, 20): (0.5, 1.9)})
        laps, _ = run(spec)
        assert flagged(laps, "flag_traffic") == {(3, 20)}

    def test_threshold_applies_to_the_lap_mean(self) -> None:
        spec = RaceSpec(interval_by_lap={(2, 8): 1.4, (2, 9): 1.6})
        laps, _ = run(spec)
        assert flagged(laps, "flag_traffic") == {(2, 8)}

    def test_car_close_behind_is_traffic(self) -> None:
        laps, _ = run(RaceSpec(interval_s={3: 0.8}))
        hit = flagged(laps, "flag_traffic")
        assert {lap for d, lap in hit if d == 3} == set(range(1, 31))
        assert not any(d != 3 for d, _ in hit)

    def test_gap_equal_to_threshold_is_not_traffic(self) -> None:
        laps, _ = run(RaceSpec(interval_s={3: 1.5}), traffic_gap_threshold_s=1.5)
        assert not laps["flag_traffic"].any()

    def test_lapped_and_leader_are_not_traffic(self) -> None:
        # Leader (car 1) reports "0.0" by default, exactly like real OpenF1 data.
        laps, report = run(RaceSpec(interval_s={2: "+1 LAP"}))
        assert not laps["flag_traffic"].any()
        assert report.diagnostics["laps_without_gap_data"] == 0
        assert not laps["flag_missing_data"].any()  # 0.0 and "+1 LAP" are known gaps

    def test_null_interval_is_not_traffic(self) -> None:
        laps, _ = run(RaceSpec(interval_s={1: None}))
        assert not laps["flag_traffic"].any()

    def test_heavy_traffic_does_not_exclude_the_race(self) -> None:
        # Owner decision (ADR 0002): only disruption counts towards exclusion.
        laps, report = run(RaceSpec(interval_s={2: 0.5, 3: 0.5, 4: 0.5}))
        assert report.total_removed_pct > 0.5
        assert not report.race_excluded
        assert laps.loc[laps["driver_number"] == 1, "is_clean"].sum() > 20

    def test_laps_without_gap_data_are_missing_data_not_clean_air(self) -> None:
        # An outage in the gap feed must not make laps look like free air.
        data = build()
        intervals = data.intervals[data.intervals["driver_number"] != 4]
        laps, report = apply_cleaning_rules(replace(data, intervals=intervals), Settings(), LOG)
        driver4 = laps[laps["driver_number"] == 4]
        assert not driver4["flag_traffic"].any()
        assert driver4["flag_missing_data"].all()
        assert not driver4["is_clean"].any()
        assert report.diagnostics["laps_without_gap_data"] == 30

    def test_only_null_samples_count_as_no_gap_data(self) -> None:
        laps, report = run(RaceSpec(interval_by_lap={(3, 12): None}))
        assert at(laps, 3, 12)["flag_missing_data"]
        assert not at(laps, 3, 11)["flag_missing_data"]
        assert report.diagnostics["laps_without_gap_data"] == 1


# ---------------------------------------------------------------------------
# Rule 6: wet / damp races
# ---------------------------------------------------------------------------


class TestNonDry:
    def test_dry_race_not_flagged(self) -> None:
        laps, report = run()
        assert not laps["flag_non_dry"].any()
        assert report.diagnostics["rain_samples_during_race"] == 0

    def test_one_inter_stint_flags_whole_race(self) -> None:
        laps, report = run(RaceSpec(compounds=("INTER", "HARD")))
        assert laps["flag_non_dry"].all()
        assert report.diagnostics["wet_compound_used"] == 1
        assert report.race_excluded

    def test_rain_during_race_flags_whole_race(self) -> None:
        spec = RaceSpec()
        rain = [lap_start(spec, 1, 20) + pd.Timedelta(m, unit="min") for m in range(3)]
        laps, report = run(replace(spec, rain_at=rain))
        assert laps["flag_non_dry"].all()
        assert report.diagnostics["rain_samples_during_race"] == 3

    def test_single_rain_blip_is_ignored(self) -> None:
        # 2024 Spain: one rainfall sample, dry race. Owner decision: need 3+.
        spec = RaceSpec()
        laps, report = run(replace(spec, rain_at=[lap_start(spec, 1, 20)]))
        assert not laps["flag_non_dry"].any()
        assert report.diagnostics["rain_samples_during_race"] == 1

    def test_no_weather_during_race_fails_instead_of_assuming_dry(self) -> None:
        from tests.synthetic import T0

        data = build()
        weather = data.weather[data.weather["date"] < T0]
        with pytest.raises(CleaningError, match="no weather samples during the race"):
            apply_cleaning_rules(replace(data, weather=weather), Settings(), LOG)

    def test_rain_before_the_race_is_ignored(self) -> None:
        from tests.synthetic import T0

        laps, _ = run(RaceSpec(rain_at=[T0 - pd.Timedelta(5, unit="min")]))
        assert not laps["flag_non_dry"].any()


# ---------------------------------------------------------------------------
# Rule 7: outliers
# ---------------------------------------------------------------------------


class TestOutliers:
    def test_neighbour_median_excludes_self(self) -> None:
        values = np.array([1.0, 2.0, 100.0, 3.0, 4.0])
        med = _neighbour_median(values, 5)
        assert med[2] == pytest.approx(2.5)  # neighbours 1, 2, 3, 4 (100 itself excluded)
        assert med[1] == pytest.approx(3.0)  # neighbours 1, 100, 3
        assert med[0] == pytest.approx(51.0)  # edge: neighbours 2, 100 only

    def test_one_slow_lap_is_an_outlier(self) -> None:
        laps, _ = run(RaceSpec(extra_s={(2, 8): 3.0}))
        assert at(laps, 2, 8)["flag_outlier"]

    def test_fast_lap_is_not_an_outlier(self) -> None:
        laps, _ = run(RaceSpec(extra_s={(2, 8): -3.0}))
        assert not at(laps, 2, 8)["flag_outlier"]

    def test_degradation_cliff_is_not_an_outlier(self) -> None:
        # Gradual cliff at the end of stint 2: +0.3, +0.6, ... s per lap.
        cliff = {(d, lap): 0.3 * (lap - 24) for d in range(1, 5) for lap in range(25, 31)}
        laps, _ = run(RaceSpec(extra_s=cliff))
        late = laps[laps["lap_number"] >= 25]
        assert late["flag_outlier"].sum() <= 1

    def test_already_flagged_laps_are_not_outlier_candidates(self) -> None:
        laps, _ = run()
        assert not laps.loc[laps["flag_inlap"] | laps["flag_outlap"], "flag_outlier"].any()

    def test_short_stints_are_skipped_and_counted(self) -> None:
        _, report = run(RaceSpec(n_laps=8, pit_lap=4))
        assert report.diagnostics["outlier_stints_skipped"] == 8

    def test_false_positive_rate_on_clean_noise_is_low(self) -> None:
        total = flagged_laps = 0
        for seed in range(5):
            laps, _ = run(RaceSpec(n_drivers=8, n_laps=50, pit_lap=25, seed=seed))
            total += len(laps)
            flagged_laps += int(laps["flag_outlier"].sum())
        assert flagged_laps / total < 0.02


# ---------------------------------------------------------------------------
# Report and exclusion
# ---------------------------------------------------------------------------


def _report(total: int, disrupted: int, threshold: float = 0.5) -> CleaningReport:
    counts = dict.fromkeys(FLAG_COLUMNS, 0)
    counts["flag_track_status"] = disrupted
    return CleaningReport(
        season=2024,
        round_num=1,
        race_name="X",
        total_laps=total,
        removed_counts=counts,
        first_rule_counts=counts,
        total_removed=disrupted,
        disruption_removed=disrupted,
        exclusion_threshold=threshold,
    )


class TestReport:
    @pytest.mark.parametrize(("removed", "excluded"), [(49, False), (50, False), (51, True)])
    def test_exclusion_boundary(self, removed: int, excluded: bool) -> None:
        assert _report(100, removed).race_excluded is excluded

    def test_first_rule_counts_sum_to_total_removed(self) -> None:
        _, report = run(RaceSpec(interval_s={3: 0.8}))
        assert sum(report.first_rule_counts.values()) == report.total_removed
        # Driver 3's in-lap is also a traffic lap: counted once (as inlap) in
        # first_rule_counts but under both rules in removed_counts.
        assert report.removed_counts["flag_traffic"] == 30
        assert report.first_rule_counts["flag_traffic"] < 30

    def test_excluded_race_has_no_clean_laps(self) -> None:
        laps, report = run(_sc_spec(5, 5), max_lap_removal_fraction=0.05)
        assert report.race_excluded
        assert laps["race_excluded"].all()
        assert not laps["is_clean"].any()

    def test_invariants_enforced(self) -> None:
        counts = dict.fromkeys(FLAG_COLUMNS, 0)
        with pytest.raises(ValueError, match="sum"):
            CleaningReport(2024, 1, "X", 10, counts, counts, 3, 0, 0.5)
        with pytest.raises(ValueError, match="keys"):
            CleaningReport(2024, 1, "X", 10, {"flag_x": 0}, counts, 0, 0, 0.5)
        with pytest.raises(ValueError, match="total_removed"):
            CleaningReport(2024, 1, "X", 10, counts, counts, 11, 0, 0.5)
        with pytest.raises(ValueError, match="disruption_removed"):
            CleaningReport(2024, 1, "X", 10, counts, counts, 0, 1, 0.5)

    def test_report_is_immutable(self) -> None:
        report = _report(10, 2)
        with pytest.raises(TypeError):
            report.removed_counts["flag_traffic"] = 0  # type: ignore[index]

    def test_summary_line_shows_data_quality_warnings(self) -> None:
        data = build()
        intervals = data.intervals[data.intervals["driver_number"] != 4]
        _, report = apply_cleaning_rules(replace(data, intervals=intervals), Settings(), LOG)
        assert report.data_quality_warnings() == {"laps_without_gap_data": 30}
        assert report.summary_line().endswith("WARN: laps_without_gap_data=30")

    def test_a_few_laps_without_gap_data_do_not_warn(self) -> None:
        # 1 of 120 laps (< 1 %) is normal; it is counted but not a warning.
        _, report = run(RaceSpec(interval_by_lap={(3, 12): None}))
        assert report.diagnostics["laps_without_gap_data"] == 1
        assert report.data_quality_warnings() == {}

    def test_clean_report_has_no_warning_suffix(self) -> None:
        _, report = run()
        assert report.data_quality_warnings() == {}
        assert "WARN" not in report.summary_line()

    def test_summary_line_is_ascii(self) -> None:
        _, report = run(_sc_spec(5, 5), max_lap_removal_fraction=0.05)
        line = replace(report, race_name="São Paulo Grand Prix").summary_line()
        line.encode("ascii")
        assert "Sao Paulo" in line
        assert "EXCLUDED" in line

    def test_to_dict_is_json_serialisable(self) -> None:
        _, report = run()
        assert json.loads(json.dumps(report.to_dict()))["round"] == 1

    def test_empty_laps_raise(self) -> None:
        data = build()
        with pytest.raises(CleaningError, match="empty"):
            apply_cleaning_rules(replace(data, laps=data.laps.iloc[0:0]), Settings(), LOG)


# ---------------------------------------------------------------------------
# clean_season
# ---------------------------------------------------------------------------


@pytest.fixture()
def fixture_data(settings: Settings) -> Settings:
    from tests.conftest import FIXTURE_DIR

    shutil.copytree(FIXTURE_DIR / "raw", settings.data_dir / "raw")
    return settings


class TestCleanSeason:
    def test_writes_clean_files_and_report(self, fixture_data: Settings) -> None:
        result = clean_season(2024, fixture_data, LOG)
        assert [r.round_num for r in result.reports] == [1, 2, 21]
        assert not result.failed
        for rnd in (1, 2, 21):
            assert clean_laps_path(fixture_data.data_dir, 2024, rnd).exists()
        report = json.loads(cleaning_report_path(fixture_data.data_dir, 2024).read_text("utf-8"))
        assert report["config_hash"] == fixture_data.config_hash()
        assert len(report["rounds"]) == 3

    def test_rerun_is_byte_identical(self, fixture_data: Settings) -> None:
        path = cleaning_report_path(fixture_data.data_dir, 2024)
        clean_season(2024, fixture_data, LOG)
        first = path.read_bytes()
        clean_season(2024, fixture_data, LOG)
        assert path.read_bytes() == first

    def test_round_with_missing_raw_file_fails_and_leaves_no_clean_file(
        self, fixture_data: Settings
    ) -> None:
        clean_season(2024, fixture_data, LOG)
        raw_table_path(fixture_data.data_dir, 2024, 2, "intervals").unlink()
        result = clean_season(2024, fixture_data, LOG)
        assert 2 in result.failed
        assert not clean_laps_path(fixture_data.data_dir, 2024, 2).exists()
        assert [r.round_num for r in result.reports] == [1, 21]

    def test_programming_errors_propagate(
        self, fixture_data: Settings, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # Only data problems become "failed rounds"; a bug must not be hidden.
        import tyresim.data.clean as clean_mod

        def broken(*_a: object, **_k: object) -> None:
            raise KeyError("misspelled_column")

        monkeypatch.setattr(clean_mod, "apply_cleaning_rules", broken)
        with pytest.raises(KeyError, match="misspelled_column"):
            clean_season(2024, fixture_data, LOG)

    def test_corrupt_raw_file_fails_only_that_round(self, fixture_data: Settings) -> None:
        raw_table_path(fixture_data.data_dir, 2024, 2, "weather").write_bytes(b"not parquet")
        result = clean_season(2024, fixture_data, LOG)
        assert set(result.failed) == {2}
        assert [r.round_num for r in result.reports] == [1, 21]

    def test_raw_schema_violation_fails_only_that_round(self, fixture_data: Settings) -> None:
        path = raw_table_path(fixture_data.data_dir, 2024, 1, "weather")
        pd.read_parquet(path).drop(columns=["rainfall"]).to_parquet(path, index=False)
        result = clean_season(2024, fixture_data, LOG)
        assert "schema validation failed" in result.failed[1]

    def test_corrupt_manifest_raises_cleaning_error(self, fixture_data: Settings) -> None:
        from tyresim.data.io import manifest_path

        manifest_path(fixture_data.data_dir, 2024).write_text("{not json", encoding="utf-8")
        with pytest.raises(CleaningError, match="cannot read"):
            clean_season(2024, fixture_data, LOG)

    def test_stale_clean_files_are_removed(self, fixture_data: Settings) -> None:
        stale = clean_laps_path(fixture_data.data_dir, 2024, 9)
        stale.parent.mkdir(parents=True)
        stale.write_bytes(b"old")
        clean_season(2024, fixture_data, LOG)
        assert not stale.exists()

    def test_missing_manifest_raises(self, settings: Settings) -> None:
        with pytest.raises(CleaningError, match="tyresim ingest"):
            clean_season(2024, settings, LOG)

    def test_manifest_without_ok_rounds_raises(self, fixture_data: Settings) -> None:
        from tyresim.data.io import manifest_path

        path = manifest_path(fixture_data.data_dir, 2024)
        manifest = json.loads(path.read_text("utf-8"))
        for r in manifest["rounds"]:
            r["status"] = "failed"
            r["reason"] = "retries exhausted"
            r["session_key"] = None
        path.write_text(json.dumps(manifest), encoding="utf-8")
        with pytest.raises(CleaningError, match="no successfully ingested"):
            clean_season(2024, fixture_data, LOG)

    def test_old_manifest_schema_raises(self, fixture_data: Settings) -> None:
        from tyresim.data.io import manifest_path

        path = manifest_path(fixture_data.data_dir, 2024)
        manifest = json.loads(path.read_text("utf-8"))
        manifest["schema_version"] = 1
        path.write_text(json.dumps(manifest), encoding="utf-8")
        with pytest.raises(CleaningError, match="schema_version"):
            clean_season(2024, fixture_data, LOG)


def test_round_data_load_reads_all_tables(fixture_data: Settings) -> None:
    data = RoundData.load(fixture_data.data_dir, 2024, 1)
    assert len(data.laps) == 1129
    assert len(data.pits) == 43
