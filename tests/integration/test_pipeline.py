"""
Integration test: clean the committed real-data fixtures end to end.

Fixtures (tests/fixtures/raw/2024, from OpenF1 via `tyresim ingest`):
  r01 Bahrain 2024       dry, no Safety Car (local yellows only)
  r02 Saudi Arabia 2024  dry, Safety Car laps 7-9 (Stroll stopped at turn 23)
  r21 São Paulo 2024     wet (intermediates + rain), VSC, SC and a red flag

Runs in CI: committed files only, no network.
"""

from __future__ import annotations

import shutil

import pandas as pd
import pytest
import structlog

from tests.conftest import FIXTURE_DIR
from tyresim.config import Settings
from tyresim.data.clean import CleaningReport, RoundData, apply_cleaning_rules, clean_season
from tyresim.data.io import clean_laps_path, read_parquet
from tyresim.data.schemas import validate_clean_laps

LOG = structlog.get_logger("test")
pytestmark = pytest.mark.integration


def test_committed_manifest_matches_fixture_files() -> None:
    # Guards against re-writing a fixture (e.g. recompressing it) without
    # regenerating the manifest's sha256s / content_hash.
    from tyresim.data.ingest import Manifest, scan_raw_files

    manifest = Manifest.load(FIXTURE_DIR, 2024)
    assert manifest.files == scan_raw_files(FIXTURE_DIR, 2024)


@pytest.fixture(scope="module")
def cleaned(
    tmp_path_factory: pytest.TempPathFactory,
) -> dict[int, tuple[pd.DataFrame, CleaningReport]]:
    raw = FIXTURE_DIR / "raw" / "2024"
    assert (raw / "manifest.json").exists(), "committed fixtures are missing"
    data_dir = tmp_path_factory.mktemp("data")
    shutil.copytree(FIXTURE_DIR / "raw", data_dir / "raw")
    cfg = Settings(data_dir=data_dir)
    result = clean_season(2024, cfg, LOG)
    assert not result.failed
    return {
        r.round_num: (read_parquet(clean_laps_path(data_dir, 2024, r.round_num)), r)
        for r in result.reports
    }


def _cars_flagged_on(laps: pd.DataFrame, lap: int, flag: str) -> int:
    return int(laps.loc[laps["lap_number"] == lap, flag].sum())


def test_all_rounds_clean_without_dropping_rows(cleaned: dict) -> None:
    raw_counts = {1: 1129, 2: 902, 21: 1137}
    for rnd, (laps, report) in cleaned.items():
        assert len(laps) == raw_counts[rnd] == report.total_laps
        validate_clean_laps(laps)


class TestBahrain:
    def test_dry_green_race_is_kept(self, cleaned: dict) -> None:
        laps, report = cleaned[1]
        assert not report.race_excluded
        assert report.total_removed_pct < 0.5
        assert laps["is_clean"].sum() > 500

    def test_leader_is_not_in_traffic(self, cleaned: dict) -> None:
        # Regression: OpenF1 reports the leader's interval as 0.0. Verstappen led
        # all race; his laps must not be flagged as traffic.
        laps, _ = cleaned[1]
        assert laps.loc[laps["driver_number"] == 1, "flag_traffic"].sum() == 0

    def test_traffic_agrees_with_raw_interval_samples(self, cleaned: dict) -> None:
        # Independent of the implementation: read the raw 4 s interval samples
        # inside each lap's time window and check the flag agrees with laps whose
        # samples are ALL clearly close (< 1.0 s) or ALL clearly free (> 3.0 s).
        laps, _ = cleaned[1]
        iv = read_parquet(FIXTURE_DIR / "raw" / "2024" / "r01" / "intervals.parquet")
        iv["gap"] = pd.to_numeric(iv["interval"], errors="coerce")
        close = free = 0
        for row in laps.dropna(subset=["lap_time_s", "date_start"]).itertuples():
            end = row.date_start + pd.Timedelta(row.lap_time_s, unit="s")
            gaps = iv.loc[
                (iv["driver_number"] == row.driver_number)
                & (iv["date"] >= row.date_start)
                & (iv["date"] < end),
                "gap",
            ].dropna()
            gaps = gaps[gaps > 0]
            if len(gaps) >= 10 and (gaps < 1.0).all():
                assert row.flag_traffic, f"car {row.driver_number} lap {row.lap_number}"
                close += 1
            elif len(gaps) >= 10 and (gaps > 3.0).all():
                assert not row.flag_traffic, f"car {row.driver_number} lap {row.lap_number}"
                free += 1
        assert close > 20
        assert free > 100

    def test_every_pit_stop_flagged_both_ways(self, cleaned: dict) -> None:
        laps, report = cleaned[1]
        assert laps["flag_inlap"].sum() == 43
        assert laps["flag_outlap"].sum() == 43
        assert report.diagnostics["pit_record_mismatches"] == 0

    def test_no_neutralisation(self) -> None:
        data = RoundData.load(FIXTURE_DIR, 2024, 1)
        laps, _ = apply_cleaning_rules(data, Settings(track_status_include_yellow=False), LOG)
        assert not laps["flag_track_status"].any()

    def test_dry_and_every_lap_has_a_compound(self, cleaned: dict) -> None:
        laps, report = cleaned[1]
        assert not laps["flag_non_dry"].any()
        assert set(laps["compound"].dropna()) == {"SOFT", "HARD"}
        assert report.diagnostics["deleted_messages_unmatched"] == 0
        assert laps["flag_deleted"].sum() > 0  # track-limit deletions are real now


class TestSaudiArabia:
    def test_safety_car_laps_flagged_for_the_field(self) -> None:
        data = RoundData.load(FIXTURE_DIR, 2024, 2)
        laps, _ = apply_cleaning_rules(data, Settings(track_status_include_yellow=False), LOG)
        for lap in (7, 8, 9):
            assert _cars_flagged_on(laps, lap, "flag_track_status") >= 15, f"lap {lap}"
        assert _cars_flagged_on(laps, 20, "flag_track_status") == 0

    def test_dry(self, cleaned: dict) -> None:
        laps, _ = cleaned[2]
        assert not laps["flag_non_dry"].any()

    def test_leader_traffic_only_while_following_norris(self, cleaned: dict) -> None:
        # Verstappen led Saudi 2024 except while Norris (not yet pitted) led
        # around the Safety Car; real traffic laps sit in that spell only.
        laps, _ = cleaned[2]
        leader_traffic = laps.loc[(laps["driver_number"] == 1) & laps["flag_traffic"], "lap_number"]
        assert 0 < len(leader_traffic) <= 6
        assert leader_traffic.between(7, 15).all()

    def test_kept_despite_heavy_traffic(self, cleaned: dict) -> None:
        # Jeddah DRS trains remove many laps, but only disruption (ADR 0002)
        # counts towards exclusion, so the race keeps its free-air laps.
        laps, report = cleaned[2]
        assert report.disruption_pct < 0.5
        assert not report.race_excluded
        assert laps["is_clean"].sum() > 300


class TestSaoPaulo:
    def test_wet_race_fully_flagged_and_excluded(self, cleaned: dict) -> None:
        laps, report = cleaned[21]
        assert laps["flag_non_dry"].all()
        assert report.race_excluded
        assert not laps["is_clean"].any()
        assert report.diagnostics["wet_compound_used"] == 1
        assert report.diagnostics["rain_samples_during_race"] >= 3
        assert set(laps["compound"].dropna()) == {"INTER", "WET"}

    def test_vsc_sc_red_flag_sequence(self) -> None:
        # Race control, 2024 São Paulo: VSC on lap 28, SC from lap 30 turning
        # into a red flag on lap 32, restart on lap 33, second SC laps 39-42.
        # Each neutralisation also flags the restart lap after it (34 and 43).
        data = RoundData.load(FIXTURE_DIR, 2024, 21)
        laps, report = apply_cleaning_rules(data, Settings(track_status_include_yellow=False), LOG)
        assert report.diagnostics["track_status_windows"] == 3
        assert report.diagnostics["unclosed_neutralisations"] == 0
        assert report.diagnostics["orphan_sc_endings"] == 0
        neutralised = laps["lap_number"].isin([*range(28, 35), *range(39, 44)])
        timed = neutralised & ~laps["flag_missing_data"]
        assert laps.loc[timed, "flag_track_status"].all()
        # Three laps have no lap time (Colapinto's crash on lap 31, which
        # brought out the red flag, Hulkenberg's lap 31, and Sainz's crash on
        # lap 39, which caused the second SC), so they can't be placed in a
        # window; flag_missing_data removes them instead.
        assert (
            laps.loc[neutralised, "flag_track_status"] | laps.loc[neutralised, "flag_missing_data"]
        ).all()
        missed = laps.loc[neutralised & ~laps["flag_track_status"], ["driver_number", "lap_number"]]
        assert sorted(map(tuple, missed.to_numpy().tolist())) == [(27, 31), (43, 31), (55, 39)]
        for lap in (*range(2, 27), *range(35, 39), *range(44, 70)):
            assert _cars_flagged_on(laps, lap, "flag_track_status") == 0, f"lap {lap}"
