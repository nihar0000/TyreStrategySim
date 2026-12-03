"""Unit tests for src/tyresim/data/ingest.py (no network: sessions and clients are faked)."""

from __future__ import annotations

import json
from datetime import UTC, date, datetime
from typing import Any

import pandas as pd
import pandera.errors
import pytest
import requests
import structlog

from tyresim.config import Settings
from tyresim.data.ingest import (
    HttpClient,
    IngestError,
    JolpicaClient,
    Manifest,
    OpenF1Client,
    RoundMeta,
    ScheduleEntry,
    UnknownRoundError,
    build_laps_df,
    build_results_df,
    build_stints_df,
    build_weather_df,
    check_results_cover_laps,
    fetch_results,
    ingest_results,
    ingest_season,
    match_session,
    normalise_compound,
)
from tyresim.data.io import manifest_path, raw_table_path
from tyresim.data.schemas import RAW_TABLES, validate_raw

LOG = structlog.get_logger("test")

# ---------------------------------------------------------------------------
# Fake HTTP layer
# ---------------------------------------------------------------------------


class FakeResponse:
    def __init__(
        self, status: int = 200, body: Any = None, headers: dict[str, str] | None = None
    ) -> None:
        self.status_code = status
        self._body = body
        self.headers = headers or {}
        self.text = str(body)

    def json(self) -> Any:
        if isinstance(self._body, Exception):
            raise self._body
        return self._body


class FakeSession:
    """Returns queued responses (or raises queued exceptions) in order."""

    def __init__(self, *responses: FakeResponse | Exception) -> None:
        self.queue = list(responses)
        self.calls: list[tuple[str, dict[str, Any] | None]] = []
        self.closed = False

    def get(self, url: str, params: dict[str, Any] | None = None, timeout: float = 0) -> Any:
        self.calls.append((url, params))
        item = self.queue.pop(0)
        if isinstance(item, Exception):
            raise item
        return item

    def close(self) -> None:
        self.closed = True


def make_http(
    *responses: FakeResponse | Exception, retries: int = 3
) -> tuple[HttpClient, list[float]]:
    sleeps: list[float] = []
    http = HttpClient(
        "https://api.example",
        delay_s=0.5,
        max_retries=retries,
        timeout_s=5,
        backoff_base_s=2,
        max_backoff_s=10,
        log=LOG,
        sleep=sleeps.append,
    )
    http._session = FakeSession(*responses)  # type: ignore[assignment]
    return http, sleeps


class TestHttpClient:
    def test_success_returns_json_and_paces(self) -> None:
        http, sleeps = make_http(FakeResponse(200, [1, 2]))
        assert http.get_json("laps", {"session_key": 1}) == [1, 2]
        assert sleeps == [0.5]

    def test_retries_on_429_then_succeeds(self) -> None:
        http, sleeps = make_http(FakeResponse(429), FakeResponse(503), FakeResponse(200, {"ok": 1}))
        assert http.get_json("x") == {"ok": 1}
        assert sleeps == [1, 2, 0.5]  # backoff 2**0, 2**1, then pacing delay

    def test_retry_after_header_is_honoured_and_capped(self) -> None:
        http, sleeps = make_http(
            FakeResponse(429, headers={"Retry-After": "7"}),
            FakeResponse(429, headers={"Retry-After": "120"}),
            FakeResponse(200, []),
        )
        http.get_json("x")
        assert sleeps[:2] == [7.0, 10.0]

    @pytest.mark.parametrize("header", ["-5", "nan", "Wed, 21 Oct 2015 07:28:00 GMT"])
    def test_bad_retry_after_falls_back_safely(self, header: str) -> None:
        http, sleeps = make_http(
            FakeResponse(429, headers={"Retry-After": header}), FakeResponse(200, [])
        )
        http.get_json("x")
        assert 0 <= sleeps[0] <= 10

    def test_exhausted_retries_raise_instead_of_returning_empty(self) -> None:
        http, _ = make_http(FakeResponse(503), FakeResponse(503), FakeResponse(503))
        with pytest.raises(IngestError) as info:
            http.get_json("x")
        assert info.value.status == 503
        assert info.value.attempts == 3

    def test_connection_error_is_retried(self) -> None:
        http, _ = make_http(requests.ConnectionError("down"), FakeResponse(200, [1]))
        assert http.get_json("x") == [1]

    def test_timeouts_exhaust_to_ingest_error(self) -> None:
        http, _ = make_http(requests.Timeout(), requests.Timeout(), retries=2)
        with pytest.raises(IngestError, match="retries exhausted"):
            http.get_json("x")

    def test_other_4xx_fails_fast(self) -> None:
        http, _ = make_http(FakeResponse(400, "bad request"))
        with pytest.raises(IngestError) as info:
            http.get_json("x")
        assert info.value.status == 400
        assert len(http._session.calls) == 1  # type: ignore[attr-defined]

    def test_404_is_none_only_when_allowed(self) -> None:
        no_results = {"detail": "No results found."}
        http, _ = make_http(FakeResponse(404, no_results), FakeResponse(404, no_results))
        assert http.get_json("x", not_found_ok=True) is None
        with pytest.raises(IngestError):
            http.get_json("x")

    @pytest.mark.parametrize("body", [None, {"detail": "Not Found"}, "<html>gone</html>"])
    def test_other_404s_raise_even_when_allowed(self, body: object) -> None:
        # A renamed endpoint or wrong base URL must not look like "no rows".
        http, _ = make_http(FakeResponse(404, body))
        with pytest.raises(IngestError) as info:
            http.get_json("pit", not_found_ok=True)
        assert info.value.status == 404

    def test_dropped_body_transfer_is_retried(self) -> None:
        http, _ = make_http(
            requests.exceptions.ChunkedEncodingError("connection reset"), FakeResponse(200, [1])
        )
        assert http.get_json("x") == [1]

    def test_invalid_json_raises(self) -> None:
        http, _ = make_http(FakeResponse(200, ValueError("no json")))
        with pytest.raises(IngestError, match="JSON"):
            http.get_json("x")

    def test_unexpected_request_exception_raises(self) -> None:
        http, _ = make_http(requests.exceptions.InvalidURL("bad"))
        with pytest.raises(IngestError, match="request failed"):
            http.get_json("x")

    def test_context_manager_closes_session(self) -> None:
        http, _ = make_http()
        with http:
            pass
        assert http._session.closed  # type: ignore[attr-defined]


# ---------------------------------------------------------------------------
# API clients
# ---------------------------------------------------------------------------


def _races(*rounds: int) -> list[dict[str, str]]:
    return [{"round": str(r), "raceName": f"GP {r}", "date": f"2024-03-{r:02d}"} for r in rounds]


class TestJolpicaClient:
    def test_schedule_paginates_to_total(self) -> None:
        page1 = {"MRData": {"total": "3", "RaceTable": {"Races": _races(1, 2)}}}
        page2 = {"MRData": {"total": "3", "RaceTable": {"Races": _races(3)}}}
        http, _ = make_http(FakeResponse(200, page1), FakeResponse(200, page2))
        schedule = JolpicaClient(http, page_size=2).get_schedule(2024)
        assert [e.round for e in schedule] == [1, 2, 3]
        assert schedule[0].race_date == date(2024, 3, 1)
        offsets = [p["offset"] for _, p in http._session.calls]  # type: ignore[attr-defined]
        assert offsets == [0, 2]

    def test_malformed_schedule_entry_raises(self) -> None:
        page = {"MRData": {"total": "1", "RaceTable": {"Races": [{"round": "1", "date": "x"}]}}}
        http, _ = make_http(FakeResponse(200, page))
        with pytest.raises(IngestError, match="malformed Jolpica"):
            JolpicaClient(http, page_size=2).get_schedule(2024)

    def test_incomplete_schedule_raises(self) -> None:
        page1 = {"MRData": {"total": "3", "RaceTable": {"Races": _races(1, 2)}}}
        page2 = {"MRData": {"total": "3", "RaceTable": {"Races": []}}}
        http, _ = make_http(FakeResponse(200, page1), FakeResponse(200, page2))
        with pytest.raises(IngestError, match="incomplete"):
            JolpicaClient(http, page_size=2).get_schedule(2024)


class TestOpenF1Client:
    def test_404_means_no_rows(self) -> None:
        http, _ = make_http(FakeResponse(404, {"detail": "No results found."}))
        assert OpenF1Client(http).get("laps", 1) == []

    def test_non_list_body_raises(self) -> None:
        http, _ = make_http(FakeResponse(200, {"detail": "weird"}))
        with pytest.raises(IngestError, match="expected a list"):
            OpenF1Client(http).get("laps", 1)


class TestMatchSession:
    SESSIONS = [
        {"session_key": 1, "date_start": "2024-03-02T15:00:00+00:00", "is_cancelled": False},
        {"session_key": 2, "date_start": "2024-11-24T06:00:00+00:00", "is_cancelled": False},
        {"session_key": 3, "date_start": "2024-04-21T07:00:00+00:00", "is_cancelled": True},
    ]

    def test_exact_date(self) -> None:
        assert match_session(self.SESSIONS, date(2024, 3, 2), 1) == 1

    def test_night_race_utc_date_differs(self) -> None:
        # Las Vegas 2024: Jolpica local date 2024-11-23, OpenF1 UTC 2024-11-24.
        assert match_session(self.SESSIONS, date(2024, 11, 23), 1) == 2
        assert match_session(self.SESSIONS, date(2024, 11, 23), 0) is None

    def test_cancelled_sessions_ignored(self) -> None:
        assert match_session(self.SESSIONS, date(2024, 4, 21), 1) is None

    def test_malformed_session_record_raises(self) -> None:
        bad = [{"session_key": 1, "date_start": "not-a-date"}]
        with pytest.raises(IngestError, match="malformed OpenF1 session"):
            match_session(bad, date(2024, 3, 2), 1)

    def test_ambiguous_match_raises(self) -> None:
        sessions = [
            {"session_key": 1, "date_start": "2024-03-01T15:00:00+00:00"},
            {"session_key": 2, "date_start": "2024-03-03T15:00:00+00:00"},
        ]
        with pytest.raises(IngestError, match="ambiguous"):
            match_session(sessions, date(2024, 3, 2), 1)


# ---------------------------------------------------------------------------
# Builders
# ---------------------------------------------------------------------------

META = RoundMeta(season=2024, round=1, race_name="GP 1", session_key=11)


class TestBuilders:
    @pytest.mark.parametrize(
        ("raw", "expected"),
        [
            ("INTERMEDIATE", "INTER"),
            ("soft", "SOFT"),
            ("WET", "WET"),
            (None, None),
            ("TEST_UNKNOWN", None),
            ("UNKNOWN", None),
        ],
    )
    def test_normalise_compound(self, raw: str | None, expected: str | None) -> None:
        assert normalise_compound(raw) == expected

    def test_unrecognised_compound_raises(self) -> None:
        with pytest.raises(IngestError, match="SUPERSOFT"):
            normalise_compound("SUPERSOFT")

    def test_laps_keep_missing_lap_time_as_nan(self) -> None:
        df = build_laps_df(_lap_records(driver=1, n=3, missing={2}), META)
        assert len(df) == 3
        assert df["lap_time_s"].isna().tolist() == [False, True, False]

    @pytest.mark.parametrize("value", [None, 2, "yes"])
    def test_rainfall_must_be_zero_or_one(self, value: object) -> None:
        records = [{"date": "2024-03-02T15:00:00+00:00", "rainfall": value}]
        if value is None:
            df = build_weather_df(records, META)
            assert df["rainfall"].dtype == object  # rejected by the schema at ingest
        else:
            with pytest.raises(ValueError, match="rainfall"):
                build_weather_df(records, META)

    def test_open_stint_end_is_imputed_from_last_lap(self) -> None:
        laps = build_laps_df(_lap_records(driver=1, n=10), META)
        stints = [
            {
                "driver_number": 1,
                "stint_number": 1,
                "compound": "SOFT",
                "lap_start": 1,
                "lap_end": 6,
                "tyre_age_at_start": 0,
            },
            {
                "driver_number": 1,
                "stint_number": 2,
                "compound": "HARD",
                "lap_start": 7,
                "lap_end": None,
                "tyre_age_at_start": None,
            },
        ]
        df = build_stints_df(stints, META, laps)
        assert df["lap_end"].tolist() == [6, 10]
        assert df["lap_end_imputed"].tolist() == [False, True]
        assert pd.isna(df["tyre_age_at_start"].iloc[1])


# ---------------------------------------------------------------------------
# ingest_season with fake clients
# ---------------------------------------------------------------------------

T0 = datetime(2024, 3, 2, 15, 0, tzinfo=UTC)


def _lap_records(driver: int, n: int, missing: set[int] | None = None) -> list[dict[str, Any]]:
    missing = missing or set()
    return [
        {
            "driver_number": driver,
            "lap_number": lap,
            "lap_duration": None if lap in missing else 90.0 + lap * 0.01,
            "date_start": (T0 + pd.Timedelta(90 * (lap - 1), unit="s")).isoformat(),
            "is_pit_out_lap": lap == 4,
            "duration_sector_1": 30.0,
            "duration_sector_2": 30.0,
            "duration_sector_3": 30.0,
            "st_speed": 300.0,
        }
        for lap in range(1, n + 1)
    ]


def openf1_records(n_laps: int = 6) -> dict[str, list[dict[str, Any]]]:
    laps = _lap_records(1, n_laps) + _lap_records(2, n_laps)
    return {
        "laps": laps,
        "stints": [
            {
                "driver_number": d,
                "stint_number": s,
                "compound": c,
                "lap_start": a,
                "lap_end": b,
                "tyre_age_at_start": 0,
            }
            for d in (1, 2)
            for s, c, a, b in ((1, "SOFT", 1, 3), (2, "HARD", 4, n_laps))
        ],
        "pit": [
            {
                "driver_number": d,
                "lap_number": 3,
                "date": T0.isoformat(),
                "pit_duration": 22.0,
                "lane_duration": 22.0,
                "stop_duration": None,
            }
            for d in (1, 2)
        ],
        "intervals": [
            {"driver_number": 2, "date": T0.isoformat(), "interval": 3.2, "gap_to_leader": 3.2},
            {
                "driver_number": 2,
                "date": T0.isoformat(),
                "interval": "+1 LAP",
                "gap_to_leader": "+1 LAP",
            },
        ],
        "race_control": [
            {
                "date": T0.isoformat(),
                "lap_number": 1,
                "category": "SessionStatus",
                "flag": None,
                "scope": None,
                "sector": None,
                "driver_number": None,
                "message": "SESSION STARTED",
            },
        ],
        "weather": [
            {
                "date": T0.isoformat(),
                "rainfall": 0,
                "air_temperature": 20.0,
                "track_temperature": 30.0,
            },
        ],
    }


class FakeJolpica:
    """Schedule, plus results per round (a round without results raises, as
    Jolpica does before it publishes them)."""

    def __init__(
        self,
        schedule: list[ScheduleEntry],
        results: dict[int, list[dict[str, Any]]] | None = None,
    ) -> None:
        self.schedule = schedule
        self.results = results or {}

    def get_schedule(self, season: int) -> list[ScheduleEntry]:
        return self.schedule

    def get_results(self, season: int, round_num: int) -> list[dict[str, Any]]:
        if round_num not in self.results:
            msg = f"Jolpica has no results for {season} round {round_num} yet"
            raise IngestError(msg)
        return self.results[round_num]


class FakeOpenF1:
    def __init__(self, per_session: dict[int, dict[str, Any]]) -> None:
        self.per_session = per_session

    def get_race_sessions(self, year: int) -> list[dict[str, Any]]:
        return [
            {"session_key": key, "date_start": f"2024-03-{key:02d}T15:00:00+00:00"}
            for key in self.per_session
        ]

    def get(self, endpoint: str, session_key: int) -> list[dict[str, Any]]:
        value = self.per_session[session_key][endpoint]
        if isinstance(value, Exception):
            raise value
        return list(value)


def entry(round_num: int) -> ScheduleEntry:
    return ScheduleEntry(
        round=round_num, race_name=f"GP {round_num}", race_date=date(2024, 3, round_num)
    )


def run_ingest(
    settings: Settings,
    sessions: dict[int, dict[str, Any]],
    rounds: list[int] | None = None,
    schedule_rounds: tuple[int, ...] | None = None,
    today: date = date(2024, 12, 31),
) -> Any:
    schedule = [entry(r) for r in (schedule_rounds or tuple(sessions))]
    return ingest_season(
        2024,
        rounds,
        settings,
        LOG,
        jolpica=FakeJolpica(schedule),  # type: ignore[arg-type]
        openf1=FakeOpenF1(sessions),  # type: ignore[arg-type]
        today=today,
    )


class TestIngestSeason:
    def test_writes_all_tables_and_manifest(self, settings: Settings) -> None:
        result = run_ingest(settings, {1: openf1_records(), 2: openf1_records()})
        assert result.n_ok == 2
        assert result.n_failed == 0
        for rnd in (1, 2):
            for table in RAW_TABLES:
                assert raw_table_path(settings.data_dir, 2024, rnd, table).exists()
        manifest = Manifest.load(settings.data_dir, 2024)
        assert manifest.ok_rounds() == [1, 2]
        assert len(manifest.files) == 12
        assert manifest.config_hash == settings.config_hash()

    def test_manifest_row_counts_match_files(self, settings: Settings) -> None:
        # Regression: every count used to be 0.
        run_ingest(settings, {1: openf1_records(n_laps=6)})
        rows = {f.path: f.rows for f in Manifest.load(settings.data_dir, 2024).files}
        assert rows["r01/laps.parquet"] == 12  # 2 drivers x 6 laps
        assert rows["r01/stints.parquet"] == 4
        for entry in Manifest.load(settings.data_dir, 2024).files:
            df = pd.read_parquet(settings.data_dir / "raw" / "2024" / entry.path)
            assert entry.rows == len(df) > 0

    def test_interval_text_kept_raw(self, settings: Settings) -> None:
        run_ingest(settings, {1: openf1_records()})
        df = pd.read_parquet(raw_table_path(settings.data_dir, 2024, 1, "intervals"))
        assert sorted(df["interval"]) == ["+1 LAP", "3.2"]

    def test_future_race_is_skipped(self, settings: Settings) -> None:
        result = run_ingest(
            settings, {1: openf1_records(), 5: openf1_records()}, today=date(2024, 3, 5)
        )
        statuses = {s.round: s.status for s in result.attempted}
        assert statuses == {1: "ok", 5: "skipped"}

    def test_schema_failure_marks_round_failed_and_writes_nothing(self, settings: Settings) -> None:
        bad = openf1_records()
        bad["laps"][0]["lap_number"] = 0  # violates lap_number >= 1
        result = run_ingest(settings, {1: openf1_records(), 2: bad})
        statuses = {s.round: s for s in result.attempted}
        assert statuses[1].status == "ok"
        assert statuses[2].status == "failed"
        assert "laps failed schema validation" in statuses[2].reason
        assert not raw_table_path(settings.data_dir, 2024, 2, "laps").exists()

    def test_empty_required_table_fails_round(self, settings: Settings) -> None:
        bad = openf1_records()
        bad["race_control"] = []
        result = run_ingest(settings, {1: bad})
        assert result.attempted[0].status == "failed"
        assert "race_control" in result.attempted[0].reason

    def test_http_failure_fails_round_and_continues(self, settings: Settings) -> None:
        bad = openf1_records()
        bad["intervals"] = IngestError("retries exhausted", status=429, attempts=4)
        result = run_ingest(settings, {1: bad, 2: openf1_records()})
        assert [s.status for s in result.attempted] == ["failed", "ok"]

    def test_unknown_compound_fails_round(self, settings: Settings) -> None:
        bad = openf1_records()
        bad["stints"][0]["compound"] = "HYPERSOFT"
        result = run_ingest(settings, {1: bad})
        assert result.attempted[0].status == "failed"
        assert "HYPERSOFT" in result.attempted[0].reason

    def test_no_matching_session_fails_round(self, settings: Settings) -> None:
        result = run_ingest(settings, {1: openf1_records()}, schedule_rounds=(1, 20))
        statuses = {s.round: s for s in result.attempted}
        assert statuses[20].status == "failed"
        assert "no OpenF1 race session" in statuses[20].reason

    def test_partial_reingest_keeps_other_rounds(self, settings: Settings) -> None:
        sessions = {1: openf1_records(), 2: openf1_records()}
        run_ingest(settings, sessions)
        result = run_ingest(settings, sessions, rounds=[2])
        assert [s.round for s in result.attempted] == [2]
        manifest = Manifest.load(settings.data_dir, 2024)
        assert manifest.ok_rounds() == [1, 2]
        assert {f.path.split("/")[0] for f in manifest.files} == {"r01", "r02"}

    def test_empty_pits_with_pit_out_laps_fails_round(self, settings: Settings) -> None:
        bad = openf1_records()
        bad["pit"] = []  # laps still show pit-out laps on lap 4
        result = run_ingest(settings, {1: bad})
        assert result.attempted[0].status == "failed"
        assert "/pit returned no stops" in result.attempted[0].reason

    @pytest.mark.parametrize("value", ["fast", "0,532", "LAP 1"])
    def test_unknown_interval_text_fails_round(self, settings: Settings, value: str) -> None:
        bad = openf1_records()
        bad["intervals"][0]["interval"] = value
        result = run_ingest(settings, {1: bad})
        assert result.attempted[0].status == "failed"
        assert "intervals failed schema validation" in result.attempted[0].reason

    @pytest.mark.parametrize("value", ["+2 LAPS", 1e-05, -0.1])
    def test_known_interval_formats_accepted(self, settings: Settings, value: object) -> None:
        records = openf1_records()
        records["intervals"][0]["interval"] = value
        assert run_ingest(settings, {1: records}).attempted[0].status == "ok"

    def test_missing_rainfall_fails_round(self, settings: Settings) -> None:
        bad = openf1_records()
        bad["weather"][0]["rainfall"] = None
        result = run_ingest(settings, {1: bad})
        assert result.attempted[0].status == "failed"
        assert "weather failed schema validation" in result.attempted[0].reason

    def test_write_failure_keeps_previous_files_and_round(
        self, settings: Settings, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        import tyresim.data.ingest as ingest_mod

        run_ingest(settings, {1: openf1_records()})
        before = {f.path: f.sha256 for f in Manifest.load(settings.data_dir, 2024).files}
        real_write = ingest_mod.write_parquet
        calls = {"n": 0}

        def fail_third(df: Any, path: Any) -> None:
            calls["n"] += 1
            if calls["n"] == 3:
                raise OSError("disk full")
            real_write(df, path)

        monkeypatch.setattr(ingest_mod, "write_parquet", fail_third)
        changed = openf1_records()
        changed["laps"][0]["lap_duration"] = 99.999
        result = run_ingest(settings, {1: changed})
        assert result.attempted[0].status == "failed"
        assert "disk full" in result.attempted[0].reason
        manifest = Manifest.load(settings.data_dir, 2024)
        assert {f.path: f.sha256 for f in manifest.files} == before  # nothing half-replaced
        assert manifest.ok_rounds() == [1]
        assert "disk full" in manifest.rounds[0].last_error
        leftovers = [p.name for p in (settings.data_dir / "raw" / "2024").iterdir()]
        assert sorted(leftovers) == ["manifest.json", "r01"]

    def test_unreadable_manifest_recovers_rounds_from_disk(self, settings: Settings) -> None:
        run_ingest(settings, {1: openf1_records(), 2: openf1_records()})
        manifest_path(settings.data_dir, 2024).write_text("{truncated", "utf-8")
        run_ingest(settings, {1: openf1_records(), 2: openf1_records()}, rounds=[2])
        manifest = Manifest.load(settings.data_dir, 2024)
        assert manifest.ok_rounds() == [1, 2]  # round 1 not forgotten
        r1 = next(r for r in manifest.rounds if r.round == 1)
        assert "recovered from files on disk" in r1.last_error
        assert r1.session_key is not None

    def test_corrupt_raw_file_raises_with_its_path(self, settings: Settings) -> None:
        run_ingest(settings, {1: openf1_records(), 2: openf1_records()})
        raw_table_path(settings.data_dir, 2024, 1, "weather").write_bytes(b"")
        with pytest.raises(IngestError, match=r"unreadable raw file .*weather\.parquet"):
            run_ingest(settings, {1: openf1_records(), 2: openf1_records()}, rounds=[2])

    def test_failed_reingest_keeps_previous_good_round(self, settings: Settings) -> None:
        run_ingest(settings, {1: openf1_records(), 2: openf1_records()})
        flaky = openf1_records()
        flaky["intervals"] = IngestError("retries exhausted", status=503, attempts=4)
        result = run_ingest(settings, {1: openf1_records(), 2: flaky}, rounds=[2])
        assert result.attempted[0].status == "failed"
        manifest = Manifest.load(settings.data_dir, 2024)
        assert manifest.ok_rounds() == [1, 2]
        r2 = next(r for r in manifest.rounds if r.round == 2)
        assert "retries exhausted" in r2.last_error
        assert r2.last_error_at is not None

    @pytest.mark.parametrize(
        ("table", "field", "value"),
        [
            ("laps", "lap_duration", "n/a"),
            ("stints", "lap_start", None),
            ("pit", "date", None),
        ],
    )
    def test_malformed_record_fails_only_that_round(
        self, settings: Settings, table: str, field: str, value: object
    ) -> None:
        bad = openf1_records()
        bad[table][0][field] = value
        result = run_ingest(settings, {1: openf1_records(), 2: bad})
        statuses = {s.round: s for s in result.attempted}
        assert statuses[1].status == "ok"
        assert statuses[2].status == "failed"
        # Either the builder rejects it or the schema does; both fail the round loudly.
        assert any(
            t in statuses[2].reason for t in ("malformed OpenF1 record", "schema validation")
        )
        assert Manifest.load(settings.data_dir, 2024).ok_rounds() == [1]

    def test_manifest_saved_even_if_run_crashes(
        self, settings: Settings, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        import tyresim.data.ingest as ingest_mod

        real = ingest_mod.ingest_round
        calls = {"n": 0}

        def crash_on_second(*args: Any, **kwargs: Any) -> Any:
            calls["n"] += 1
            if calls["n"] == 2:
                raise RuntimeError("unexpected")
            return real(*args, **kwargs)

        monkeypatch.setattr(ingest_mod, "ingest_round", crash_on_second)
        with pytest.raises(RuntimeError):
            run_ingest(settings, {1: openf1_records(), 2: openf1_records()})
        manifest = Manifest.load(settings.data_dir, 2024)
        assert manifest.ok_rounds() == [1]
        assert len(manifest.files) == 6

    @pytest.mark.parametrize("content", ['{"schema_version": 1}', "{truncated"])
    def test_reingest_repairs_old_or_corrupt_manifest(
        self, settings: Settings, content: str
    ) -> None:
        run_ingest(settings, {1: openf1_records()})
        manifest_path(settings.data_dir, 2024).write_text(content, "utf-8")
        result = run_ingest(settings, {1: openf1_records()})
        assert result.manifest.ok_rounds() == [1]
        assert Manifest.load(settings.data_dir, 2024).ok_rounds() == [1]

    def test_corrupt_manifest_raises_ingest_error(self, settings: Settings) -> None:
        run_ingest(settings, {1: openf1_records()})
        manifest_path(settings.data_dir, 2024).write_text('{"schema_version": 2}', "utf-8")
        with pytest.raises(IngestError, match="incomplete or invalid"):
            Manifest.load(settings.data_dir, 2024)

    def test_content_hash_is_deterministic(self, settings: Settings, tmp_path: Any) -> None:
        other = settings.with_overrides(data_dir=tmp_path / "other")
        a = run_ingest(settings, {1: openf1_records()})
        b = run_ingest(other, {1: openf1_records()})
        assert a.manifest.content_hash == b.manifest.content_hash

    def test_content_hash_changes_with_data(self, settings: Settings, tmp_path: Any) -> None:
        other = settings.with_overrides(data_dir=tmp_path / "other")
        changed = openf1_records()
        changed["laps"][0]["lap_duration"] = 99.999
        a = run_ingest(settings, {1: openf1_records()})
        b = run_ingest(other, {1: changed})
        assert a.manifest.content_hash != b.manifest.content_hash

    def test_unknown_requested_round_raises(self, settings: Settings) -> None:
        with pytest.raises(UnknownRoundError, match=r"\[9\]"):
            run_ingest(settings, {1: openf1_records()}, rounds=[9])

    def test_empty_schedule_raises(self, settings: Settings) -> None:
        with pytest.raises(IngestError, match="empty schedule"):
            ingest_season(
                2024,
                None,
                settings,
                LOG,
                jolpica=FakeJolpica([]),  # type: ignore[arg-type]
                openf1=FakeOpenF1({}),  # type: ignore[arg-type]
            )

    def test_skipped_attempt_does_not_overwrite_good_round(self, settings: Settings) -> None:
        run_ingest(settings, {1: openf1_records()})
        run_ingest(settings, {1: openf1_records()}, today=date(2024, 3, 1))  # race "not finished"
        r1 = Manifest.load(settings.data_dir, 2024).rounds[0]
        assert r1.status == "ok"
        assert r1.last_error == "skipped: race not finished"

    def test_edited_manifest_is_detected(self, settings: Settings) -> None:
        run_ingest(settings, {1: openf1_records()})
        path = manifest_path(settings.data_dir, 2024)
        data = json.loads(path.read_text("utf-8"))
        data["files"] = data["files"][1:]  # someone deleted an entry by hand
        path.write_text(json.dumps(data), "utf-8")
        with pytest.raises(IngestError, match="does not match its file list"):
            Manifest.load(settings.data_dir, 2024)

    def test_manifest_round_trips(self, settings: Settings) -> None:
        result = run_ingest(settings, {1: openf1_records()})
        loaded = Manifest.load(settings.data_dir, 2024)
        assert loaded == result.manifest
        assert manifest_path(settings.data_dir, 2024).read_text("utf-8").endswith("\n")


# ---------------------------------------------------------------------------
# Results (Jolpica classification)
# ---------------------------------------------------------------------------


def result_row(number: int, position: int, text: str | None = None, **extra: Any) -> dict[str, Any]:
    """One Jolpica result row as the API returns it (all values strings)."""
    return {
        "number": str(number),
        "position": str(position),
        "positionText": text or str(position),
        "status": extra.get("status", "Finished"),
        "laps": str(extra.get("laps", 6)),
        "grid": str(extra.get("grid", position)),
        "Driver": {"permanentNumber": str(extra.get("permanent", number))},
    }


def results_body(rows: list[dict[str, Any]], total: int | None = None) -> dict[str, Any]:
    races = [{"round": "1", "Results": rows}] if rows else []
    return {
        "MRData": {
            "total": str(len(rows) if total is None else total),
            "RaceTable": {"Races": races},
        }
    }


class TestResults:
    def test_get_results_returns_rows(self) -> None:
        http, _ = make_http(FakeResponse(200, results_body([result_row(1, 1), result_row(2, 2)])))
        assert len(JolpicaClient(http, page_size=100).get_results(2024, 1)) == 2

    @pytest.mark.parametrize("body", [results_body([]), {"MRData": {}}, [1, 2]])
    def test_no_results_raise(self, body: object) -> None:
        http, _ = make_http(FakeResponse(200, body))
        with pytest.raises(IngestError, match="no results"):
            JolpicaClient(http, page_size=100).get_results(2024, 1)

    def test_incomplete_results_raise(self) -> None:
        http, _ = make_http(FakeResponse(200, results_body([result_row(1, 1)], total=20)))
        with pytest.raises(IngestError, match="incomplete"):
            JolpicaClient(http, page_size=100).get_results(2024, 1)

    def test_uses_raced_number_not_permanent_number(self) -> None:
        # 2024: Verstappen raced #1, permanent number 3 (real data).
        df = build_results_df([result_row(1, 1, permanent=3)], 2024, 1)
        assert df["driver_number"].tolist() == [1]

    def test_builds_a_valid_table_sorted_by_position(self) -> None:
        rows = [result_row(2, 2), result_row(1, 1), result_row(3, 3, "R", status="Retired")]
        df = validate_raw("results", build_results_df(rows, 2024, 1))
        assert df["driver_number"].tolist() == [1, 2, 3]
        assert df["position_text"].tolist() == ["1", "2", "R"]

    def test_bad_position_text_fails_the_schema(self) -> None:
        df = build_results_df([result_row(1, 1, "retired")], 2024, 1)
        with pytest.raises(pandera.errors.SchemaErrors):
            validate_raw("results", df)

    def test_car_with_laps_but_no_result_raises(self) -> None:
        results = build_results_df([result_row(1, 1)], 2024, 1)
        laps = pd.DataFrame({"driver_number": [1, 2], "lap_number": [6, 6]})
        with pytest.raises(IngestError, match=r"cars \[2\]"):
            check_results_cover_laps(results, laps)

    def test_car_that_did_not_start_is_fine(self) -> None:
        results = build_results_df([result_row(1, 1), result_row(9, 20, "W")], 2024, 1)
        check_results_cover_laps(results, pd.DataFrame({"driver_number": [1], "lap_number": [6]}))

    def test_ingest_writes_results_when_published(self, settings: Settings) -> None:
        jolpica = FakeJolpica([entry(1), entry(2)], {1: [result_row(1, 1), result_row(2, 2)]})
        ingest_season(
            2024,
            None,
            settings,
            LOG,
            jolpica=jolpica,  # type: ignore[arg-type]
            openf1=FakeOpenF1({1: openf1_records(), 2: openf1_records()}),  # type: ignore[arg-type]
            today=date(2024, 12, 31),
        )
        assert raw_table_path(settings.data_dir, 2024, 1, "results").exists()
        # Round 2's results aren't published: the round is still written.
        assert not raw_table_path(settings.data_dir, 2024, 2, "results").exists()
        manifest = Manifest.load(settings.data_dir, 2024)
        assert manifest.ok_rounds() == [1, 2]
        assert {f.path: f.rows for f in manifest.files}["r01/results.parquet"] == 2

    def test_reingest_keeps_results(self, settings: Settings) -> None:
        jolpica = FakeJolpica([entry(1)], {1: [result_row(1, 1), result_row(2, 2)]})
        for _ in range(2):
            ingest_season(
                2024,
                None,
                settings,
                LOG,
                jolpica=jolpica,  # type: ignore[arg-type]
                openf1=FakeOpenF1({1: openf1_records()}),  # type: ignore[arg-type]
                today=date(2024, 12, 31),
            )
        assert raw_table_path(settings.data_dir, 2024, 1, "results").exists()

    def test_backfill_adds_results_without_touching_tables(self, settings: Settings) -> None:
        run_ingest(settings, {1: openf1_records(), 2: openf1_records()})
        laps_path = raw_table_path(settings.data_dir, 2024, 1, "laps")
        before = laps_path.read_bytes()
        jolpica = FakeJolpica([], {1: [result_row(1, 1), result_row(2, 2)]})
        out = ingest_results(2024, None, settings, LOG, jolpica=jolpica)  # type: ignore[arg-type]
        assert out.written == (1,)
        assert [r for r, _ in out.failed] == [2]
        assert laps_path.read_bytes() == before
        paths = {f.path for f in Manifest.load(settings.data_dir, 2024).files}
        assert "r01/results.parquet" in paths
        assert "r02/results.parquet" not in paths

    def test_backfill_refuses_rounds_not_ingested(self, settings: Settings) -> None:
        run_ingest(settings, {1: openf1_records()})
        with pytest.raises(UnknownRoundError):
            ingest_results(2024, [5], settings, LOG, jolpica=FakeJolpica([]))  # type: ignore[arg-type]

    def test_backfill_needs_a_manifest(self, settings: Settings) -> None:
        with pytest.raises(IngestError):
            ingest_results(2024, None, settings, LOG, jolpica=FakeJolpica([]))  # type: ignore[arg-type]


class _OneRace:
    """A Jolpica stand-in that returns fixed result rows for any round."""

    def __init__(self, rows: list[Any]) -> None:
        self.rows = rows

    def get_results(self, season: int, round_num: int) -> list[Any]:
        return self.rows


class TestResultsEdgeCases:
    """QA edge cases for the results table and the `--results-only` backfill."""

    @staticmethod
    def two_cars() -> list[dict[str, Any]]:
        return [result_row(1, 1), result_row(2, 2)]

    @pytest.mark.parametrize(
        "row",
        [
            {k: v for k, v in result_row(1, 1).items() if k != "grid"},  # missing key
            result_row(1, 1) | {"number": "x"},  # non-numeric car number
            result_row(1, 1) | {"position": None},
            result_row(1, 1) | {"laps": "6.0"},
            "not a dict",
        ],
    )
    def test_malformed_result_row_is_an_ingest_error(self, row: Any) -> None:
        jolpica = _OneRace([row, result_row(2, 2)])
        laps = pd.DataFrame({"driver_number": [1, 2], "lap_number": [6, 6]})
        with pytest.raises(IngestError, match="malformed Jolpica result"):
            fetch_results(2024, 1, jolpica, laps)  # type: ignore[arg-type]

    @pytest.mark.parametrize(
        "rows",
        [
            [result_row(1, 1, laps=-1), result_row(2, 2)],  # negative laps
            [result_row(1, 1), result_row(1, 2)],  # duplicate car number
        ],
    )
    def test_invalid_rows_fail_the_schema_as_ingest_error(self, rows: list[Any]) -> None:
        laps = pd.DataFrame({"driver_number": [1], "lap_number": [6]})
        with pytest.raises(IngestError, match="schema validation"):
            fetch_results(2024, 1, _OneRace(rows), laps)  # type: ignore[arg-type]

    def test_backfill_keeps_rounds_and_saves_a_loadable_manifest(self, settings: Settings) -> None:
        run_ingest(settings, {1: openf1_records(), 2: openf1_records()})
        before = Manifest.load(settings.data_dir, 2024)
        jolpica = FakeJolpica([], {1: self.two_cars(), 2: self.two_cars()})
        out = ingest_results(2024, None, settings, LOG, jolpica=jolpica)  # type: ignore[arg-type]
        after = Manifest.load(settings.data_dir, 2024)
        assert out.written == (1, 2)
        assert out.failed == ()
        assert after == out.manifest
        assert after.rounds == before.rounds  # statuses untouched
        assert after.content_hash != before.content_hash  # the new files count
        rows = {f.path: f.rows for f in after.files}
        assert rows["r01/results.parquet"] == rows["r02/results.parquet"] == 2

    def test_backfill_only_touches_requested_rounds(self, settings: Settings) -> None:
        run_ingest(settings, {1: openf1_records(), 2: openf1_records()})
        jolpica = FakeJolpica([], {1: self.two_cars(), 2: self.two_cars()})
        out = ingest_results(2024, [2], settings, LOG, jolpica=jolpica)  # type: ignore[arg-type]
        assert out.written == (2,)
        assert not raw_table_path(settings.data_dir, 2024, 1, "results").exists()

    def test_backfill_refuses_results_that_miss_a_car(self, settings: Settings) -> None:
        run_ingest(settings, {1: openf1_records()})
        jolpica = FakeJolpica([], {1: [result_row(1, 1)]})  # car 2 has laps
        out = ingest_results(2024, None, settings, LOG, jolpica=jolpica)  # type: ignore[arg-type]
        assert out.written == ()
        assert [r for r, _ in out.failed] == [1]
        assert "cars [2]" in out.failed[0][1]
        assert not raw_table_path(settings.data_dir, 2024, 1, "results").exists()

    def test_failed_backfill_refresh_keeps_previous_results(self, settings: Settings) -> None:
        run_ingest(settings, {1: openf1_records()})
        good = FakeJolpica([], {1: self.two_cars()})
        ingest_results(2024, None, settings, LOG, jolpica=good)  # type: ignore[arg-type]
        path = raw_table_path(settings.data_dir, 2024, 1, "results")
        before = path.read_bytes()
        out = ingest_results(2024, None, settings, LOG, jolpica=FakeJolpica([]))  # type: ignore[arg-type]
        assert [r for r, _ in out.failed] == [1]
        assert path.read_bytes() == before
        files = {f.path for f in Manifest.load(settings.data_dir, 2024).files}
        assert "r01/results.parquet" in files

    def test_backfill_with_corrupt_manifest_raises_ingest_error(self, settings: Settings) -> None:
        run_ingest(settings, {1: openf1_records()})
        manifest_path(settings.data_dir, 2024).write_text("{not json", "utf-8")
        jolpica = FakeJolpica([], {1: self.two_cars()})
        with pytest.raises(IngestError, match="cannot read"):
            ingest_results(2024, None, settings, LOG, jolpica=jolpica)  # type: ignore[arg-type]
        assert not raw_table_path(settings.data_dir, 2024, 1, "results").exists()

    def test_reingest_with_jolpica_down_keeps_previous_results(self, settings: Settings) -> None:
        jolpica = FakeJolpica([entry(1)], {1: self.two_cars()})
        for results in ({1: self.two_cars()}, {}):  # second run: transient Jolpica outage
            jolpica.results = results
            ingest_season(
                2024,
                None,
                settings,
                LOG,
                jolpica=jolpica,  # type: ignore[arg-type]
                openf1=FakeOpenF1({1: openf1_records()}),  # type: ignore[arg-type]
                today=date(2024, 12, 31),
            )
        assert raw_table_path(settings.data_dir, 2024, 1, "results").exists()

    def test_failed_results_refresh_is_reported_on_the_ok_round(self, settings: Settings) -> None:
        # The round is still written, but the CLI must not print a bare OK.
        result = ingest_season(
            2024,
            None,
            settings,
            LOG,
            jolpica=FakeJolpica([entry(1)], {}),  # type: ignore[arg-type]
            openf1=FakeOpenF1({1: openf1_records()}),  # type: ignore[arg-type]
            today=date(2024, 12, 31),
        )
        (status,) = result.attempted
        assert status.status == "ok"
        # Not last_error: that means "cleaned from older files" to `tyresim clean`.
        assert status.last_error == "" and status.last_error_at is None
        ((rnd, note),) = result.results_warnings
        assert rnd == 1
        assert "results not refreshed" in note and "no classification" in note

    def test_results_warning_says_when_the_old_classification_was_kept(
        self, settings: Settings
    ) -> None:
        jolpica = FakeJolpica([entry(1)], {1: self.two_cars()})
        kwargs = {
            "jolpica": jolpica,
            "openf1": FakeOpenF1({1: openf1_records()}),
            "today": date(2024, 12, 31),
        }
        first = ingest_season(2024, None, settings, LOG, **kwargs)  # type: ignore[arg-type]
        assert first.results_warnings == ()
        jolpica.results = {}  # transient Jolpica outage on the re-ingest
        second = ingest_season(2024, None, settings, LOG, **kwargs)  # type: ignore[arg-type]
        ((_, note),) = second.results_warnings
        assert "kept the previous classification" in note

    @pytest.mark.parametrize(
        "body",
        [
            {"MRData": {"total": "abc", "RaceTable": {"Races": [{"Results": [{"x": 1}]}]}}},
            {"MRData": {"total": "1", "RaceTable": []}},
            {"MRData": {"total": "1", "RaceTable": {"Races": ["not a race"]}}},
        ],
    )
    def test_malformed_results_body_raises_ingest_error(self, body: object) -> None:
        http, _ = make_http(FakeResponse(200, body))
        with pytest.raises(IngestError):
            JolpicaClient(http, page_size=100).get_results(2024, 1)

    def test_malformed_results_body_does_not_abort_the_round(self, settings: Settings) -> None:
        body = {"MRData": {"total": "abc", "RaceTable": {"Races": [{"Results": [{"x": 1}]}]}}}
        http, _ = make_http(FakeResponse(200, body))
        real = JolpicaClient(http, page_size=100)

        class Jolpica(FakeJolpica):
            def get_results(self, season: int, round_num: int) -> list[dict[str, Any]]:
                return real.get_results(season, round_num)

        ingest_season(
            2024,
            None,
            settings,
            LOG,
            jolpica=Jolpica([entry(1)]),  # type: ignore[arg-type]
            openf1=FakeOpenF1({1: openf1_records()}),  # type: ignore[arg-type]
            today=date(2024, 12, 31),
        )
        assert raw_table_path(settings.data_dir, 2024, 1, "laps").exists()


class TestResultsLapGuard:
    def test_classified_lap_counts_must_agree(self) -> None:
        # Cars 1 and 2 swapped between sources: car 1 has 6 OpenF1 laps but
        # Jolpica says its 3 laps; car 2 the other way round.
        results = build_results_df([result_row(1, 1, laps=3), result_row(2, 2, laps=6)], 2024, 1)
        laps = pd.DataFrame(
            {"driver_number": [1] * 6 + [2] * 3, "lap_number": [*range(1, 7), 1, 2, 3]}
        )
        with pytest.raises(IngestError, match="lap counts disagree"):
            check_results_cover_laps(results, laps)

    def test_one_lap_difference_and_unclassified_cars_are_fine(self) -> None:
        # Real cases: a retirement is one lap lower in Jolpica; a disqualified
        # car can show 0 Jolpica laps (2024 Sao Paulo car 27).
        results = build_results_df(
            [result_row(1, 1, laps=6), result_row(2, 2, laps=5), result_row(27, 3, "D", laps=0)],
            2024,
            1,
        )
        laps = pd.DataFrame(
            {
                "driver_number": [1] * 6 + [2] * 6 + [27] * 4,
                "lap_number": [*range(1, 7)] * 2 + [1, 2, 3, 4],
            }
        )
        check_results_cover_laps(results, laps)

    def test_previous_results_dropped_when_new_laps_disagree(self, settings: Settings) -> None:
        jolpica = FakeJolpica([entry(1)], {1: [result_row(1, 1), result_row(2, 2)]})
        run = dict(jolpica=jolpica, today=date(2024, 12, 31))
        ingest_season(2024, None, settings, LOG, openf1=FakeOpenF1({1: openf1_records()}), **run)  # type: ignore[arg-type]
        # Refresh with longer laps while Jolpica is down: the old results no
        # longer match (6 laps vs 9), so they are not carried over.
        jolpica.results = {}
        ingest_season(
            2024, None, settings, LOG, openf1=FakeOpenF1({1: openf1_records(n_laps=9)}), **run
        )  # type: ignore[arg-type]
        assert not raw_table_path(settings.data_dir, 2024, 1, "results").exists()

    def test_classified_car_without_openf1_laps_is_refused(self) -> None:
        # The reverse mismatch: Jolpica classifies a car OpenF1 never saw.
        results = build_results_df([result_row(1, 1), result_row(7, 2)], 2024, 1)
        laps = pd.DataFrame({"driver_number": [1] * 6, "lap_number": range(1, 7)})
        with pytest.raises(IngestError, match=r"\(7, 6, 0\)"):
            check_results_cover_laps(results, laps)

    def test_corrupt_previous_results_are_dropped_not_fatal(self, settings: Settings) -> None:
        jolpica = FakeJolpica([entry(1)], {1: [result_row(1, 1), result_row(2, 2)]})
        kwargs: dict[str, Any] = {"jolpica": jolpica, "today": date(2024, 12, 31)}
        ingest_season(2024, None, settings, LOG, openf1=FakeOpenF1({1: openf1_records()}), **kwargs)
        path = raw_table_path(settings.data_dir, 2024, 1, "results")
        path.write_bytes(b"not a parquet file")
        jolpica.results = {}  # Jolpica down on the refresh
        out = ingest_season(
            2024, None, settings, LOG, openf1=FakeOpenF1({1: openf1_records()}), **kwargs
        )
        assert out.n_ok == 1
        assert not path.exists()
        assert raw_table_path(settings.data_dir, 2024, 1, "laps").exists()
        files = {f.path for f in Manifest.load(settings.data_dir, 2024).files}
        assert "r01/results.parquet" not in files

    def test_results_list_that_is_not_a_list_means_no_results(self) -> None:
        body = {"MRData": {"total": "1", "RaceTable": {"Races": [{"Results": {"a": 1}}]}}}
        http, _ = make_http(FakeResponse(200, body))
        with pytest.raises(IngestError, match="no results"):
            JolpicaClient(http, page_size=100).get_results(2024, 1)

    def test_backfill_continues_past_a_round_with_bad_laps(self, settings: Settings) -> None:
        run_ingest(settings, {1: openf1_records(), 2: openf1_records()})
        # A readable parquet that lacks the laps columns (KeyError in the guard).
        pd.DataFrame({"x": [1]}).to_parquet(raw_table_path(settings.data_dir, 2024, 1, "laps"))
        two = [result_row(1, 1), result_row(2, 2)]
        jolpica = FakeJolpica([], {1: two, 2: two})
        out = ingest_results(2024, None, settings, LOG, jolpica=jolpica)  # type: ignore[arg-type]
        assert out.written == (2,)
        assert [r for r, _ in out.failed] == [1]
        assert out.failed[0][1].startswith("KeyError")
        files = {f.path for f in Manifest.load(settings.data_dir, 2024).files}
        assert "r02/results.parquet" in files
        assert "r01/results.parquet" not in files
