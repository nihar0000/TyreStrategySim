"""
Ingest raw F1 data from two free, unauthenticated APIs.

  - Jolpica F1 API (api.jolpi.ca): the race schedule only (round number,
    race name, local race date).
  - OpenF1 API (api.openf1.org, coverage 2023+): everything per race, keyed
    by driver_number:
      laps          lap times, approximate lap start time, pit-out flag
      stints        tyre compound per stint, first/last lap, tyre age
      pit           in-lap of each stop and pit-lane duration
      intervals     gap to the car ahead, sampled about every 4 s
      race_control  Safety Car / VSC / flags / deleted-lap messages
      weather       rainfall, sampled every minute

Why OpenF1 for nearly everything?
  It has the tyre compounds (Jolpica does not), and one source keyed by
  driver_number removes the cross-source driver-name mapping that used to
  silently drop pit stops. OpenF1 /pit stop counts were checked against
  Jolpica for three 2024 races and matched exactly (43, 19, 35).

Why fail loudly?
  Every table a round needs is validated against its pandera schema before
  anything is written. If any fetch or validation fails, none of that round's
  files are written and the round is recorded as failed in the manifest.
  HTTP errors raise IngestError after the configured retries instead of
  returning an empty result that would look like "no data".

Output (one directory per round, so a partial re-ingest can't clobber others):
  data/raw/{season}/r{NN}/{laps,stints,pits,intervals,race_control,weather}.parquet
  data/raw/{season}/manifest.json
"""

from __future__ import annotations

import hashlib
import json
import math
import shutil
import time
from dataclasses import dataclass
from datetime import UTC, date, datetime
from importlib.metadata import PackageNotFoundError, version
from typing import TYPE_CHECKING, Any, Literal, Self

import pandas as pd
import pandera.errors
import pyarrow as pa
import pyarrow.parquet as pq
import requests
from pydantic import (
    AwareDatetime,
    BaseModel,
    ConfigDict,
    Field,
    ValidationError,
    computed_field,
    model_validator,
)

from tyresim.data.io import (
    manifest_path,
    raw_round_dir,
    raw_season_dir,
    raw_table_path,
    read_parquet,
    round_dirname,
    write_parquet,
    write_text,
)
from tyresim.data.schemas import (
    AUX_TABLES,
    OPENF1_COMPOUND_MAP,
    RAW_TABLES,
    Compound,
    validate_raw,
)
from tyresim.logging import git_sha

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path
    from types import TracebackType

    import structlog

    from tyresim.config import Settings

MANIFEST_SCHEMA_VERSION: Literal[2] = 2
_RETRYABLE_STATUS = frozenset({429, 500, 502, 503, 504})
# Transport failures worth retrying: no connection, a timeout, or a connection
# dropped while the (multi-megabyte) body was being read.
_RETRYABLE_EXCEPTIONS = (
    requests.ConnectionError,
    requests.Timeout,
    requests.exceptions.ChunkedEncodingError,
    requests.exceptions.ContentDecodingError,
)
_HTTP_OK = 200
_HTTP_NOT_FOUND = 404

# A classified car's lap count may differ by this much between Jolpica and
# OpenF1 (observed: 0 for every classified car in 2024-2026). A data
# invariant, not a tuning knob, so it lives here rather than in config.
RESULTS_LAPS_TOLERANCE = 1


class IngestError(RuntimeError):
    """A request or a round could not be completed. Never swallowed silently."""

    def __init__(
        self, message: str, *, url: str = "", status: int | None = None, attempts: int = 0
    ) -> None:
        self.url = url
        self.status = status
        self.attempts = attempts
        details = ", ".join(
            part
            for part in (
                f"url={url}" if url else "",
                f"status={status}" if status is not None else "",
                f"attempts={attempts}" if attempts else "",
            )
            if part
        )
        super().__init__(f"{message} ({details})" if details else message)


class UnknownRoundError(ValueError):
    """A requested round is not in the season's schedule (a usage error)."""


# ---------------------------------------------------------------------------
# HTTP client
# ---------------------------------------------------------------------------


class HttpClient:
    """GET JSON with polite pacing, bounded retries and loud failure.

    Retries on 429, 500, 502, 503, 504, timeouts and connection errors, waiting for the
    server's Retry-After header when present, otherwise base ** attempt
    seconds (capped). Any other 4xx fails immediately, because retrying a bad
    request cannot help. After the last attempt it raises IngestError.
    """

    def __init__(
        self,
        base_url: str,
        *,
        delay_s: float,
        max_retries: int,
        timeout_s: float,
        backoff_base_s: float,
        max_backoff_s: float,
        log: structlog.BoundLogger,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self._base = base_url.rstrip("/")
        self._delay = delay_s
        self._retries = max_retries
        self._timeout = timeout_s
        self._backoff_base = backoff_base_s
        self._max_backoff = max_backoff_s
        self._log = log
        self._sleep = sleep
        self._session = requests.Session()
        self._session.headers["Accept"] = "application/json"

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self.close()

    def close(self) -> None:
        self._session.close()

    def _wait_for(self, attempt: int, resp: requests.Response | None) -> float:
        retry_after = resp.headers.get("Retry-After") if resp is not None else None
        if retry_after:
            try:
                wait = float(retry_after)
            except ValueError:
                wait = math.nan  # HTTP-date form; fall back to exponential backoff
            if math.isfinite(wait):
                return min(max(wait, 0.0), self._max_backoff)
        return float(min(self._backoff_base**attempt, self._max_backoff))

    def get_json(
        self, path: str, params: dict[str, Any] | None = None, *, not_found_ok: bool = False
    ) -> Any:
        """GET base_url/path and return the decoded JSON body.

        Args:
            not_found_ok: return None on an HTTP 404 whose body is OpenF1's
                {"detail": "No results found."} (its answer when a query
                matches nothing). Any other 404 (a renamed endpoint, a wrong
                base URL, an error page) still raises.
        """
        url = f"{self._base}/{path.lstrip('/')}"
        last_status: int | None = None
        for attempt in range(self._retries):
            resp: requests.Response | None = None
            try:
                resp = self._session.get(url, params=params, timeout=self._timeout)
            except _RETRYABLE_EXCEPTIONS as exc:
                last_status = None
                reason = type(exc).__name__
            except requests.RequestException as exc:
                raise IngestError(f"request failed: {exc}", url=url, attempts=attempt + 1) from exc
            else:
                last_status = resp.status_code
                if resp.status_code == _HTTP_OK:
                    self._sleep(self._delay)
                    try:
                        return resp.json()
                    except ValueError as exc:
                        raise IngestError(
                            "response is not valid JSON", url=url, status=resp.status_code
                        ) from exc
                if resp.status_code == _HTTP_NOT_FOUND and not_found_ok and _is_no_results(resp):
                    self._sleep(self._delay)
                    return None
                if resp.status_code not in _RETRYABLE_STATUS:
                    raise IngestError(
                        f"HTTP error: {resp.text[:200]!r}",
                        url=url,
                        status=resp.status_code,
                        attempts=attempt + 1,
                    )
                reason = f"HTTP {resp.status_code}"

            if attempt < self._retries - 1:
                wait = self._wait_for(attempt, resp)
                self._log.warning(
                    "http_retry", url=url, reason=reason, attempt=attempt + 1, wait_s=wait
                )
                self._sleep(wait)

        raise IngestError("retries exhausted", url=url, status=last_status, attempts=self._retries)


def _is_no_results(resp: requests.Response) -> bool:
    """True if a 404 is OpenF1's normal "query matched nothing" answer."""
    try:
        body = resp.json()
    except ValueError:
        return False
    return isinstance(body, dict) and "no results" in str(body.get("detail", "")).lower()


def jolpica_http(cfg: Settings, log: structlog.BoundLogger) -> HttpClient:
    """HTTP client configured for Jolpica from settings."""
    return HttpClient(
        cfg.jolpica_base_url,
        delay_s=cfg.jolpica_request_delay_s,
        max_retries=cfg.jolpica_max_retries,
        timeout_s=cfg.http_timeout_s,
        backoff_base_s=cfg.http_backoff_base_s,
        max_backoff_s=cfg.http_max_backoff_s,
        log=log,
    )


def openf1_http(cfg: Settings, log: structlog.BoundLogger) -> HttpClient:
    """HTTP client configured for OpenF1 from settings."""
    return HttpClient(
        cfg.openf1_base_url,
        delay_s=cfg.openf1_request_delay_s,
        max_retries=cfg.openf1_max_retries,
        timeout_s=cfg.http_timeout_s,
        backoff_base_s=cfg.http_backoff_base_s,
        max_backoff_s=cfg.http_max_backoff_s,
        log=log,
    )


# ---------------------------------------------------------------------------
# API clients
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class ScheduleEntry:
    round: int
    race_name: str
    race_date: date  # local race date as published by Jolpica


class JolpicaClient:
    """Race schedule from Jolpica (the Ergast successor)."""

    def __init__(self, http: HttpClient, page_size: int) -> None:
        self._http = http
        self._page_size = page_size

    def get_schedule(self, season: int) -> list[ScheduleEntry]:
        """All races of a season. Paginates until MRData.total rows are fetched."""
        races: list[dict[str, Any]] = []
        total: int | None = None
        while total is None or len(races) < total:
            body = self._http.get_json(
                f"{season}.json", {"limit": self._page_size, "offset": len(races)}
            )
            mr = body.get("MRData", {}) if isinstance(body, dict) else {}
            total = int(mr.get("total", 0))
            page = mr.get("RaceTable", {}).get("Races", [])
            if not page:
                break
            races.extend(page)
        if total is not None and len(races) != total:
            msg = f"Jolpica schedule incomplete: got {len(races)} of {total} races"
            raise IngestError(msg)
        try:
            return [
                ScheduleEntry(
                    round=int(r["round"]),
                    race_name=str(r["raceName"]),
                    race_date=date.fromisoformat(r["date"]),
                )
                for r in races
            ]
        except (KeyError, TypeError, ValueError) as exc:
            msg = f"malformed Jolpica schedule entry: {type(exc).__name__}: {exc}"
            raise IngestError(msg) from exc

    def get_results(self, season: int, round_num: int) -> list[dict[str, Any]]:
        """The official classification of one race (raw Jolpica result rows).

        Raises IngestError when the response is malformed or has no results
        (Jolpica publishes them a few hours to a day after the race).
        """
        body = self._http.get_json(f"{season}/{round_num}/results.json", {"limit": self._page_size})
        try:
            mr = body.get("MRData", {}) if isinstance(body, dict) else {}
            races = mr.get("RaceTable", {}).get("Races", []) if isinstance(mr, dict) else []
            results = races[0].get("Results") if races else None
            total = int(mr.get("total", len(results))) if results else 0
        except (AttributeError, IndexError, KeyError, TypeError, ValueError) as exc:
            msg = f"malformed Jolpica results body: {type(exc).__name__}: {exc}"
            raise IngestError(msg) from exc
        if not results or not isinstance(results, list):
            msg = f"Jolpica has no results for {season} round {round_num} yet"
            raise IngestError(msg)
        if len(results) != total:
            msg = f"Jolpica results incomplete: got {len(results)} of {total} cars"
            raise IngestError(msg)
        return list(results)


class OpenF1Client:
    """Per-session data from OpenF1."""

    def __init__(self, http: HttpClient) -> None:
        self._http = http

    def _get_list(self, endpoint: str, params: dict[str, Any]) -> list[dict[str, Any]]:
        body = self._http.get_json(endpoint, params, not_found_ok=True)
        if body is None:
            return []
        if not isinstance(body, list):
            msg = f"OpenF1 /{endpoint} returned {type(body).__name__}, expected a list"
            raise IngestError(msg)
        return body

    def get_race_sessions(self, year: int) -> list[dict[str, Any]]:
        """All Race sessions of a season (fetched once per ingest run)."""
        return self._get_list("sessions", {"year": year, "session_name": "Race"})

    def get(self, endpoint: str, session_key: int) -> list[dict[str, Any]]:
        """All records of one endpoint for one session."""
        return self._get_list(endpoint, {"session_key": session_key})


# Raw table name → OpenF1 endpoint.
OPENF1_ENDPOINTS: dict[str, str] = {
    "laps": "laps",
    "stints": "stints",
    "pits": "pit",
    "intervals": "intervals",
    "race_control": "race_control",
    "weather": "weather",
}

# Tables that must have rows for a completed race; an empty one means the
# fetch failed or OpenF1 is incomplete, so the round fails. Pits are checked
# separately: empty pits are only accepted if no lap after lap 1 is a pit-out
# lap (the two-compound rule means a dry race always has stops).
_REQUIRED_NON_EMPTY: frozenset[str] = frozenset(
    {"laps", "stints", "intervals", "race_control", "weather"}
)


def match_session(
    sessions: list[dict[str, Any]], race_date: date, tolerance_days: int
) -> int | None:
    """Return the session_key of the race session closest to race_date.

    OpenF1 dates are UTC and Jolpica's are local, so a night race (e.g. Las
    Vegas, 2024-11-23 local = 2024-11-24 UTC) needs a tolerance window.
    Raises IngestError if two sessions are equally close (ambiguous).
    """
    candidates: list[tuple[int, int]] = []
    for s in sessions:
        if s.get("is_cancelled") or not s.get("date_start"):
            continue
        try:
            start = datetime.fromisoformat(str(s["date_start"])).astimezone(UTC).date()
            key = int(s["session_key"])
        except (KeyError, TypeError, ValueError) as exc:
            msg = f"malformed OpenF1 session record: {type(exc).__name__}: {exc}"
            raise IngestError(msg) from exc
        gap = abs((start - race_date).days)
        if gap <= tolerance_days:
            candidates.append((gap, key))
    if not candidates:
        return None
    candidates.sort()
    if len(candidates) > 1 and candidates[0][0] == candidates[1][0]:
        msg = f"ambiguous OpenF1 sessions for race date {race_date}: {candidates}"
        raise IngestError(msg)
    return candidates[0][1]


# ---------------------------------------------------------------------------
# DataFrame builders (pure functions: records in, typed frame out)
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class RoundMeta:
    season: int
    round: int
    race_name: str
    session_key: int


def _utc(values: Any) -> pd.Series:
    return pd.to_datetime(pd.Series(values, dtype="object"), utc=True, format="ISO8601")


def _float(values: Any) -> pd.Series:
    return pd.to_numeric(pd.Series(values, dtype="object"), errors="raise").astype(float)


def _opt_str(value: Any) -> str | None:
    return None if value is None else str(value)


def _with_keys(df: pd.DataFrame, meta: RoundMeta) -> pd.DataFrame:
    df.insert(0, "round", meta.round)
    df.insert(0, "season", meta.season)
    return df


def build_laps_df(records: list[dict[str, Any]], meta: RoundMeta) -> pd.DataFrame:
    """Laps exactly as OpenF1 sent them; missing lap times stay as NaN."""
    df = pd.DataFrame(
        {
            "race_name": meta.race_name,
            "session_key": meta.session_key,
            "driver_number": pd.Series([r["driver_number"] for r in records], dtype="int64"),
            "lap_number": pd.Series([r["lap_number"] for r in records], dtype="int64"),
            "lap_time_s": _float([r.get("lap_duration") for r in records]),
            "date_start": _utc([r.get("date_start") for r in records]),
            "is_pit_out_lap": pd.Series(
                [bool(r.get("is_pit_out_lap")) for r in records], dtype="bool"
            ),
            "duration_sector_1": _float([r.get("duration_sector_1") for r in records]),
            "duration_sector_2": _float([r.get("duration_sector_2") for r in records]),
            "duration_sector_3": _float([r.get("duration_sector_3") for r in records]),
            "st_speed": _float([r.get("st_speed") for r in records]),
        }
    )
    df["race_name"] = df["race_name"].astype(str)
    df["session_key"] = df["session_key"].astype("int64")
    return _with_keys(df, meta).sort_values(["driver_number", "lap_number"], ignore_index=True)


def normalise_compound(raw: Any) -> Compound | None:
    """Map an OpenF1 compound label to tyresim's vocabulary.

    Raises IngestError for a label we have never seen, so a new spelling
    (as happened with "INTERMEDIATE") can't silently pass wet laps as dry.
    """
    if raw is None:
        return None
    key = str(raw).strip().upper()
    if key not in OPENF1_COMPOUND_MAP:
        msg = f"unrecognised OpenF1 compound label {raw!r}; add it to OPENF1_COMPOUND_MAP"
        raise IngestError(msg)
    return OPENF1_COMPOUND_MAP[key]


def _compound_value(compound: Compound | None) -> str | None:
    return None if compound is None else compound.value


def build_stints_df(
    records: list[dict[str, Any]], meta: RoundMeta, laps: pd.DataFrame
) -> pd.DataFrame:
    """Stints with normalised compounds. A missing lap_end (an unfinished final
    stint) is filled with the driver's last recorded lap and marked imputed."""
    last_lap = laps.groupby("driver_number")["lap_number"].max().to_dict() if len(laps) else {}
    rows = []
    for r in records:
        driver = int(r["driver_number"])
        lap_start = int(r["lap_start"])
        raw_end = r.get("lap_end")
        imputed = raw_end is None
        if raw_end is None:
            lap_end = max(lap_start, int(last_lap.get(driver, lap_start)))
        else:
            lap_end = int(raw_end)
        age = r.get("tyre_age_at_start")
        rows.append(
            {
                "driver_number": driver,
                "stint": int(r["stint_number"]),
                # Store the plain string value (parquet has no enum type).
                "compound": _compound_value(normalise_compound(r.get("compound"))),
                "compound_raw": _opt_str(r.get("compound")),
                "lap_start": lap_start,
                "lap_end": lap_end,
                "lap_end_imputed": imputed,
                "tyre_age_at_start": None if age is None else int(age),
            }
        )
    df = pd.DataFrame(
        rows,
        columns=[
            "driver_number",
            "stint",
            "compound",
            "compound_raw",
            "lap_start",
            "lap_end",
            "lap_end_imputed",
            "tyre_age_at_start",
        ],
    )
    df = df.astype(
        {
            "driver_number": "int64",
            "stint": "int64",
            "compound": "object",
            "compound_raw": "object",
            "lap_start": "int64",
            "lap_end": "int64",
            "lap_end_imputed": "bool",
            "tyre_age_at_start": "Int64",
        }
    )
    return _with_keys(df, meta).sort_values(["driver_number", "stint"], ignore_index=True)


def build_pits_df(records: list[dict[str, Any]], meta: RoundMeta) -> pd.DataFrame:
    df = pd.DataFrame(
        {
            "driver_number": pd.Series([r["driver_number"] for r in records], dtype="int64"),
            "lap_number": pd.Series([r["lap_number"] for r in records], dtype="int64"),
            "date": _utc([r["date"] for r in records]),
            "pit_duration_s": _float([r.get("pit_duration") for r in records]),
            "lane_duration_s": _float([r.get("lane_duration") for r in records]),
            "stop_duration_s": _float([r.get("stop_duration") for r in records]),
        }
    )
    return _with_keys(df, meta).sort_values(["driver_number", "date"], ignore_index=True)


def build_intervals_df(records: list[dict[str, Any]], meta: RoundMeta) -> pd.DataFrame:
    df = pd.DataFrame(
        {
            "driver_number": pd.Series([r["driver_number"] for r in records], dtype="int64"),
            "date": _utc([r["date"] for r in records]),
            "interval": pd.Series([_opt_str(r.get("interval")) for r in records], dtype="object"),
            "gap_to_leader": pd.Series(
                [_opt_str(r.get("gap_to_leader")) for r in records], dtype="object"
            ),
        }
    )
    return _with_keys(df, meta).sort_values(["driver_number", "date"], ignore_index=True)


def build_race_control_df(records: list[dict[str, Any]], meta: RoundMeta) -> pd.DataFrame:
    def opt_int(values: list[Any]) -> pd.Series:
        return pd.Series([None if v is None else int(v) for v in values], dtype="object").astype(
            "Int64"
        )

    df = pd.DataFrame(
        {
            "date": _utc([r["date"] for r in records]),
            "lap_number": opt_int([r.get("lap_number") for r in records]),
            "category": pd.Series([str(r.get("category")) for r in records], dtype="object"),
            "flag": pd.Series([_opt_str(r.get("flag")) for r in records], dtype="object"),
            "scope": pd.Series([_opt_str(r.get("scope")) for r in records], dtype="object"),
            "sector": opt_int([r.get("sector") for r in records]),
            "driver_number": opt_int([r.get("driver_number") for r in records]),
            "message": pd.Series([str(r.get("message", "")) for r in records], dtype="object"),
        }
    )
    return _with_keys(df, meta).sort_values("date", kind="stable", ignore_index=True)


def _rainfall(values: list[Any]) -> pd.Series:
    """OpenF1 sends rainfall as 0/1. Nulls are kept (the schema then rejects the
    round) and any other value raises, so missing weather can never read as dry."""
    if any(v is None for v in values):
        return pd.Series(values, dtype="object")
    bad = sorted({repr(v) for v in values if v not in (0, 1, True, False)})
    if bad:
        msg = f"unexpected rainfall value(s) {bad}; expected 0 or 1"
        raise ValueError(msg)
    return pd.Series([bool(v) for v in values], dtype="bool")


def build_weather_df(records: list[dict[str, Any]], meta: RoundMeta) -> pd.DataFrame:
    df = pd.DataFrame(
        {
            "date": _utc([r["date"] for r in records]),
            "rainfall": _rainfall([r.get("rainfall") for r in records]),
            "air_temperature": _float([r.get("air_temperature") for r in records]),
            "track_temperature": _float([r.get("track_temperature") for r in records]),
        }
    )
    return _with_keys(df, meta).sort_values("date", ignore_index=True)


def build_results_df(records: list[dict[str, Any]], season: int, round_num: int) -> pd.DataFrame:
    """Jolpica result rows -> the raw results table (car number, not permanentNumber)."""
    rows = [
        {
            "driver_number": int(r["number"]),
            "position": int(r["position"]),
            "position_text": str(r["positionText"]),
            "status": str(r["status"]),
            "laps": int(r["laps"]),
            "grid": int(r["grid"]),
        }
        for r in records
    ]
    df = pd.DataFrame(
        rows, columns=["driver_number", "position", "position_text", "status", "laps", "grid"]
    )
    df = df.astype(
        {"driver_number": int, "position": int, "position_text": str, "status": str}
        | {"laps": int, "grid": int}
    )
    df.insert(0, "round", round_num)
    df.insert(0, "season", season)
    return df.sort_values("position", kind="stable").reset_index(drop=True)


def check_results_cover_laps(results: pd.DataFrame, laps: pd.DataFrame) -> None:
    """The classification must describe the same cars as the laps.

    Two checks, because positions joined to the wrong cars would silently
    change which strategies the backtest compares with:
      - every car with laps is in the results (a car missing means the two
        sources number cars differently; the reverse is normal: a car that
        didn't start is classified "W" and has no laps);
      - every classified car's lap count agrees with OpenF1's within
        RESULTS_LAPS_TOLERANCE (checked on real data: equal for every
        classified car), so two cars with swapped numbers fail. Retired and
        disqualified cars aren't checked: Jolpica counts a retirement one lap
        lower, and a disqualified car can show 0 laps (2024 Sao Paulo, car 27:
        31 OpenF1 laps).
    """
    of1_laps = laps.groupby(laps["driver_number"].astype(int))["lap_number"].max()
    missing = sorted(set(of1_laps.index) - set(results["driver_number"]))
    if missing:
        msg = f"cars {missing} have laps but no Jolpica result (car numbers disagree?)"
        raise IngestError(msg)
    classified = results[results["position_text"].astype(str).str.fullmatch(r"\d+")]
    bad = [
        (int(d), int(n), int(of1_laps.get(int(d), 0)))
        for d, n in zip(classified["driver_number"], classified["laps"], strict=True)
        if abs(int(n) - int(of1_laps.get(int(d), 0))) > RESULTS_LAPS_TOLERANCE
    ]
    if bad:
        msg = f"classified cars' lap counts disagree with OpenF1 (car, Jolpica, OpenF1): {bad}"
        raise IngestError(msg)


def previous_results(
    data_dir: Path,
    season: int,
    round_num: int,
    laps: pd.DataFrame,
    log: structlog.BoundLogger | None = None,
) -> pd.DataFrame | None:
    """The round's results already on disk, if they still match the new laps.

    Used when a re-ingest can't fetch results: write_round replaces the whole
    round directory, so without this a Jolpica outage during a refresh would
    delete a classification that was fine.
    """
    path = raw_table_path(data_dir, season, round_num, "results")
    if not path.exists():
        return None
    try:
        df = validate_raw("results", read_parquet(path))
        check_results_cover_laps(df, laps)
    except (
        IngestError,
        OSError,
        ValueError,
        KeyError,
        pa.ArrowException,
        pandera.errors.SchemaErrors,
    ) as exc:
        # Corrupt file, schema drift and laps that no longer match all end up
        # here; say which, since the old classification is then dropped.
        if log is not None:
            log.warning(
                "previous_results_rejected",
                season=season,
                round=round_num,
                error=type(exc).__name__,
                reason=str(exc)[:300],
            )
        return None
    return df


def fetch_results(
    season: int, round_num: int, jolpica: JolpicaClient, laps: pd.DataFrame
) -> pd.DataFrame:
    """Fetch, build, validate and cross-check one race's results. Writes nothing."""
    records = jolpica.get_results(season, round_num)
    try:
        df = build_results_df(records, season, round_num)
    except (KeyError, TypeError, ValueError) as exc:
        msg = f"malformed Jolpica result: {type(exc).__name__}: {exc}"
        raise IngestError(msg) from exc
    try:
        df = validate_raw("results", df)
    except pandera.errors.SchemaErrors as exc:
        raise IngestError(_summarise_schema_errors("results", exc)) from exc
    check_results_cover_laps(df, laps)
    return df


def build_round_tables(
    records: dict[str, list[dict[str, Any]]], meta: RoundMeta
) -> dict[str, pd.DataFrame]:
    """Turn the six OpenF1 responses for one race into the six raw tables."""
    laps = build_laps_df(records["laps"], meta)
    return {
        "laps": laps,
        "stints": build_stints_df(records["stints"], meta, laps),
        "pits": build_pits_df(records["pits"], meta),
        "intervals": build_intervals_df(records["intervals"], meta),
        "race_control": build_race_control_df(records["race_control"], meta),
        "weather": build_weather_df(records["weather"], meta),
    }


# ---------------------------------------------------------------------------
# Manifest
# ---------------------------------------------------------------------------


class FileEntry(BaseModel):
    """One raw parquet file. Loaded from disk, so every field is checked."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    # Relative to data/raw/{season}, POSIX separators, e.g. "r03/laps.parquet".
    path: str = Field(pattern=r"^r\d{2}/[a-z_]+\.parquet$")
    sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    rows: int = Field(ge=0)


class RoundStatus(BaseModel):
    """Ingest status of one round.

    If a re-ingest of a round that was previously ok fails, nothing new is
    written, so the previous files are still valid: the round stays "ok" and
    the failure is recorded in last_error / last_error_at instead.


    Invariants (checked on construction, including when loaded from JSON):
      - ok: has a session_key and no reason;
      - failed / skipped: has a reason;
      - last_error and last_error_at are set together, and only on ok rounds;
      - timestamps are timezone-aware.
    attempted_at of an ok round is when its files were last written
    successfully; later failed attempts only update last_error*.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    round: int = Field(ge=1)
    race_name: str
    status: Literal["ok", "failed", "skipped"]
    reason: str = ""
    session_key: int | None = None
    attempted_at: AwareDatetime
    last_error: str = ""
    last_error_at: AwareDatetime | None = None

    @model_validator(mode="after")
    def _consistent(self) -> Self:
        if self.status == "ok" and (self.session_key is None or self.reason):
            msg = "an ok round needs a session_key and no reason"
            raise ValueError(msg)
        if self.status != "ok" and not self.reason:
            msg = f"a {self.status} round needs a reason"
            raise ValueError(msg)
        if bool(self.last_error) != (self.last_error_at is not None):
            msg = "last_error and last_error_at must be set together"
            raise ValueError(msg)
        if self.last_error and self.status != "ok":
            msg = "last_error is only recorded on ok rounds"
            raise ValueError(msg)
        return self

    def merged_with(self, previous: RoundStatus | None) -> RoundStatus:
        """This attempt's status, merged with the round's previous status.

        If the round was ok and this attempt failed or was skipped, nothing
        new was written, so the previous files are still valid: keep the ok
        status and record this attempt in last_error. Built through
        validation, so the invariants hold on this path too.
        """
        if previous is None or previous.status != "ok" or self.status == "ok":
            return self
        return RoundStatus.model_validate(
            previous.model_dump()
            | {"last_error": f"{self.status}: {self.reason}", "last_error_at": self.attempted_at}
        )


class Manifest(BaseModel):
    """Provenance record for one season's raw data (data/raw/{season}/manifest.json).

    `files` is rebuilt from what is actually on disk after every ingest, so
    it always describes the real data even after partial re-ingests.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    schema_version: Literal[2] = MANIFEST_SCHEMA_VERSION
    season: int
    tyresim_version: str
    git_sha: str
    config_hash: str
    jolpica_base_url: str
    openf1_base_url: str
    updated_at: AwareDatetime
    rounds: tuple[RoundStatus, ...]
    files: tuple[FileEntry, ...]

    @model_validator(mode="after")
    def _unique(self) -> Self:
        rounds = [r.round for r in self.rounds]
        if len(rounds) != len(set(rounds)):
            msg = f"duplicate rounds in manifest: {sorted(rounds)}"
            raise ValueError(msg)
        paths = [f.path for f in self.files]
        if len(paths) != len(set(paths)):
            msg = "duplicate file paths in manifest"
            raise ValueError(msg)
        return self

    @computed_field  # type: ignore[prop-decorator]
    @property
    def content_hash(self) -> str:
        """SHA-256 (first 16 hex chars) over every file's path and hash."""
        h = hashlib.sha256()
        for f in sorted(self.files, key=lambda f: f.path):
            h.update(f"{f.path}:{f.sha256}\n".encode())
        return h.hexdigest()[:16]

    def ok_rounds(self) -> list[int]:
        return sorted(r.round for r in self.rounds if r.status == "ok")

    def save(self, data_dir: Path) -> None:
        write_text(self.model_dump_json(indent=2) + "\n", manifest_path(data_dir, self.season))

    @classmethod
    def load(cls, data_dir: Path, season: int) -> Manifest:
        """Load and validate a manifest. Raises IngestError on a schema mismatch."""
        path = manifest_path(data_dir, season)
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            msg = f"cannot read {path}: {exc}; re-run `tyresim ingest --season {season}`"
            raise IngestError(msg) from exc
        if not isinstance(raw, dict):
            msg = f"{path} is not a JSON object; re-run `tyresim ingest --season {season}`"
            raise IngestError(msg)
        stored_hash = raw.pop("content_hash", None)  # derived; recomputed below
        if raw.get("schema_version") != MANIFEST_SCHEMA_VERSION:
            msg = (
                f"{path} has schema_version {raw.get('schema_version')}, expected "
                f"{MANIFEST_SCHEMA_VERSION}; re-run `tyresim ingest --season {season}`"
            )
            raise IngestError(msg)
        try:
            manifest = cls.model_validate(raw)
        except ValidationError as exc:
            msg = f"{path} is incomplete or invalid: {exc.error_count()} error(s)"
            raise IngestError(msg) from exc
        if stored_hash is not None and stored_hash != manifest.content_hash:
            msg = (
                f"{path} content_hash {stored_hash} does not match its file list "
                f"({manifest.content_hash}); it was edited or corrupted"
            )
            raise IngestError(msg)
        return manifest


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 16), b""):
            h.update(chunk)
    return h.hexdigest()


def scan_raw_files(data_dir: Path, season: int) -> tuple[FileEntry, ...]:
    """Describe every raw parquet file currently on disk for a season."""
    base = raw_season_dir(data_dir, season)
    entries = []
    for path in sorted(base.glob("r??/*.parquet")):
        # Row count from the parquet footer. (read_parquet(columns=[]) returns
        # an empty frame with 0 rows, which silently zeroed every count.)
        try:
            rows = int(pq.read_metadata(path).num_rows)
        except (OSError, pa.ArrowException) as exc:
            msg = f"unreadable raw file {path}: {exc}; delete it and re-ingest that round"
            raise IngestError(msg) from exc
        entries.append(
            FileEntry(path=path.relative_to(base).as_posix(), sha256=_sha256_file(path), rows=rows)
        )
    return tuple(entries)


def recover_round_statuses(data_dir: Path, season: int, now: datetime) -> dict[int, RoundStatus]:
    """Rebuild ok statuses for rounds whose six raw tables are all on disk.

    Used when the manifest is unreadable. The recovery is recorded in
    last_error so it stays visible.
    """
    recovered: dict[int, RoundStatus] = {}
    for round_dir in sorted(raw_season_dir(data_dir, season).glob("r??")):
        if not all((round_dir / f"{t}.parquet").exists() for t in RAW_TABLES):
            continue
        try:
            laps = read_parquet(round_dir / "laps.parquet")
            race_name = str(laps["race_name"].iloc[0])
            session_key = int(laps["session_key"].iloc[0])
        except (OSError, pa.ArrowException, KeyError, IndexError, ValueError):
            continue  # unreadable: leave it out; scan_raw_files will report it
        round_num = int(round_dir.name[1:])
        recovered[round_num] = RoundStatus(
            round=round_num,
            race_name=race_name,
            status="ok",
            session_key=session_key,
            attempted_at=now,
            last_error="manifest was unreadable; status recovered from files on disk",
            last_error_at=now,
        )
    return recovered


def _package_version() -> str:
    try:
        return version("tyresim")
    except PackageNotFoundError:
        return "unknown"


def build_manifest(
    season: int,
    cfg: Settings,
    attempted: list[RoundStatus],
    now: datetime,
    log: structlog.BoundLogger | None = None,
) -> Manifest:
    """Merge this run's round statuses into the existing manifest and rescan files.

    An unreadable or outdated existing manifest is replaced (with a warning)
    rather than raised: otherwise re-running ingest, the documented fix,
    could never repair it. Rounds whose complete file set is on disk are
    recovered as ok, so a partial re-ingest can't make the others disappear.
    Files are rescanned from disk either way.
    """
    previous: dict[int, RoundStatus] = {}
    if manifest_path(cfg.data_dir, season).exists():
        try:
            previous = {r.round: r for r in Manifest.load(cfg.data_dir, season).rounds}
        except IngestError as exc:
            previous = recover_round_statuses(cfg.data_dir, season, now)
            if log is not None:
                log.warning(
                    "replacing_unreadable_manifest",
                    season=season,
                    reason=str(exc),
                    recovered_rounds=sorted(previous),
                )
    for status in attempted:
        previous[status.round] = status.merged_with(previous.get(status.round))
    return Manifest(
        season=season,
        tyresim_version=_package_version(),
        git_sha=git_sha(),
        config_hash=cfg.config_hash(),
        jolpica_base_url=cfg.jolpica_base_url,
        openf1_base_url=cfg.openf1_base_url,
        updated_at=now,
        rounds=tuple(previous[k] for k in sorted(previous)),
        files=scan_raw_files(cfg.data_dir, season),
    )


# ---------------------------------------------------------------------------
# Orchestrator
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class IngestResult:
    manifest: Manifest
    attempted: tuple[RoundStatus, ...]
    # Rounds written without fresh results (Jolpica failed): (round, why). Kept
    # out of RoundStatus.last_error, which means "cleaned from older files".
    results_warnings: tuple[tuple[int, str], ...] = ()

    @property
    def n_ok(self) -> int:
        return sum(r.status == "ok" for r in self.attempted)

    @property
    def n_failed(self) -> int:
        return sum(r.status == "failed" for r in self.attempted)


def _summarise_schema_errors(table: str, exc: pandera.errors.SchemaErrors) -> str:
    cases = exc.failure_cases
    checks = sorted({f"{c}:{k}" for c, k in zip(cases["column"], cases["check"], strict=False)})
    return f"{table} failed schema validation ({len(cases)} cases): {checks[:5]}"


def ingest_round(
    season: int, entry: ScheduleEntry, session_key: int, openf1: OpenF1Client
) -> dict[str, pd.DataFrame]:
    """Fetch, build and validate all six tables for one race. Writes nothing.

    Raises IngestError if any fetch fails, a required table is empty, or any
    table fails schema validation.
    """
    records = {table: openf1.get(ep, session_key) for table, ep in OPENF1_ENDPOINTS.items()}
    empty = sorted(t for t in _REQUIRED_NON_EMPTY if not records[t])
    if empty:
        msg = f"OpenF1 returned no rows for {empty}"
        raise IngestError(msg)
    meta = RoundMeta(season, entry.round, entry.race_name, session_key)
    try:
        tables = build_round_tables(records, meta)
    except (KeyError, TypeError, ValueError) as exc:
        msg = f"malformed OpenF1 record: {type(exc).__name__}: {exc}"
        raise IngestError(msg) from exc
    validated: dict[str, pd.DataFrame] = {}
    for table, df in tables.items():
        try:
            validated[table] = validate_raw(table, df)
        except pandera.errors.SchemaErrors as exc:
            raise IngestError(_summarise_schema_errors(table, exc)) from exc
    laps = validated["laps"]
    pit_out_laps = int((laps["is_pit_out_lap"] & (laps["lap_number"] > 1)).sum())
    if validated["pits"].empty and pit_out_laps:
        msg = f"/pit returned no stops but {pit_out_laps} laps are pit-out laps"
        raise IngestError(msg)
    return validated


def write_round(
    tables: dict[str, pd.DataFrame], data_dir: Path, season: int, round_num: int
) -> None:
    """Write one round's six tables (plus any auxiliary table given) as a unit.

    The tables go to a staging directory first, which then replaces the
    round's directory. A failure part-way (disk full, a locked file) leaves
    the previous files untouched instead of a mix of old and new tables.

    Raises IngestError if the files could not be written.
    """
    target = raw_round_dir(data_dir, season, round_num)
    staging = target.with_name(target.name + ".staging")
    backup = target.with_name(target.name + ".old")
    try:
        for leftover in (staging, backup):
            if leftover.exists():
                shutil.rmtree(leftover)
        for table in RAW_TABLES:
            write_parquet(tables[table], staging / f"{table}.parquet")
        for table in AUX_TABLES:  # optional: written when present
            if table in tables:
                write_parquet(tables[table], staging / f"{table}.parquet")
        if target.exists():
            target.rename(backup)
        try:
            staging.rename(target)
        except OSError:
            if backup.exists() and not target.exists():
                backup.rename(target)  # put the previous round back
            raise
        if backup.exists():
            shutil.rmtree(backup)
    except OSError as exc:
        shutil.rmtree(staging, ignore_errors=True)
        msg = f"could not write the round's files: {exc}"
        raise IngestError(msg) from exc


def ingest_season(
    season: int,
    rounds: list[int] | None,
    cfg: Settings,
    log: structlog.BoundLogger,
    *,
    jolpica: JolpicaClient | None = None,
    openf1: OpenF1Client | None = None,
    today: date | None = None,
) -> IngestResult:
    """Ingest one season (or selected rounds) and update the season manifest.

    Rounds whose race date is today or later are skipped (not finished yet).
    A failing round is recorded as failed with its reason and nothing of it is
    written; other rounds continue. Clients can be injected for testing.

    Raises:
        IngestError: the schedule could not be fetched or is empty, or the
            manifest could not be written.
        UnknownRoundError: a requested round is not in the season's schedule.
    """
    today = today or datetime.now(tz=UTC).date()
    own_http: list[HttpClient] = []
    if jolpica is None:
        own_http.append(jolpica_http(cfg, log))
        jolpica = JolpicaClient(own_http[-1], cfg.jolpica_page_size)
    if openf1 is None:
        own_http.append(openf1_http(cfg, log))
        openf1 = OpenF1Client(own_http[-1])

    try:
        return _ingest_season(season, rounds, cfg, log, jolpica, openf1, today)
    finally:
        for http in own_http:
            http.close()


def _ingest_season(
    season: int,
    rounds: list[int] | None,
    cfg: Settings,
    log: structlog.BoundLogger,
    jolpica: JolpicaClient,
    openf1: OpenF1Client,
    today: date,
) -> IngestResult:
    log.info("fetching_schedule", season=season)
    schedule = jolpica.get_schedule(season)
    if not schedule:
        msg = f"Jolpica returned an empty schedule for season {season}"
        raise IngestError(msg)
    if rounds is not None:
        known = {e.round for e in schedule}
        unknown = sorted(set(rounds) - known)
        if unknown:
            msg = f"round(s) {unknown} not in the {season} schedule (rounds 1-{max(known)})"
            raise UnknownRoundError(msg)
        schedule = [e for e in schedule if e.round in set(rounds)]

    sessions = openf1.get_race_sessions(season)
    attempted: list[RoundStatus] = []
    results_warnings: list[tuple[int, str]] = []
    run_error: BaseException | None = None
    try:
        _ingest_rounds(
            season,
            schedule,
            sessions,
            cfg,
            log,
            jolpica,
            openf1,
            today,
            attempted,
            results_warnings,
        )
    except BaseException as exc:
        run_error = exc
        raise
    finally:
        # Always describe what is on disk, even if an unexpected error stops
        # the run part-way, so the manifest never disagrees with the files.
        # If the manifest itself fails while another error is in flight, log
        # it and let the original error surface instead of masking it.
        try:
            manifest = build_manifest(season, cfg, attempted, datetime.now(tz=UTC), log)
            manifest.save(cfg.data_dir)
        except IngestError as manifest_exc:
            if run_error is None:
                raise
            log.error("manifest_not_saved", season=season, reason=str(manifest_exc))
    result = IngestResult(
        manifest=manifest, attempted=tuple(attempted), results_warnings=tuple(results_warnings)
    )
    log.info(
        "ingest_complete",
        season=season,
        ok=result.n_ok,
        failed=result.n_failed,
        content_hash=manifest.content_hash,
    )
    return result


def _ingest_rounds(
    season: int,
    schedule: list[ScheduleEntry],
    sessions: list[dict[str, Any]],
    cfg: Settings,
    log: structlog.BoundLogger,
    jolpica: JolpicaClient,
    openf1: OpenF1Client,
    today: date,
    attempted: list[RoundStatus],
    results_warnings: list[tuple[int, str]],
) -> None:
    """Ingest each scheduled round, appending its status to `attempted` (and a
    note to `results_warnings` when its official results couldn't be refreshed)."""

    for entry in schedule:

        def status(
            kind: Literal["ok", "failed", "skipped"],
            reason: str = "",
            session_key: int | None = None,
            entry: ScheduleEntry = entry,
        ) -> RoundStatus:
            return RoundStatus(
                round=entry.round,
                race_name=entry.race_name,
                status=kind,
                reason=reason,
                session_key=session_key,
                attempted_at=datetime.now(tz=UTC),
            )

        if entry.race_date >= today:
            log.info("round_skipped_future", season=season, round=entry.round)
            attempted.append(status("skipped", "race not finished"))
            continue

        log.info("ingesting_round", season=season, round=entry.round, race=entry.race_name)
        session_key = None
        try:
            session_key = match_session(sessions, entry.race_date, cfg.session_date_tolerance_days)
            if session_key is None:
                msg = (
                    f"no OpenF1 race session within +/-{cfg.session_date_tolerance_days} "
                    f"day(s) of {entry.race_date}"
                )
                raise IngestError(msg)
            tables = ingest_round(season, entry, session_key, openf1)
        except IngestError as exc:
            log.error("round_failed", season=season, round=entry.round, reason=str(exc))
            attempted.append(status("failed", str(exc), session_key=session_key))
            continue

        if tables["pits"].empty:
            log.warning("round_has_no_pit_stops", season=season, round=entry.round)
        # The classification is auxiliary: if Jolpica hasn't published it yet
        # the round is still written, and `ingest --results-only` adds it later.
        results_note = ""
        try:
            tables["results"] = fetch_results(season, entry.round, jolpica, tables["laps"])
        except IngestError as exc:
            kept = previous_results(cfg.data_dir, season, entry.round, tables["laps"], log)
            if kept is not None:
                tables["results"] = kept
            results_note = (
                f"results not refreshed ({exc}); "
                + ("kept the previous classification" if kept is not None else "no classification")
                + "; run `tyresim ingest --results-only` later"
            )
            log.warning(
                "results_not_refreshed",
                season=season,
                round=entry.round,
                reason=str(exc),
                kept_previous=kept is not None,
            )
        try:
            write_round(tables, cfg.data_dir, season, entry.round)
        except IngestError as exc:
            log.error("round_failed", season=season, round=entry.round, reason=str(exc))
            attempted.append(status("failed", str(exc), session_key=session_key))
            continue
        log.info(
            "round_written",
            season=season,
            round=entry.round,
            dir=round_dirname(entry.round),
            **{f"rows_{t}": len(tables[t]) for t in RAW_TABLES},
        )
        if results_note:
            results_warnings.append((entry.round, results_note))
        attempted.append(status("ok", session_key=session_key))


# ---------------------------------------------------------------------------
# Results backfill (`tyresim ingest --results-only`)
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class ResultsBackfill:
    manifest: Manifest
    written: tuple[int, ...]
    failed: tuple[tuple[int, str], ...]  # (round, reason)


def ingest_results(
    season: int,
    rounds: list[int] | None,
    cfg: Settings,
    log: structlog.BoundLogger,
    *,
    jolpica: JolpicaClient | None = None,
) -> ResultsBackfill:
    """Add the Jolpica classification to rounds that are already ingested.

    Only rounds the manifest lists as ok are touched; the six OpenF1 tables
    are never rewritten. Each results file is written atomically and the
    manifest is rescanned afterwards. A round whose results can't be fetched
    or don't cover its cars is reported and left without a results file.

    Raises:
        IngestError: no readable manifest (ingest the season first).
        UnknownRoundError: a requested round isn't an ok round in the manifest.
    """
    manifest = Manifest.load(cfg.data_dir, season)
    ok = manifest.ok_rounds()
    if rounds is not None:
        unknown = sorted(set(rounds) - set(ok))
        if unknown:
            msg = f"round(s) {unknown} aren't ingested for {season} (ingested: {ok})"
            raise UnknownRoundError(msg)
        ok = [r for r in ok if r in set(rounds)]
    own_http: HttpClient | None = None
    if jolpica is None:
        own_http = jolpica_http(cfg, log)
        jolpica = JolpicaClient(own_http, cfg.jolpica_page_size)
    written: list[int] = []
    failed: list[tuple[int, str]] = []
    run_error: BaseException | None = None
    try:
        for round_num in ok:
            try:
                laps = read_parquet(raw_table_path(cfg.data_dir, season, round_num, "laps"))
                df = fetch_results(season, round_num, jolpica, laps)
                write_parquet(df, raw_table_path(cfg.data_dir, season, round_num, "results"))
            except (IngestError, OSError, KeyError, ValueError, pa.ArrowException) as exc:
                # One bad round (unreadable laps, a Jolpica error) is reported;
                # the others still get their results.
                log.error("results_failed", season=season, round=round_num, reason=str(exc))
                failed.append((round_num, f"{type(exc).__name__}: {exc}"))
                continue
            log.info("results_written", season=season, round=round_num, rows=len(df))
            written.append(round_num)
    except BaseException as exc:
        run_error = exc
        raise
    finally:
        if own_http is not None:
            own_http.close()
        # Same rule as _ingest_season: a manifest error never hides the
        # error that stopped the run.
        try:
            updated = build_manifest(season, cfg, [], datetime.now(tz=UTC), log)
            updated.save(cfg.data_dir)
        except IngestError as manifest_exc:
            if run_error is None:
                raise
            log.error("manifest_not_saved", season=season, reason=str(manifest_exc))
    return ResultsBackfill(updated, tuple(written), tuple(failed))
