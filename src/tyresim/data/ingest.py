"""
Ingest raw F1 data from two free, unauthenticated APIs:

  - Jolpica F1 API (api.jolpi.ca)  — race schedule (round numbers + dates)
                                     pit-stop durations
                                     driver number ↔ driverId mapping per race
  - OpenF1 API (api.openf1.org)    — lap times (lap_duration, sector times)
                                     tyre stints (compound, lap_start, lap_end)
                                     pit stop events (pit_duration)

Why two sources?
  Jolpica is the authoritative source for round numbers and historical pitstop
  durations. OpenF1 (coverage from 2023) has the missing piece: compound per
  tyre stint. All data is identified by driver_number (int) for consistency.

Output (raw parquet, partitioned by season/round):
  data/raw/{season}/r{round:02d}/laps.parquet
  data/raw/{season}/r{round:02d}/pitstops.parquet
  data/raw/{season}/compounds.parquet  (one file covers the whole season)
"""

from __future__ import annotations

import hashlib
import json
import time
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Any

import pandas as pd
import requests

from tyresim.data.io import (
    raw_compounds_path,
    raw_laps_path,
    raw_pitstops_path,
    write_parquet,
)
from tyresim.data.schemas import validate_raw_compounds, validate_raw_laps, validate_raw_pitstops

if TYPE_CHECKING:
    from pathlib import Path

    import structlog

    from tyresim.config import Settings

# ---------------------------------------------------------------------------
# Manifest
# ---------------------------------------------------------------------------


@dataclass
class Manifest:
    """Written as a JSON sidecar alongside the raw parquet files."""

    season: int
    rounds_ingested: list[int]
    jolpica_base_url: str
    openf1_base_url: str
    timestamp: str
    row_counts: dict[str, int] = field(default_factory=dict)
    content_hash: str = ""

    def save(self, data_dir: Path) -> None:
        path = data_dir / "raw" / str(self.season) / "manifest.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.__dict__, indent=2), encoding="utf-8")


# ---------------------------------------------------------------------------
# Jolpica client  (schedule + pitstops + driver mapping)
# ---------------------------------------------------------------------------


class JolpicaClient:
    def __init__(self, cfg: Settings) -> None:
        self._base = cfg.jolpica_base_url.rstrip("/")
        self._delay = cfg.jolpica_request_delay_s
        self._retries = cfg.jolpica_max_retries
        self._session = requests.Session()
        self._session.headers["Accept"] = "application/json"

    def _get(self, url: str) -> dict[str, Any]:
        for attempt in range(self._retries):
            try:
                resp = self._session.get(url, timeout=20)
                if resp.status_code == 429 or resp.status_code >= 500:  # noqa: PLR2004
                    wait = 2**attempt
                    time.sleep(wait)
                    continue
                resp.raise_for_status()
                time.sleep(self._delay)
                return resp.json()  # type: ignore[no-any-return]
            except requests.RequestException:
                if attempt == self._retries - 1:
                    raise
                time.sleep(2**attempt)
        return {}

    def get_schedule(self, season: int) -> list[dict[str, Any]]:
        """Return list of {round, raceName, date} for all races in the season."""
        data = self._get(f"{self._base}/{season}.json?limit=30")
        races = data.get("MRData", {}).get("RaceTable", {}).get("Races", [])
        return [
            {
                "round": int(r["round"]),
                "raceName": r.get("raceName", ""),
                "date": r.get("date", ""),
            }
            for r in races
        ]

    def get_pitstops(self, season: int, round_num: int) -> list[dict[str, Any]]:
        """Return list of pitstop dicts for one race."""
        data = self._get(f"{self._base}/{season}/{round_num}/pitstops.json?limit=100")
        races = data.get("MRData", {}).get("RaceTable", {}).get("Races", [])
        if not races:
            return []
        stops = races[0].get("PitStops", [])
        return [
            {
                "driver_id": s.get("driverId", ""),
                "stop": int(s.get("stop", 0)),
                "lap": int(s.get("lap", 0)),
                "duration_s": _parse_duration(s.get("duration", "")),
            }
            for s in stops
        ]

    def get_driver_map(self, season: int, round_num: int) -> dict[int, str]:
        """Return {driver_number: driver_id} from race results for this round."""
        data = self._get(f"{self._base}/{season}/{round_num}/results.json?limit=25")
        races = data.get("MRData", {}).get("RaceTable", {}).get("Races", [])
        if not races:
            return {}
        mapping: dict[int, str] = {}
        for r in races[0].get("Results", []):
            try:
                num = int(r.get("number", -1))
                did = r.get("Driver", {}).get("driverId", "")
                if num > 0 and did:
                    mapping[num] = did
            except (ValueError, TypeError):
                pass
        return mapping


# ---------------------------------------------------------------------------
# OpenF1 client  (laps + stints + pits)
# ---------------------------------------------------------------------------


class OpenF1Client:
    def __init__(self, cfg: Settings) -> None:
        self._base = cfg.openf1_base_url.rstrip("/")
        self._delay = cfg.openf1_request_delay_s
        self._retries = cfg.openf1_max_retries
        self._session = requests.Session()
        self._session.headers["Accept"] = "application/json"

    def _get(self, endpoint: str, params: dict[str, Any] | None = None) -> list[dict[str, Any]]:
        url = f"{self._base}/{endpoint}"
        for attempt in range(self._retries):
            try:
                resp = self._session.get(url, params=params, timeout=30)
                if resp.status_code == 429 or resp.status_code >= 500:  # noqa: PLR2004
                    wait = 2**attempt
                    time.sleep(wait)
                    continue
                resp.raise_for_status()
                time.sleep(self._delay)
                result = resp.json()
                if isinstance(result, list):
                    return result
                return []
            except requests.RequestException:
                if attempt == self._retries - 1:
                    raise
                time.sleep(2**attempt)
        return []

    def get_session_key(self, year: int, race_date: str) -> int | None:
        """Find the Race session_key for the given year and race date (YYYY-MM-DD)."""
        sessions = self._get("sessions", {"year": year, "session_name": "Race"})
        for s in sessions:
            if s.get("is_cancelled"):
                continue
            start = s.get("date_start", "")[:10]  # YYYY-MM-DD portion
            if start == race_date:
                return int(s["session_key"])
        return None

    def get_laps(self, session_key: int) -> list[dict[str, Any]]:
        """Fetch all lap-time records for a race session."""
        return self._get("laps", {"session_key": session_key})

    def get_stints(self, session_key: int) -> list[dict[str, Any]]:
        """Fetch tyre stint records (compound, lap_start, lap_end) for a race session."""
        return self._get("stints", {"session_key": session_key})

    def get_pits(self, session_key: int) -> list[dict[str, Any]]:
        """Fetch pit entry records (pit_duration) for a race session."""
        return self._get("pit", {"session_key": session_key})


# ---------------------------------------------------------------------------
# DataFrame builders
# ---------------------------------------------------------------------------


def _build_laps_df(
    records: list[dict[str, Any]],
    season: int,
    round_num: int,
    race_name: str,
) -> pd.DataFrame:
    rows = []
    for r in records:
        dur = r.get("lap_duration")
        if dur is None:
            continue
        rows.append(
            {
                "season": season,
                "round": round_num,
                "race_name": race_name,
                "driver_number": int(r["driver_number"]),
                "lap_number": int(r["lap_number"]),
                "lap_time_s": float(dur),
                "is_pit_out_lap": bool(r.get("is_pit_out_lap", False)),
                "position": None,  # OpenF1 laps endpoint doesn't carry position
            }
        )
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    df["driver_id"] = df["driver_number"].astype(str)
    # position is unavailable from OpenF1 laps; use pandas nullable integer
    df["position"] = df["position"].astype(pd.Int64Dtype())
    return df


def _build_pitstops_df(
    stops: list[dict[str, Any]],
    driver_map: dict[int, str],
    season: int,
    round_num: int,
) -> pd.DataFrame:
    rows = []
    rev_map = {v: k for k, v in driver_map.items()}  # driver_id → driver_number
    for i, s in enumerate(stops, 1):
        did = s.get("driver_id", "")
        num = rev_map.get(did, -1)
        rows.append(
            {
                "season": season,
                "round": round_num,
                "driver_id": did,
                "driver_number": num,
                "stop": int(s.get("stop", i)),
                "lap": int(s.get("lap", 0)),
                "duration_s": s.get("duration_s"),
            }
        )
    return pd.DataFrame(rows)


def _build_compounds_df(
    stints: list[dict[str, Any]],
    season: int,
    round_num: int,
    race_name: str,
) -> pd.DataFrame:
    rows = []
    for s in stints:
        rows.append(
            {
                "season": season,
                "round": round_num,
                "race_name": race_name,
                "driver_number": int(s["driver_number"]),
                "driver_id": str(s["driver_number"]),
                "stint": int(s["stint_number"]),
                "compound": str(s.get("compound") or "UNKNOWN").upper(),
                "lap_start": int(s["lap_start"]),
                "lap_end": int(s.get("lap_end") or s["lap_start"]),
                "tyre_age_at_start": int(s.get("tyre_age_at_start") or 0),
            }
        )
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Top-level orchestrator
# ---------------------------------------------------------------------------


def ingest_season(
    season: int,
    rounds: list[int] | None,
    cfg: Settings,
    log: structlog.BoundLogger,
) -> Manifest:
    """
    Ingest one season from Jolpica + OpenF1 and write raw parquet files.

    Args:
        season:  Calendar year.
        rounds:  Specific round numbers to ingest; None means all races.
        cfg:     Pipeline settings.
        log:     Bound logger.

    Returns:
        Manifest describing what was ingested.
    """
    jolpica = JolpicaClient(cfg)
    openf1 = OpenF1Client(cfg)

    log.info("fetching_schedule", season=season)
    schedule = jolpica.get_schedule(season)
    if not schedule:
        log.warning("empty_schedule", season=season)
        return Manifest(
            season=season,
            rounds_ingested=[],
            jolpica_base_url=cfg.jolpica_base_url,
            openf1_base_url=cfg.openf1_base_url,
            timestamp=_now_iso(),
        )

    if rounds is not None:
        schedule = [r for r in schedule if r["round"] in rounds]

    all_compounds: list[pd.DataFrame] = []
    rounds_done: list[int] = []
    row_counts: dict[str, int] = {}
    file_hashes: list[str] = []

    for entry in schedule:
        rnd = entry["round"]
        race_name = entry["raceName"]
        race_date = entry["date"]
        log.info("ingesting_round", season=season, round=rnd, race=race_name)

        # ── 1. Find OpenF1 session key ──────────────────────────────────────
        session_key = openf1.get_session_key(season, race_date)
        if session_key is None:
            log.warning(
                "openf1_session_not_found",
                season=season,
                round=rnd,
                race_date=race_date,
            )
            continue

        # ── 2. Lap times ────────────────────────────────────────────────────
        lap_records = openf1.get_laps(session_key)
        laps_df = _build_laps_df(lap_records, season, rnd, race_name)
        if laps_df.empty:
            log.warning("empty_laps", season=season, round=rnd)
            continue

        laps_path = raw_laps_path(cfg.data_dir, season, rnd)
        try:
            validated = validate_raw_laps(laps_df)
        except Exception as exc:  # noqa: BLE001
            log.warning("laps_schema_warning", season=season, round=rnd, error=str(exc))
            validated = laps_df
        write_parquet(validated, laps_path)
        file_hashes.append(_file_hash(laps_path))
        row_counts[f"r{rnd:02d}_laps"] = len(laps_df)
        log.info("laps_written", season=season, round=rnd, rows=len(laps_df))

        # ── 3. Pitstops ─────────────────────────────────────────────────────
        driver_map = jolpica.get_driver_map(season, rnd)
        pit_stops = jolpica.get_pitstops(season, rnd)
        pits_df = _build_pitstops_df(pit_stops, driver_map, season, rnd)
        pits_path = raw_pitstops_path(cfg.data_dir, season, rnd)
        if not pits_df.empty:
            try:
                pits_df = validate_raw_pitstops(pits_df)
            except Exception as exc:  # noqa: BLE001
                log.warning("pitstops_schema_warning", season=season, round=rnd, error=str(exc))
            write_parquet(pits_df, pits_path)
            file_hashes.append(_file_hash(pits_path))
            row_counts[f"r{rnd:02d}_pitstops"] = len(pits_df)

        # ── 4. Tyre stints (compounds) ──────────────────────────────────────
        stint_records = openf1.get_stints(session_key)
        comp_df = _build_compounds_df(stint_records, season, rnd, race_name)
        if not comp_df.empty:
            all_compounds.append(comp_df)

        rounds_done.append(rnd)

    # ── 5. Write consolidated compounds file ────────────────────────────────
    if all_compounds:
        compounds_df = pd.concat(all_compounds, ignore_index=True)
        try:
            compounds_df = validate_raw_compounds(compounds_df)
        except Exception as exc:  # noqa: BLE001
            log.warning("compounds_schema_warning", season=season, error=str(exc))
        comp_path = raw_compounds_path(cfg.data_dir, season)
        write_parquet(compounds_df, comp_path)
        file_hashes.append(_file_hash(comp_path))
        row_counts["compounds"] = len(compounds_df)
        log.info("compounds_written", season=season, rows=len(compounds_df))

    # ── 6. Manifest ─────────────────────────────────────────────────────────
    content_hash = hashlib.sha256("".join(file_hashes).encode()).hexdigest()[:16]
    manifest = Manifest(
        season=season,
        rounds_ingested=rounds_done,
        jolpica_base_url=cfg.jolpica_base_url,
        openf1_base_url=cfg.openf1_base_url,
        timestamp=_now_iso(),
        row_counts=row_counts,
        content_hash=content_hash,
    )
    manifest.save(cfg.data_dir)
    log.info(
        "ingest_complete",
        season=season,
        rounds=rounds_done,
        content_hash=content_hash,
    )
    return manifest


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _parse_duration(value: str) -> float | None:
    """Convert Jolpica pitstop duration string ('25.123' or '1:05.123') to seconds."""
    if not value:
        return None
    try:
        if ":" in value:
            mins, secs = value.split(":", 1)
            return int(mins) * 60 + float(secs)
        return float(value)
    except ValueError:
        return None


def _now_iso() -> str:
    return datetime.now(tz=UTC).isoformat()


def _file_hash(path: Path) -> str:
    if not path.exists():
        return ""
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()
