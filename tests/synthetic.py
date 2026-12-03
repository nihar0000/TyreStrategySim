"""
Synthetic race builder for cleaning tests.

Builds the six raw tables (laps, stints, pits, intervals, race_control,
weather) for a small, fully controlled race, in exactly the dtypes the raw
schemas require (every table is schema-validated on construction).

Default race: 4 drivers, 30 laps, one stop on lap 15 (SOFT then HARD),
5 s between consecutive cars on track, no traffic, no incidents, no rain.
Lap time = base + 0.3·(driver index) + deg·tyre_age + seeded noise (σ 0.1 s),
plus +5 s on lap 1 and +20 s on the in-lap and out-lap.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from tyresim.data.clean import RoundData
from tyresim.data.schemas import validate_raw

T0 = pd.Timestamp("2024-03-02T15:00:00Z")
SEASON = 2024
ROUND = 1
RACE = "Synthetic Grand Prix"
SESSION_KEY = 9999


@dataclass
class RaceSpec:
    n_drivers: int = 4
    n_laps: int = 30
    base_s: float = 90.0
    deg_s_per_lap: float = 0.05
    pit_lap: int = 15
    compounds: tuple[str, str] = ("SOFT", "HARD")
    car_gap_s: float = 5.0  # gap between consecutive cars on track
    interval_s: dict[int, object] = field(default_factory=dict)  # per-driver override
    # Per-(driver, lap) override of the interval samples inside that lap's time
    # window. A value applies to the whole lap; a (first, second) pair applies
    # `first` to the first half of the lap's samples and `second` to the rest.
    interval_by_lap: dict[tuple[int, int], object] = field(default_factory=dict)
    extra_s: dict[tuple[int, int], float] = field(default_factory=dict)  # (driver, lap) → +s
    missing_time: set[tuple[int, int]] = field(default_factory=set)
    race_control: list[dict[str, object]] = field(default_factory=list)
    rain_at: list[pd.Timestamp] = field(default_factory=list)
    noise_s: float = 0.1
    seed: int = 0


_NOISE: dict[tuple[int, int, int, float], np.ndarray] = {}


def _noise(spec: RaceSpec, driver: int, lap: int) -> float:
    key = (spec.seed, spec.n_drivers, spec.n_laps, spec.noise_s)
    if key not in _NOISE:
        rng = np.random.default_rng(spec.seed)
        _NOISE[key] = rng.normal(0.0, spec.noise_s, size=(spec.n_drivers + 1, spec.n_laps + 1))
    return float(_NOISE[key][driver, lap])


def driver_numbers(spec: RaceSpec) -> list[int]:
    return list(range(1, spec.n_drivers + 1))


def lap_time(spec: RaceSpec, driver: int, lap: int) -> float:
    age = lap - 1 if lap <= spec.pit_lap else lap - spec.pit_lap - 1
    t = spec.base_s + 0.3 * (driver - 1) + spec.deg_s_per_lap * age + _noise(spec, driver, lap)
    if lap == 1:
        t += 5.0
    if lap in (spec.pit_lap, spec.pit_lap + 1):
        t += 20.0
    return t + spec.extra_s.get((driver, lap), 0.0)


def lap_start(spec: RaceSpec, driver: int, lap: int) -> pd.Timestamp:
    """When `driver` starts `lap` (cars are spaced car_gap_s apart)."""
    elapsed = sum(lap_time(spec, driver, n) for n in range(1, lap))
    return T0 + pd.Timedelta(float((driver - 1) * spec.car_gap_s + elapsed), unit="s")


def lap_end(spec: RaceSpec, driver: int, lap: int) -> pd.Timestamp:
    return lap_start(spec, driver, lap) + pd.Timedelta(float(lap_time(spec, driver, lap)), unit="s")


def rc(
    when: pd.Timestamp,
    category: str,
    message: str,
    flag: str | None = None,
    scope: str | None = None,
    sector: int | None = None,
    lap: int | None = None,
) -> dict[str, object]:
    """One race-control message; `lap` is race control's (leader's) lap number."""
    return {
        "date": when,
        "category": category,
        "message": message,
        "flag": flag,
        "scope": scope,
        "sector": sector,
        "lap_number": lap,
    }


def build(spec: RaceSpec | None = None) -> RoundData:
    spec = spec or RaceSpec()
    drivers = driver_numbers(spec)
    keys = {"season": SEASON, "round": ROUND}

    lap_rows = []
    for d in drivers:
        for n in range(1, spec.n_laps + 1):
            missing = (d, n) in spec.missing_time
            lap_rows.append(
                {
                    **keys,
                    "race_name": RACE,
                    "session_key": SESSION_KEY,
                    "driver_number": d,
                    "lap_number": n,
                    "lap_time_s": np.nan if missing else lap_time(spec, d, n),
                    "date_start": lap_start(spec, d, n),
                    "is_pit_out_lap": n == spec.pit_lap + 1,
                    "duration_sector_1": 30.0,
                    "duration_sector_2": 30.0,
                    "duration_sector_3": 30.0,
                    "st_speed": 300.0,
                }
            )
    laps = pd.DataFrame(lap_rows)
    laps["date_start"] = pd.to_datetime(laps["date_start"], utc=True)

    stint_rows = []
    for d in drivers:
        for stint, (a, b) in enumerate(((1, spec.pit_lap), (spec.pit_lap + 1, spec.n_laps)), 1):
            compound = spec.compounds[stint - 1]
            stint_rows.append(
                {
                    **keys,
                    "driver_number": d,
                    "stint": stint,
                    "compound": compound,
                    "compound_raw": compound,
                    "lap_start": a,
                    "lap_end": b,
                    "lap_end_imputed": False,
                    "tyre_age_at_start": 0,
                }
            )
    stints = pd.DataFrame(stint_rows).astype({"tyre_age_at_start": "Int64"})

    pits = pd.DataFrame(
        [
            {
                **keys,
                "driver_number": d,
                "lap_number": spec.pit_lap,
                "date": lap_start(spec, d, spec.pit_lap + 1),
                "pit_duration_s": 22.0,
                "lane_duration_s": 22.0,
                "stop_duration_s": 2.4,
            }
            for d in drivers
        ]
    )
    pits["date"] = pd.to_datetime(pits["date"], utc=True)

    race_end = max(lap_end(spec, d, spec.n_laps) for d in drivers)
    sample_times = pd.date_range(T0, race_end, freq="4s")
    iv_rows = []
    for d in drivers:
        # Real OpenF1 data reports the leader's interval as 0.0, not null.
        default = spec.interval_s.get(d, 0.0 if d == 1 else spec.car_gap_s)
        values: list[object] = [default] * len(sample_times)
        for (driver, lap), override in spec.interval_by_lap.items():
            if driver != d:
                continue
            inside = [
                i
                for i, t in enumerate(sample_times)
                if lap_start(spec, d, lap) <= t < lap_end(spec, d, lap)
            ]
            if isinstance(override, tuple):
                half = len(inside) // 2
                for j, i in enumerate(inside):
                    values[i] = override[0] if j < half else override[1]
            else:
                for i in inside:
                    values[i] = override
        iv_rows.extend(
            {
                **keys,
                "driver_number": d,
                "date": t,
                "interval": None if v is None else str(v),
                "gap_to_leader": None,
            }
            for t, v in zip(sample_times, values, strict=True)
        )
    intervals = pd.DataFrame(iv_rows)
    intervals["date"] = pd.to_datetime(intervals["date"], utc=True)
    intervals = intervals.astype({"interval": object, "gap_to_leader": object})

    messages = [
        rc(T0, "SessionStatus", "SESSION STARTED"),
        *spec.race_control,
        rc(race_end, "Flag", "CHEQUERED FLAG", "CHEQUERED", "Track"),
    ]
    race_control = pd.DataFrame(
        [{**keys, "lap_number": None, "driver_number": None, **m} for m in messages]
    )
    race_control["date"] = pd.to_datetime(race_control["date"], utc=True)
    race_control = race_control.astype(
        {
            "lap_number": "Int64",
            "sector": "Int64",
            "driver_number": "Int64",
            "flag": object,
            "scope": object,
        }
    )
    race_control = race_control[
        [
            "season",
            "round",
            "date",
            "lap_number",
            "category",
            "flag",
            "scope",
            "sector",
            "driver_number",
            "message",
        ]
    ]
    race_control = race_control.sort_values("date", kind="stable", ignore_index=True)

    weather_times = pd.date_range(T0 - pd.Timedelta(10, unit="min"), race_end, freq="60s")
    rain = {pd.Timestamp(t).floor("60s") for t in spec.rain_at}
    weather = pd.DataFrame(
        {
            **keys,
            "date": weather_times,
            "rainfall": [t.floor("60s") in rain for t in weather_times],
            "air_temperature": 20.0,
            "track_temperature": 30.0,
        }
    )

    tables = {
        "laps": laps,
        "stints": stints,
        "pits": pits,
        "intervals": intervals,
        "race_control": race_control,
        "weather": weather,
    }
    return RoundData(**{name: validate_raw(name, df) for name, df in tables.items()})
