"""
Parquet/JSON read-write helpers with one set of path conventions.

Layout:
  raw tables    → data/raw/{season}/r{round:02d}/{table}.parquet
                  (table ∈ laps, stints, pits, intervals, race_control, weather)
  raw manifest  → data/raw/{season}/manifest.json
  clean laps    → data/clean/{season}/r{round:02d}/laps.parquet
  clean report  → data/clean/{season}/cleaning_report.json

Every table is stored per round, so re-ingesting one round can never
overwrite another round's data.

Writes are atomic (write to a temporary file, then rename over the target),
so an interrupted run can never leave a truncated file behind.
"""

from __future__ import annotations

import os
from typing import TYPE_CHECKING

import pandas as pd

if TYPE_CHECKING:
    from pathlib import Path


def round_dirname(round_num: int) -> str:
    return f"r{round_num:02d}"


def raw_season_dir(data_dir: Path, season: int) -> Path:
    return data_dir / "raw" / str(season)


def raw_round_dir(data_dir: Path, season: int, round_num: int) -> Path:
    return raw_season_dir(data_dir, season) / round_dirname(round_num)


def raw_table_path(data_dir: Path, season: int, round_num: int, table: str) -> Path:
    return raw_round_dir(data_dir, season, round_num) / f"{table}.parquet"


def manifest_path(data_dir: Path, season: int) -> Path:
    return raw_season_dir(data_dir, season) / "manifest.json"


def clean_season_dir(data_dir: Path, season: int) -> Path:
    return data_dir / "clean" / str(season)


def clean_laps_path(data_dir: Path, season: int, round_num: int) -> Path:
    return clean_season_dir(data_dir, season) / round_dirname(round_num) / "laps.parquet"


def cleaning_report_path(data_dir: Path, season: int) -> Path:
    return clean_season_dir(data_dir, season) / "cleaning_report.json"


def features_season_dir(data_dir: Path, season: int) -> Path:
    return data_dir / "features" / str(season)


def features_laps_path(data_dir: Path, season: int, round_num: int) -> Path:
    return features_season_dir(data_dir, season) / round_dirname(round_num) / "laps.parquet"


def _replace_atomically(tmp: Path, target: Path) -> None:
    try:
        os.replace(tmp, target)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


def write_parquet(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    try:
        df.to_parquet(tmp, engine="pyarrow", index=False)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise
    _replace_atomically(tmp, path)


def write_text(text: str, path: Path) -> None:
    # Always LF line endings: the same bytes on every OS (Python on Windows
    # would write CRLF), so manifests, reports and artifact sidecars are
    # byte-identical wherever they are produced.
    write_bytes(text.replace("\r\n", "\n").encode("utf-8"), path)


def write_bytes(data: bytes, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    try:
        tmp.write_bytes(data)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise
    _replace_atomically(tmp, path)


def read_parquet(path: Path) -> pd.DataFrame:
    return pd.read_parquet(path, engine="pyarrow")
