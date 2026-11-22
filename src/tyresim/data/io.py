"""
Parquet read/write helpers with consistent partition-path conventions.

All paths follow:
  raw laps     → data/raw/{season}/r{round:02d}/laps.parquet
  raw pitstops → data/raw/{season}/r{round:02d}/pitstops.parquet
  raw compounds→ data/raw/{season}/compounds.parquet
  clean laps   → data/clean/{season}/r{round:02d}/laps.parquet
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import pandas as pd

if TYPE_CHECKING:
    from pathlib import Path


def raw_laps_path(data_dir: Path, season: int, round_num: int) -> Path:
    return data_dir / "raw" / str(season) / f"r{round_num:02d}" / "laps.parquet"


def raw_pitstops_path(data_dir: Path, season: int, round_num: int) -> Path:
    return data_dir / "raw" / str(season) / f"r{round_num:02d}" / "pitstops.parquet"


def raw_compounds_path(data_dir: Path, season: int) -> Path:
    return data_dir / "raw" / str(season) / "compounds.parquet"


def clean_laps_path(data_dir: Path, season: int, round_num: int) -> Path:
    return data_dir / "clean" / str(season) / f"r{round_num:02d}" / "laps.parquet"


def write_parquet(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(path, engine="pyarrow", index=False)


def read_parquet(path: Path) -> pd.DataFrame:
    return pd.read_parquet(path, engine="pyarrow")
