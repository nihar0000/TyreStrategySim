"""
Typer CLI for the F1 Tyre Strategy Simulator.

Commands
--------
  ingest    Download and store raw lap data from Kaggle / Jolpica.
  clean     Apply cleaning rules (§5) and produce flagged parquet files.
  fit       Fit degradation, pit-loss and SC models per season × circuit.
  simulate  Run the Monte Carlo simulator for a single race.
  optimise  Run the two-stage strategy optimiser and print a ranked table.
  backtest  Evaluate recommended strategies against historical results.
  report    Generate HTML/Markdown report for a season.
  inspect   Inspect raw data sources and populate docs/data_dictionary.md.
"""

from __future__ import annotations

import json
import textwrap
from pathlib import Path
from typing import Annotated

import requests
import typer

from tyresim.config import get_settings
from tyresim.logging import configure_logging, get_logger, log_run_start

app = typer.Typer(
    name="tyresim",
    help="F1 Tyre Strategy Simulator — fit, simulate and optimise pit strategies.",
    add_completion=False,
)


# ---------------------------------------------------------------------------
# Shared callback: configure logging before any command runs
# ---------------------------------------------------------------------------


@app.callback()
def _setup(
    verbose: Annotated[bool, typer.Option("--verbose", "-v", help="Pretty log output.")] = False,
) -> None:
    configure_logging(dev=verbose or None)


# ---------------------------------------------------------------------------
# ingest
# ---------------------------------------------------------------------------


@app.command()
def ingest(
    season: Annotated[int, typer.Option("--season", help="Season year to ingest.")],
    rounds: Annotated[
        str | None, typer.Option("--rounds", help="Comma-separated round numbers.")
    ] = None,
) -> None:
    """Download raw lap and pit-stop data for a season from Jolpica + OpenF1."""
    from tyresim.data.ingest import ingest_season

    cfg = get_settings()
    log = get_logger("ingest")
    log_run_start(log, cfg.config_hash(), cfg.random_seed)
    round_list = [int(r.strip()) for r in rounds.split(",")] if rounds else None
    manifest = ingest_season(season, round_list, cfg, log)
    typer.echo(
        f"✓ Ingested season {season}: "
        f"{len(manifest.rounds_ingested)} rounds, "
        f"hash={manifest.content_hash}"
    )
    raise typer.Exit(0)


# ---------------------------------------------------------------------------
# clean
# ---------------------------------------------------------------------------


@app.command()
def clean(
    season: Annotated[int, typer.Option("--season", help="Season year to clean.")],
) -> None:
    """Apply lap-cleaning rules (PROJECT_SPEC §5) and emit flagged parquet files."""
    from tyresim.data.clean import clean_season

    cfg = get_settings()
    log = get_logger("clean")
    log_run_start(log, cfg.config_hash(), cfg.random_seed)
    reports = clean_season(season, cfg, log)
    for r in reports:
        typer.echo(r.summary_line())
    if not reports:
        typer.echo(
            f"No rounds found for season {season}. Run 'tyresim ingest --season {season}' first."
        )
    raise typer.Exit(0)


# ---------------------------------------------------------------------------
# fit
# ---------------------------------------------------------------------------


@app.command()
def fit(
    season: Annotated[int, typer.Option("--season", help="Season year to fit.")],
    circuit: Annotated[str | None, typer.Option("--circuit", help="Fit one circuit only.")] = None,
) -> None:
    """Fit degradation, pit-loss and SC models; save artifacts."""
    cfg = get_settings()
    log = get_logger("fit")
    log_run_start(log, cfg.config_hash(), cfg.random_seed)
    log.warning("fit not implemented yet", season=season, circuit=circuit)
    raise typer.Exit(0)


# ---------------------------------------------------------------------------
# simulate
# ---------------------------------------------------------------------------


@app.command()
def simulate(
    season: Annotated[int, typer.Option("--season")],
    circuit: Annotated[str, typer.Option("--circuit")],
    n_sims: Annotated[int | None, typer.Option("--n-sims")] = None,
    seed: Annotated[int | None, typer.Option("--seed")] = None,
) -> None:
    """Run the Monte Carlo simulator for a single race and print summary stats."""
    cfg = get_settings()
    if n_sims is not None:
        cfg = cfg.model_copy(update={"n_sims": n_sims})
    if seed is not None:
        cfg = cfg.model_copy(update={"random_seed": seed})
    log = get_logger("simulate")
    log_run_start(log, cfg.config_hash(), cfg.random_seed)
    log.warning("simulate not implemented yet", season=season, circuit=circuit)
    raise typer.Exit(0)


# ---------------------------------------------------------------------------
# optimise
# ---------------------------------------------------------------------------


@app.command()
def optimise(
    season: Annotated[int, typer.Option("--season")],
    circuit: Annotated[str, typer.Option("--circuit")],
    max_stops: Annotated[int | None, typer.Option("--max-stops")] = None,
    seed: Annotated[int | None, typer.Option("--seed")] = None,
) -> None:
    """Two-stage strategy optimiser: print ranked table with P10/P50/P90."""
    cfg = get_settings()
    if max_stops is not None:
        cfg = cfg.model_copy(update={"max_stops": max_stops})
    if seed is not None:
        cfg = cfg.model_copy(update={"random_seed": seed})
    log = get_logger("optimise")
    log_run_start(log, cfg.config_hash(), cfg.random_seed)
    log.warning("optimise not implemented yet", season=season, circuit=circuit)
    raise typer.Exit(0)


# ---------------------------------------------------------------------------
# backtest
# ---------------------------------------------------------------------------


@app.command()
def backtest(
    season: Annotated[int, typer.Option("--season")],
) -> None:
    """Compare recommended strategies vs what teams actually did."""
    cfg = get_settings()
    log = get_logger("backtest")
    log_run_start(log, cfg.config_hash(), cfg.random_seed)
    log.warning("backtest not implemented yet", season=season)
    raise typer.Exit(0)


# ---------------------------------------------------------------------------
# report
# ---------------------------------------------------------------------------


@app.command()
def report(
    season: Annotated[int, typer.Option("--season")],
) -> None:
    """Generate HTML + Markdown backtest report for a season."""
    cfg = get_settings()
    log = get_logger("report")
    log_run_start(log, cfg.config_hash(), cfg.random_seed)
    log.warning("report not implemented yet", season=season)
    raise typer.Exit(0)


# ---------------------------------------------------------------------------
# inspect  (Phase 0 spike — implemented)
# ---------------------------------------------------------------------------


@app.command()
def inspect(
    kaggle_dir: Annotated[
        Path,
        typer.Option(
            "--kaggle-dir",
            help="Directory containing manually-downloaded Kaggle F1 CSV files.",
        ),
    ] = Path("data/raw/kaggle"),
    jolpica_season: Annotated[
        int, typer.Option("--season", help="Season for Jolpica sample.")
    ] = 2024,
    jolpica_round: Annotated[int, typer.Option("--round", help="Round for Jolpica sample.")] = 1,
    out: Annotated[
        Path,
        typer.Option("--out", help="Output path for the data dictionary."),
    ] = Path("docs/data_dictionary.md"),
) -> None:
    """
    Inspect raw data sources and write docs/data_dictionary.md.

    Reads Kaggle CSV files from --kaggle-dir (manual download, no auth needed)
    and fetches one race from the Jolpica F1 API (free, unauthenticated).
    Writes column names, dtypes, sample rows and field mappings to --out.
    """
    configure_logging(dev=True)
    log = get_logger("inspect")

    sections: list[str] = [
        "# Data Dictionary\n\n"
        "> Generated by `tyresim inspect`. Re-run to update after ingesting new seasons.\n"
        "> **Disclaimer:** Data sourced from Kaggle (vopani F1 dataset) and the Jolpica F1 API.\n"
        "> Not affiliated with Formula 1, the FIA, Pirelli or any team.\n\n",
    ]

    # ── 1. Kaggle CSV files ────────────────────────────────────────────────
    sections.append("## 1. Kaggle F1 Dataset (vopani)\n\n")
    sections.append(
        "Dataset: https://www.kaggle.com/datasets/rohanrao/formula-1-world-championship-1950-2020\n\n"
        "Download the CSV files and place them in `data/raw/kaggle/`.\n\n"
    )

    if not kaggle_dir.exists():
        log.warning("kaggle_dir not found; skipping CSV inspection", path=str(kaggle_dir))
        sections.append(f"> ⚠ `{kaggle_dir}` not found. Download the Kaggle dataset first.\n\n")
    else:
        try:
            import pandas as pd  # noqa: PLC0415

            csv_files = sorted(kaggle_dir.glob("*.csv"))
            if not csv_files:
                sections.append(f"> ⚠ No CSV files found in `{kaggle_dir}`.\n\n")
                log.warning("no CSV files in kaggle_dir", path=str(kaggle_dir))
            else:
                for csv_path in csv_files:
                    df = pd.read_csv(csv_path, nrows=5)
                    sections.append(f"### `{csv_path.name}`\n\n")
                    sections.append(f"Rows (sample): {len(df)}\n\n")
                    # Column table
                    sections.append("| Column | dtype | Sample value |\n")
                    sections.append("|---|---|---|\n")
                    for col in df.columns:
                        sample = str(df[col].iloc[0]) if len(df) > 0 else "—"
                        sections.append(f"| `{col}` | `{df[col].dtype}` | `{sample}` |\n")
                    sections.append("\n")
                    log.info("inspected CSV", file=csv_path.name, columns=len(df.columns))
        except ImportError:
            sections.append("> ⚠ pandas not installed; skipping CSV inspection.\n\n")

    # ── 2. Jolpica F1 API ─────────────────────────────────────────────────
    sections.append("## 2. Jolpica F1 API\n\n")
    sections.append("Free, unauthenticated REST API (Ergast successor): https://api.jolpi.ca/\n\n")

    _inspect_jolpica_laps(sections, jolpica_season, jolpica_round, log)
    _inspect_jolpica_pitstops(sections, jolpica_season, jolpica_round, log)

    # ── 3. Field mappings ─────────────────────────────────────────────────
    sections.append(_FIELD_MAPPING_SECTION)

    # ── Write output ──────────────────────────────────────────────────────
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("".join(sections), encoding="utf-8")
    log.info("data_dictionary written", path=str(out))
    typer.echo(f"✓ Written to {out}")


def _inspect_jolpica_laps(sections: list[str], season: int, round_num: int, log: object) -> None:
    url = f"https://api.jolpi.ca/ergast/f1/{season}/{round_num}/laps/?limit=5"
    sections.append(f"### Lap times — `GET {url}`\n\n")
    try:
        resp = requests.get(url, timeout=10)
        resp.raise_for_status()
        data = resp.json()
        _jolpica_schema_to_md(sections, data)
    except requests.RequestException as exc:
        sections.append(f"> ⚠ Request failed: `{exc}`\n\n")


def _inspect_jolpica_pitstops(
    sections: list[str], season: int, round_num: int, log: object
) -> None:
    url = f"https://api.jolpi.ca/ergast/f1/{season}/{round_num}/pitstops/?limit=5"
    sections.append(f"### Pit stops — `GET {url}`\n\n")
    try:
        resp = requests.get(url, timeout=10)
        resp.raise_for_status()
        data = resp.json()
        _jolpica_schema_to_md(sections, data)
    except requests.RequestException as exc:
        sections.append(f"> ⚠ Request failed: `{exc}`\n\n")


def _jolpica_schema_to_md(sections: list[str], data: dict) -> None:  # type: ignore[type-arg]
    """Render top-level structure and a sample record as Markdown."""
    sections.append("**Response structure (abbreviated):**\n\n")
    # Pretty-print the first 60 lines of the JSON
    pretty = json.dumps(data, indent=2)
    lines = pretty.splitlines()
    truncated = lines[:60]
    if len(lines) > 60:  # noqa: PLR2004
        truncated.append("  ... (truncated)")
    sections.append("```json\n")
    sections.append("\n".join(truncated))
    sections.append("\n```\n\n")


_FIELD_MAPPING_SECTION = textwrap.dedent("""\
    ## 3. Field mappings to model inputs

    | Model input | Kaggle column | Jolpica field | Notes |
    |---|---|---|---|
    | Race lap number `n` | `lap_times.lap` | `Laps[].number` | 1-indexed |
    | Lap time (ms) | `lap_times.milliseconds` | `Laps[].Timings[].time` (mm:ss.sss) | Convert to seconds |
    | Driver ID | `lap_times.driverId` | `Laps[].Timings[].driverId` | String slug |
    | Race ID | `lap_times.raceId` | Implicit from endpoint path | Integer (Kaggle), path param (Jolpica) |
    | Pit-stop lap | `pit_stops.lap` | `PitStops[].lap` | Used to derive stint ID and tyre age |
    | Pit-stop duration (s) | `pit_stops.duration` | `PitStops[].duration` | Stationary time only; total pit loss estimated separately |
    | Tyre compound | *(not in Kaggle)* | *(not in Jolpica)* | Source: f1db (https://github.com/f1db/f1db) |

    ### Missing data: tyre compounds

    Neither Kaggle nor Jolpica provides per-lap tyre compound information.
    The f1db open dataset (https://github.com/f1db/f1db) includes tyre strategies
    (compound per stint per driver) in JSON format. It will be integrated in Phase 1.

    ### Safety Car detection

    Kaggle lap times do not include TrackStatus codes. Safety Car laps will be
    identified heuristically:
    - Laps where the median lap time across all drivers exceeds the race median
      by more than a configurable threshold (e.g. 20 %) are flagged as SC laps.
    - Cross-validated against race results (yellow-flag lap counts where available).
    - Document the false-positive rate in `docs/methodology.md`.
""")


if __name__ == "__main__":
    app()
