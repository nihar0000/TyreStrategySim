"""
Typer CLI for the F1 Tyre Strategy Simulator.

Commands
--------
  ingest    Download raw race data from OpenF1 (+ Jolpica schedule) to parquet.
  clean     Apply the lap-cleaning rules (§5) and write flagged parquet files.
  inspect   Describe what OpenF1 returns for one race (data-inspection spike).
  fit       Fit degradation, pit-loss and SC models per season × circuit × compound.
  simulate  Run the Monte Carlo simulator for a single race.
  optimise  Run the two-stage strategy optimiser and print a ranked table.
  backtest  Evaluate recommended strategies against historical results.
  report    Generate the HTML/Markdown report for a season.

Exit codes: 0 success, 1 failure (including partial failure), 2 usage error
(bad arguments, from Typer/Click), 3 not implemented yet. `clean` exits 0 when
every ingested round cleaned, even if some rounds were never ingested; those
are listed as NOT INGESTED so they can't be missed.
Output is ASCII-only so it prints on any console (Windows cp1252 included).
"""

from __future__ import annotations

import unicodedata
from pathlib import Path  # noqa: TC003  (Typer resolves annotations at runtime)
from typing import TYPE_CHECKING, Annotated, NoReturn

import typer
from pydantic import ValidationError

from tyresim.config import ConfigFileError, Settings, get_settings
from tyresim.logging import configure_logging, get_logger, log_run_start

if TYPE_CHECKING:
    import structlog

app = typer.Typer(
    name="tyresim",
    help="F1 Tyre Strategy Simulator: fit, simulate and optimise pit strategies.",
    add_completion=False,
    # Never print local variables in tracebacks (they could include settings).
    pretty_exceptions_show_locals=False,
)

EXIT_FAILURE = 1
EXIT_NOT_IMPLEMENTED = 3


def _ascii(text: str) -> str:
    """Drop accents and other non-ASCII characters ("São" -> "Sao") for console output."""
    return unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode()


def _fail(message: str, code: int = EXIT_FAILURE) -> NoReturn:
    typer.echo(f"ERROR: {_ascii(message)}", err=True)
    raise typer.Exit(code)


def _start(command: str) -> tuple[Settings, structlog.BoundLogger]:
    """Load settings (failing cleanly on config errors) and log the run start."""
    try:
        cfg = get_settings()
    except (ConfigFileError, ValidationError) as exc:
        _fail(f"invalid configuration: {exc}")
    log = get_logger(command)
    log_run_start(log, cfg.config_hash(), cfg.random_seed)
    return cfg, log


def _parse_rounds(value: str | None) -> list[int] | None:
    if value is None:
        return None
    try:
        rounds = sorted({int(part) for part in value.split(",") if part.strip()})
    except ValueError as exc:
        msg = f"expected comma-separated round numbers like '1,3', got {value!r}"
        raise typer.BadParameter(msg) from exc
    if not rounds or rounds[0] < 1:
        msg = f"round numbers must be >= 1, got {value!r}"
        raise typer.BadParameter(msg)
    return rounds


def _not_implemented(command: str, phase: int) -> NoReturn:
    _fail(f"`{command}` is not implemented yet (planned for Phase {phase}).", EXIT_NOT_IMPLEMENTED)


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
        str | None,
        typer.Option("--rounds", help="Comma-separated round numbers (default: all finished)."),
    ] = None,
) -> None:
    """Download raw race data for a season from OpenF1 (schedule from Jolpica).

    Needs network access. Run it on your own machine, never in CI.
    """
    from tyresim.data.ingest import IngestError, UnknownRoundError, ingest_season

    round_list = _parse_rounds(rounds)
    cfg, log = _start("ingest")
    try:
        result = ingest_season(season, round_list, cfg, log)
    except (IngestError, UnknownRoundError) as exc:
        _fail(str(exc))

    for status in result.attempted:
        name = _ascii(status.race_name)
        line = f"[{season} R{status.round:02d}] {name[:26]:<26} {status.status.upper()}"
        typer.echo(f"{line}  {_ascii(status.reason)}" if status.reason else line)
    typer.echo(
        f"Ingested {result.n_ok} round(s), {result.n_failed} failed. "
        f"Manifest content_hash={result.manifest.content_hash}"
    )
    if result.n_failed or result.n_ok == 0:
        raise typer.Exit(EXIT_FAILURE)


# ---------------------------------------------------------------------------
# clean
# ---------------------------------------------------------------------------


@app.command()
def clean(
    season: Annotated[int, typer.Option("--season", help="Season year to clean.")],
) -> None:
    """Apply the lap-cleaning rules (PROJECT_SPEC section 5) and write flagged parquet files."""
    from tyresim.data.clean import CleaningError, clean_season
    from tyresim.data.io import cleaning_report_path

    cfg, log = _start("clean")
    try:
        result = clean_season(season, cfg, log)
    except CleaningError as exc:
        _fail(str(exc))

    for report in result.reports:
        typer.echo(report.summary_line())
    for round_num, reason in result.failed.items():
        typer.echo(f"[{season} R{round_num:02d}] FAILED  {_ascii(reason)}")
    for round_num, reason in sorted(result.not_ingested.items()):
        typer.echo(f"[{season} R{round_num:02d}] NOT INGESTED  {_ascii(reason)}")
    for round_num, error in sorted(result.older_data.items()):
        typer.echo(
            f"[{season} R{round_num:02d}] NOTE  cleaned from older files; "
            f"last ingest attempt: {_ascii(error)}"
        )
    excluded = sum(r.race_excluded for r in result.reports)
    flagged = sum(bool(r.data_quality_warnings()) for r in result.reports)
    typer.echo(
        f"Cleaned {len(result.reports)} round(s) ({excluded} excluded, {flagged} with "
        f"data-quality warnings), {len(result.failed)} failed, "
        f"{len(result.not_ingested)} not ingested. "
        f"Report: {cleaning_report_path(cfg.data_dir, season)}"
    )
    if result.failed:
        raise typer.Exit(EXIT_FAILURE)


# ---------------------------------------------------------------------------
# inspect
# ---------------------------------------------------------------------------


@app.command()
def inspect(
    season: Annotated[int, typer.Option("--season", help="Season of the race to inspect.")],
    round_num: Annotated[int, typer.Option("--round", help="Round number to inspect.")],
    out: Annotated[
        Path | None,
        typer.Option("--out", help="Output file (default: reports/inspect/{season}-r{NN}.md)."),
    ] = None,
) -> None:
    """Describe what OpenF1 returns for one race (columns, dtypes, value sets).

    Needs network access. Writes a Markdown report; it never touches
    docs/data_dictionary.md.
    """
    from tyresim.data.ingest import (
        IngestError,
        JolpicaClient,
        OpenF1Client,
        UnknownRoundError,
        jolpica_http,
        openf1_http,
    )
    from tyresim.data.inspect import inspect_round
    from tyresim.data.io import write_text

    cfg, log = _start("inspect")
    with jolpica_http(cfg, log) as j_http, openf1_http(cfg, log) as o_http:
        try:
            text = inspect_round(
                season,
                round_num,
                jolpica=JolpicaClient(j_http, cfg.jolpica_page_size),
                openf1=OpenF1Client(o_http),
                tolerance_days=cfg.session_date_tolerance_days,
            )
        except (IngestError, UnknownRoundError) as exc:
            _fail(str(exc))

    target = out or cfg.reports_dir / "inspect" / f"{season}-r{round_num:02d}.md"
    write_text(text, target)
    typer.echo(f"Wrote {target}")


# ---------------------------------------------------------------------------
# Not implemented yet (later phases)
# ---------------------------------------------------------------------------


@app.command()
def fit(
    season: Annotated[int, typer.Option("--season", help="Season year to fit.")],
    circuit: Annotated[
        str | None,
        typer.Option("--circuit", help="Fit one race only: round number or part of its name."),
    ] = None,
    skip_validation: Annotated[
        bool, typer.Option("--skip-validation", help="Fit and save, but skip held-out scoring.")
    ] = False,
) -> None:
    """Fit the tyre-degradation model per race; save artifacts and a report.

    Builds features from the clean layer, fits every race that cleaning
    kept, bootstraps uncertainty, pools slopes by C-number, flags physically
    odd results, then scores the model on held-out stints against naive
    baselines. With --circuit (a round number or part of the race name) only
    that race is fitted; pooling and validation need the whole season, so
    the season report and pooled artifact are removed until the next full
    run, and if that race no longer fits its old artifact is removed too.
    (Planned, Phase 3: pit-loss and Safety Car models.)
    """

    from tyresim.data.io import write_text
    from tyresim.data.nominations import NominationsError
    from tyresim.eval.deg_report import fits_json, report_dir, report_markdown
    from tyresim.eval.deg_validation import RaceInput, RaceValidation, validate_season
    from tyresim.models.season import SeasonFitError, fit_season
    from tyresim.viz.plots import deg_curve_figure, figures_html

    cfg, log = _start("fit")
    try:
        result = fit_season(season, cfg, log, circuit=circuit)
    except (SeasonFitError, NominationsError) as exc:
        _fail(str(exc))

    for race in result.races:
        head = f"[{season} R{race.round:02d}] {_ascii(race.race_name)[:26]:<26}"
        fit_ = race.fit
        if fit_ is None:
            typer.echo(f"{head} SKIPPED  {_ascii(race.skipped)}")
            continue
        slopes = " ".join(
            f"{(f'C{fit_.c_numbers[c]}' if fit_.c_numbers.get(c) else c[0])}={fit_.beta(c):.3f}"
            for c in fit_.spec.compounds
        )
        flags = f"  FLAGS: {', '.join(f.code for f in race.flags)}" if race.flags else ""
        typer.echo(f"{head} gamma={fit_.gamma:+.3f} {slopes}{flags}")

    out_dir = report_dir(cfg.reports_dir, season)
    validation = None
    if circuit is None and not skip_validation and result.fitted:

        def show(r: RaceValidation) -> None:
            if r.n_stints:
                typer.echo(
                    f"[{season} R{r.round:02d}] validated: MAE structured "
                    f"{r.mae['structured']:.3f} vs constant {r.mae['constant']:.3f} "
                    f"({r.n_stints} held-out stints)"
                )

        inputs = [RaceInput(r.round, r.race_name, r.frame, r.fit) for r in result.races]
        validation = validate_season(season, inputs, cfg, show)
        write_text(validation.to_json(), out_dir / "validation.json")
    elif circuit is None:
        # Validation skipped: don't leave an older run's scores next to new fits.
        (out_dir / "validation.json").unlink(missing_ok=True)

    if circuit is not None:
        # One race was refitted but the season report, validation and pooling
        # describe the last full run: remove them rather than leave a mismatch.
        removed = [
            name
            for name in ("report.md", "fits.json", "validation.json", "curves.html")
            if (out_dir / name).exists()
        ]
        for name in removed:
            (out_dir / name).unlink()
        if removed:
            typer.echo(
                f"NOTE: removed the {season} season report ({', '.join(removed)}) and pooled "
                f"artifact; re-run `tyresim fit --season {season}` to regenerate them."
            )
        for round_num in result.removed_artifacts:
            typer.echo(
                f"NOTE: removed the old r{round_num:02d} model: the race no longer fits, so "
                "the simulator can't use a stale one."
            )
    if circuit is None:
        write_text(fits_json(result, cfg, validation is not None), out_dir / "fits.json")
        write_text(report_markdown(result, cfg, validation), out_dir / "report.md")
        figures = [
            deg_curve_figure(r.fit, r.frame, cfg.deg_interval_level) for r in result.races if r.fit
        ]
        write_text(figures_html(figures, f"Tyre degradation {season}"), out_dir / "curves.html")

    n_fit, n_skip = len(result.fitted), sum(r.fit is None for r in result.races)
    n_flagged = sum(bool(r.flags) for r in result.races)
    summary = f"Fitted {n_fit} race(s), {n_skip} skipped, {n_flagged} with physics flags."
    if validation is not None:
        s = validation.summary
        summary += (
            f" Held-out: beats constant in {s['beats_constant']}/{s['compared_constant']}, "
            f"no-fuel-correction in {s['beats_no_progress']}/{s['compared_no_progress']}, "
            f"previous race in {s['beats_prev_race']}/{s['compared_prev_race']} races."
        )
    if circuit is None:
        summary += f" Report: {out_dir / 'report.md'}"
    typer.echo(summary)
    if n_fit == 0:
        raise typer.Exit(EXIT_FAILURE)


@app.command()
def simulate(
    season: Annotated[int, typer.Option("--season")],
    circuit: Annotated[str, typer.Option("--circuit")],
    n_sims: Annotated[int | None, typer.Option("--n-sims")] = None,
    seed: Annotated[int | None, typer.Option("--seed")] = None,
) -> None:
    """Run the Monte Carlo simulator for a single race. (Phase 3)"""
    del season, circuit, n_sims, seed
    _start("simulate")
    _not_implemented("simulate", 3)


@app.command()
def optimise(
    season: Annotated[int, typer.Option("--season")],
    circuit: Annotated[str, typer.Option("--circuit")],
    max_stops: Annotated[int | None, typer.Option("--max-stops")] = None,
    seed: Annotated[int | None, typer.Option("--seed")] = None,
) -> None:
    """Two-stage strategy optimiser: ranked table with P10/P50/P90. (Phase 3)"""
    del season, circuit, max_stops, seed
    _start("optimise")
    _not_implemented("optimise", 3)


@app.command()
def backtest(season: Annotated[int, typer.Option("--season")]) -> None:
    """Compare recommended strategies with what teams actually did. (Phase 4)"""
    del season
    _start("backtest")
    _not_implemented("backtest", 4)


@app.command()
def report(season: Annotated[int, typer.Option("--season")]) -> None:
    """Generate the HTML + Markdown backtest report for a season. (Phase 4)"""
    del season
    _start("report")
    _not_implemented("report", 4)


if __name__ == "__main__":
    app()
