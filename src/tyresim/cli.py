"""
Typer CLI for the F1 Tyre Strategy Simulator.

Commands
--------
  ingest    Download raw race data from OpenF1 (+ Jolpica schedule) to parquet.
  clean     Apply the lap-cleaning rules (§5) and write flagged parquet files.
  inspect   Describe what OpenF1 returns for one race (data-inspection spike).
  fit       Fit race facts, degradation and pit-loss models per season (--models).
  simulate  Simulate given plans at one race (Monte Carlo, common random numbers).
  optimise  Run the two-stage strategy optimiser and print a ranked table.
  policy    Find a 'box under the Safety Car' rule for the best plans (Phase 6).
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

    from tyresim.models.degradation import DegFit
    from tyresim.models.season import SeasonFitResult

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


def _log_flags(
    log: structlog.BoundLogger, flags: tuple[str, ...], season: int, round_num: int
) -> None:
    """Physics and data-quality flags go to the logs too (CLAUDE.md rule 10)."""
    for code in flags:
        log.warning("physics_flag", season=season, round=round_num, code=code)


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
    results_only: Annotated[
        bool,
        typer.Option(
            "--results-only",
            help="Only add the official classification (Jolpica) to rounds already ingested.",
        ),
    ] = False,
) -> None:
    """Download raw race data for a season from OpenF1 (schedule and results from Jolpica).

    Needs network access. Run it on your own machine, never in CI.
    """
    from tyresim.data.ingest import IngestError, UnknownRoundError, ingest_results, ingest_season

    round_list = _parse_rounds(rounds)
    cfg, log = _start("ingest")
    if results_only:
        try:
            backfill = ingest_results(season, round_list, cfg, log)
        except (IngestError, UnknownRoundError) as exc:
            _fail(str(exc))
        for round_num in backfill.written:
            typer.echo(f"[{season} R{round_num:02d}] RESULTS OK")
        for round_num, reason in backfill.failed:
            typer.echo(f"[{season} R{round_num:02d}] RESULTS FAILED  {_ascii(reason)}")
        typer.echo(
            f"Results written for {len(backfill.written)} round(s), {len(backfill.failed)} "
            f"failed. Manifest content_hash={backfill.manifest.content_hash}"
        )
        if backfill.failed or not backfill.written:
            raise typer.Exit(EXIT_FAILURE)
        return
    try:
        result = ingest_season(season, round_list, cfg, log)
    except (IngestError, UnknownRoundError) as exc:
        _fail(str(exc))

    for status in result.attempted:
        name = _ascii(status.race_name)
        line = f"[{season} R{status.round:02d}] {name[:26]:<26} {status.status.upper()}"
        typer.echo(f"{line}  {_ascii(status.reason)}" if status.reason else line)
    for round_num, note in result.results_warnings:
        typer.echo(f"[{season} R{round_num:02d}] RESULTS WARNING  {_ascii(note)}")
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


FIT_MODELS = ("race", "deg", "pit")


def _parse_models(value: str) -> set[str]:
    wanted = {part.strip().lower() for part in value.split(",") if part.strip()}
    unknown = sorted(wanted - set(FIT_MODELS))
    if not wanted or unknown:
        msg = f"--models takes a comma-separated subset of {', '.join(FIT_MODELS)}; got {value!r}"
        raise typer.BadParameter(msg)
    return wanted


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
    models: Annotated[
        str,
        typer.Option(
            "--models",
            help="Comma-separated: race (race facts), deg (degradation), pit (pit loss).",
        ),
    ] = ",".join(FIT_MODELS),
) -> None:
    """Fit the per-race models; save artifacts and season reports.

    Runs, in order: race (race facts: distance, real strategies, baseline,
    stint caps, Safety Car periods), deg (the tyre-degradation model) and
    pit (pit loss, measured against the degradation model). `--models race,pit`
    reuses the saved degradation artifacts, so the race facts, Safety Car
    and pit inputs can be refreshed without the several-minute degradation fit.

    deg: builds features from the clean layer, fits every race that
    cleaning kept, bootstraps uncertainty, pools slopes by C-number, flags
    physically odd results, then scores the model on held-out stints
    against naive baselines. With --circuit (a round number or part of the
    race name) only that race is fitted; pooling and validation need the
    whole season, so the season report and pooled artifact are removed
    until the next full run, and if that race no longer fits its old
    artifact is removed too.
    """
    wanted = _parse_models(models)
    cfg, log = _start("fit")
    failed = False
    if "race" in wanted:
        failed |= _fit_race_facts(season, circuit, cfg, log)
    deg_result = None
    if "deg" in wanted:
        deg_result = _fit_degradation(season, circuit, skip_validation, cfg, log)
        failed |= not deg_result.fitted
    if "pit" in wanted:
        fits = {f.round: f for f in deg_result.fitted} if deg_result is not None else None
        failed |= _fit_pit_loss(season, circuit, fits, cfg, log)
    if circuit is None and wanted & {"race", "pit"}:
        _write_strategy_report(season, cfg)
    if failed:
        raise typer.Exit(EXIT_FAILURE)


def _fit_race_facts(
    season: int, circuit: str | None, cfg: Settings, log: structlog.BoundLogger
) -> bool:
    """Build race facts; True if nothing could be built."""
    from tyresim.data.circuits import CircuitsError
    from tyresim.models.season import SeasonFitError
    from tyresim.models.season_strategy import fit_race_facts

    try:
        result = fit_race_facts(season, cfg, log, circuit=circuit)
    except (SeasonFitError, CircuitsError) as exc:
        _fail(str(exc))
    for f in result.facts:
        base = (
            "-".join(
                [f.baseline.compounds[0][0]]
                + [
                    f"{lap}-{c[0]}"
                    for lap, c in zip(f.baseline.pit_laps, f.baseline.compounds[1:], strict=True)
                ]
            )
            if f.baseline
            else "none"
        )
        events = ", ".join(f"{e.kind} {e.start_lap}-{e.end_lap}" for e in f.sc_events) or "none"
        wet = " WET" if not f.dry else ""
        typer.echo(
            f"[{season} R{f.round:02d}] {_ascii(f.race_name)[:26]:<26} race facts: "
            f"{f.n_laps} laps{wet}, baseline {base}, SC/VSC: {events}"
        )
    for round_num, reason in sorted(result.facts_failed.items()):
        typer.echo(f"[{season} R{round_num:02d}] race facts FAILED  {_ascii(reason)}")
    typer.echo(f"Race facts for {len(result.facts)} race(s), {len(result.facts_failed)} failed.")
    return not result.facts


def _fit_pit_loss(
    season: int,
    circuit: str | None,
    fits: dict[int, DegFit] | None,
    cfg: Settings,
    log: structlog.BoundLogger,
) -> bool:
    """Measure pit loss; True if no pit-loss model could be measured at all.

    A model with too few green stops is still saved (and flagged): the race
    just can't be optimised, which is a property of the race, not a failure.
    """
    from tyresim.models.season import SeasonFitError
    from tyresim.models.season_strategy import fit_pit_season

    try:
        result = fit_pit_season(season, cfg, log, circuit=circuit, deg_fits=fits)
    except SeasonFitError as exc:
        _fail(str(exc))
    for m in result.pit:
        q1, q3 = m.green_quartiles
        flags = f"  FLAGS: {', '.join(f.code for f in m.flags)}" if m.flags else ""
        typer.echo(
            f"[{season} R{m.round:02d}] {_ascii(m.race_name)[:26]:<26} pit loss "
            f"{m.green_median:.1f} s [{q1:.1f}, {q3:.1f}] from {m.n_green} green stops{flags}"
        )
    for round_num, reason in sorted(result.pit_skipped.items()):
        typer.echo(f"[{season} R{round_num:02d}] pit loss SKIPPED  {_ascii(reason)}")
    usable = sum(m.usable for m in result.pit)
    typer.echo(
        f"Pit loss for {len(result.pit)} race(s) ({usable} usable), "
        f"{len(result.pit_skipped)} skipped."
    )
    return not result.pit


def _write_strategy_report(season: int, cfg: Settings) -> None:
    from tyresim.data.io import write_text
    from tyresim.eval.strategy_report import (
        build_report,
        report_dir,
        report_json,
        report_markdown,
    )
    from tyresim.models.registry import ArtifactError
    from tyresim.models.season_strategy import load_all_race_facts, load_pit_models

    try:
        data = build_report(
            season,
            load_all_race_facts(cfg.artifacts_dir),
            load_pit_models(cfg.artifacts_dir, season),
            cfg,
        )
    except ArtifactError as exc:
        _fail(f"strategy inputs report: {exc}")
    out = report_dir(cfg.reports_dir, season)
    write_text(report_json(data), out / "report.json")
    write_text(report_markdown(data), out / "report.md")
    typer.echo(f"Strategy inputs report: {out / 'report.md'}")


def _fit_degradation(
    season: int,
    circuit: str | None,
    skip_validation: bool,
    cfg: Settings,
    log: structlog.BoundLogger,
) -> SeasonFitResult:
    """The degradation fit, validation and season report (Phase 2)."""
    from tyresim.data.io import write_text
    from tyresim.data.nominations import NominationsError
    from tyresim.eval.deg_report import fits_json, report_dir, report_markdown
    from tyresim.eval.deg_validation import RaceInput, RaceValidation, validate_season
    from tyresim.models.season import SeasonFitError, fit_season
    from tyresim.viz.plots import deg_curve_figure, figures_html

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
    return result


@app.command()
def simulate(
    season: Annotated[int, typer.Option("--season", help="Season of the race.")],
    circuit: Annotated[str, typer.Option("--circuit", help="Round number or part of the name.")],
    strategy: Annotated[
        list[str] | None,
        typer.Option(
            "--strategy",
            help="Plan to simulate, e.g. M-22-H or S-15-M-40-H (repeatable). "
            "Default: the baseline (most common real plan).",
        ),
    ] = None,
    n_sims: Annotated[int | None, typer.Option("--n-sims", min=2, help="Simulated races.")] = None,
    seed: Annotated[int | None, typer.Option("--seed", min=0, help="Random seed.")] = None,
    driver: Annotated[
        int | None, typer.Option("--driver", help="Car number (default: the median car).")
    ] = None,
    sc: Annotated[
        str,
        typer.Option(
            "--sc",
            help="Safety Cars: model (fitted risk), off, forced (one), or replay (the race's real ones).",
        ),
    ] = "model",
) -> None:
    """Simulate given plans at one race and print their race-time distribution.

    Uses only saved artifacts (run `tyresim fit` first). With several plans,
    each is also compared race by race with the first one (same draws).
    """
    import numpy as np

    from tyresim.eval.optimise_report import clock
    from tyresim.models.safety_car import SC_MODES
    from tyresim.sim.engine import SimulationError, draw_race
    from tyresim.sim.engine import simulate as run
    from tyresim.sim.race import RaceModelError, load_race_model
    from tyresim.sim.strategy import Strategy, StrategyError, StrategySet

    if sc not in SC_MODES:
        raise typer.BadParameter(f"--sc must be one of {', '.join(SC_MODES)}; got {sc!r}")
    cfg, log = _start("simulate")
    try:
        race = load_race_model(season, circuit, cfg, driver=driver)
    except RaceModelError as exc:
        _fail(str(exc))
    try:
        plans = [Strategy.parse(s) for s in strategy] if strategy else []
    except StrategyError as exc:
        raise typer.BadParameter(str(exc)) from exc
    if not plans:
        if race.baseline is None:
            _fail(f"no baseline to simulate ({race.baseline_note}); pass --strategy")
        plans = [race.baseline]
    try:
        packed = StrategySet.from_strategies(plans, race.compounds, race.n_laps)
    except StrategyError as exc:
        _fail(str(exc))
    sims = n_sims or cfg.n_sims
    used_seed = cfg.random_seed if seed is None else seed
    try:
        totals = run(race, packed, draw_race(race, sims, used_seed, sc))
    except SimulationError as exc:
        _fail(str(exc))
    log.info(
        "simulated",
        season=season,
        round=race.round,
        seed=used_seed,
        n_sims=sims,
        sc=sc,
        plans=[p.label for p in plans],
    )
    _log_flags(log, race.flags, season, race.round)
    typer.echo(
        f"{season} R{race.round:02d} {_ascii(race.race_name)}: {race.n_laps} laps, {sims} "
        f"simulated races, seed {used_seed}, Safety Cars: {sc}"
    )
    if race.flags:
        typer.echo(f"  Flags: {', '.join(race.flags)}")
    for c, why in race.excluded_compounds.items():
        typer.echo(f"  Left out: {c} ({_ascii(why)})")
    for i, plan in enumerate(plans):
        t = totals[i]
        p10, p50, p90 = (float(x) for x in np.quantile(t, [0.1, 0.5, 0.9]))
        line = (
            f"  {plan.label:<17} mean {clock(float(t.mean()))}  sd {t.std():5.1f} s  "
            f"P10/P50/P90 {clock(p10)} / {clock(p50)} / {clock(p90)}"
        )
        if i:
            line += f"  gap {float((t - totals[0]).mean()):+.1f} s, beats {plans[0].label} in {(t < totals[0]).mean():.0%}"
        typer.echo(line)
        for problem in plan.problems(race.n_laps, cfg.sim_min_stint_laps, race.caps):
            typer.echo(f"    NOTE: {_ascii(problem)}")


@app.command()
def optimise(
    season: Annotated[int, typer.Option("--season", help="Season of the race.")],
    circuit: Annotated[str, typer.Option("--circuit", help="Round number or part of the name.")],
    max_stops: Annotated[
        int | None, typer.Option("--max-stops", min=1, max=3, help="Most stops to consider.")
    ] = None,
    n_sims: Annotated[int | None, typer.Option("--n-sims", min=2, help="Simulated races.")] = None,
    seed: Annotated[int | None, typer.Option("--seed", min=0, help="Random seed.")] = None,
    driver: Annotated[
        int | None, typer.Option("--driver", help="Car number (default: the median car).")
    ] = None,
    top: Annotated[int | None, typer.Option("--top", min=1, help="Rows in the table.")] = None,
    out: Annotated[
        Path | None,
        typer.Option("--out", help="Directory for the JSON + Markdown (needed with overrides)."),
    ] = None,
) -> None:
    """Two-stage strategy optimiser: a ranked table with intervals and pit windows.

    Scores every legal plan, simulates the best ones with common random
    numbers and prints the table. With default settings it writes
    reports/strategy/<season>/rNN.{json,md}; a run with any override
    (--n-sims, --seed, --max-stops, --driver, --top) writes only with --out,
    so an exploratory run never replaces the published report. Uses only
    saved artifacts (run `tyresim fit` first).
    """
    from tyresim.data.io import write_text
    from tyresim.eval.optimise_report import optimise_markdown, optimise_text
    from tyresim.sim.engine import SimulationError
    from tyresim.sim.optimise import OptimiseError, race_context
    from tyresim.sim.optimise import optimise as run
    from tyresim.sim.race import RaceModelError, load_race_model

    cfg, log = _start("optimise")
    try:
        race = load_race_model(season, circuit, cfg, driver=driver)
    except RaceModelError as exc:
        _fail(str(exc))
    used_seed = cfg.random_seed if seed is None else seed
    try:
        result = run(
            race,
            n_sims=n_sims or cfg.n_sims,
            seed=used_seed,
            max_stops=max_stops or cfg.max_stops,
            min_stint=cfg.sim_min_stint_laps,
            n_top=cfg.n_top_strategies,
            per_family=cfg.stage1_max_per_family,
            window_tolerance_s=cfg.pit_window_tolerance_s,
            table_rows=top or cfg.optimise_table_rows,
            context={**race_context(race), "config_hash": cfg.config_hash()},
        )
    except (OptimiseError, SimulationError) as exc:
        _fail(str(exc))
    log.info(
        "optimised", season=season, round=race.round, seed=used_seed, plans=result.n_candidates
    )
    _log_flags(log, race.flags, season, race.round)
    typer.echo(optimise_text(result, race))
    overrides = any(x is not None for x in (n_sims, seed, max_stops, driver, top))
    target = (
        out
        if out is not None
        else (None if overrides else cfg.reports_dir / "strategy" / str(season))
    )
    if target is None:
        typer.echo("Not written: settings were overridden; pass --out DIR to save this run.")
        return
    write_text(result.to_json(), target / f"r{race.round:02d}.json")
    write_text(optimise_markdown(result, race), target / f"r{race.round:02d}.md")
    typer.echo(f"Wrote {target / f'r{race.round:02d}.json'} and .md")


@app.command()
def policy(
    season: Annotated[int, typer.Option("--season", help="Season of the race.")],
    circuit: Annotated[str, typer.Option("--circuit", help="Round number or part of the name.")],
    n_sims: Annotated[int | None, typer.Option("--n-sims", min=2, help="Simulated races.")] = None,
    seed: Annotated[int | None, typer.Option("--seed", min=0, help="Random seed.")] = None,
    base: Annotated[
        int | None,
        typer.Option("--base", min=1, help="How many of the optimiser's best plans to try."),
    ] = None,
    out: Annotated[
        Path | None,
        typer.Option("--out", help="Directory for the JSON + Markdown (needed with overrides)."),
    ] = None,
) -> None:
    """Reactive Safety Car policies: should the best plans box under a Safety Car?

    Runs the optimiser (same seed and simulated races), then for each of its
    best plans (one per compound sequence) plus the real baseline, finds the
    reaction window and trigger (SC, or SC/VSC) that saves the most time (at
    least sim_policy_min_gain_s), and scores it against the fixed plan on
    independent simulated races, with standard errors. With default
    settings it writes reports/policy/<season>/rNN.{json,md}; a run with any
    override (--n-sims, --seed, --base) writes only with --out. Uses only
    saved artifacts (run `tyresim fit` first).
    """
    from tyresim.data.io import write_text
    from tyresim.eval.policy_report import policy_markdown, policy_text
    from tyresim.sim.engine import SimulationError
    from tyresim.sim.optimise import OptimiseError, race_context
    from tyresim.sim.optimise import optimise as run_optimise
    from tyresim.sim.policy import PolicyError, base_plans, evaluate_policies
    from tyresim.sim.race import RaceModelError, load_race_model
    from tyresim.sim.strategy import StrategyError

    cfg, log = _start("policy")
    try:
        race = load_race_model(season, circuit, cfg)
    except RaceModelError as exc:
        _fail(str(exc))
    used_seed = cfg.random_seed if seed is None else seed
    used_sims = n_sims or cfg.n_sims
    n_base = base or cfg.sim_policy_base_plans
    context = {**race_context(race), "config_hash": cfg.config_hash()}
    try:
        opt = run_optimise(
            race,
            n_sims=used_sims,
            seed=used_seed,
            max_stops=cfg.max_stops,
            min_stint=cfg.sim_min_stint_laps,
            n_top=cfg.n_top_strategies,
            per_family=cfg.stage1_max_per_family,
            window_tolerance_s=cfg.pit_window_tolerance_s,
            table_rows=n_base,
            context=context,
        )
        if len(opt.rows) < n_base:
            typer.echo(
                f"Only {len(opt.rows)} compound sequences survived the optimiser's screen; "
                f"evaluating {len(opt.rows)} plans (asked for {n_base})."
            )
        bases, baseline = base_plans(opt, n_base)
        result = evaluate_policies(
            race,
            bases,
            n_sims=used_sims,
            seed=used_seed,
            min_stint=cfg.sim_min_stint_laps,
            kinds_options=cfg.sim_policy_kinds,
            min_gain_s=cfg.sim_policy_min_gain_s,
            confirm_z=cfg.sim_policy_confirm_z,
            baseline=baseline,
            context={**context, "base_plans": n_base, "baseline_note": opt.baseline_note},
        )
    except (OptimiseError, SimulationError, PolicyError, StrategyError) as exc:
        log.error("policy_failed", season=season, round=race.round, seed=used_seed, error=str(exc))
        _fail(str(exc))
    log.info("policies", season=season, round=race.round, seed=used_seed, plans=len(result.rows))
    _log_flags(log, race.flags, season, race.round)
    typer.echo(policy_text(result, race))
    overrides = any(x is not None for x in (n_sims, seed, base))
    target = (
        out
        if out is not None
        else (None if overrides else cfg.reports_dir / "policy" / str(season))
    )
    if target is None:
        typer.echo("Not written: settings were overridden; pass --out DIR to save this run.")
        return
    write_text(result.to_json(), target / f"r{race.round:02d}.json")
    write_text(policy_markdown(result, race), target / f"r{race.round:02d}.md")
    typer.echo(f"Wrote {target / f'r{race.round:02d}.json'} and .md")


@app.command()
def backtest(
    season: Annotated[int, typer.Option("--season", help="Season year to backtest.")],
    rounds: Annotated[
        str | None,
        typer.Option("--rounds", help="Comma-separated round numbers (default: every race)."),
    ] = None,
    n_sims: Annotated[int | None, typer.Option("--n-sims", min=2, help="Simulated races.")] = None,
    seed: Annotated[int | None, typer.Option("--seed", min=0, help="Random seed.")] = None,
    out: Annotated[
        Path | None,
        typer.Option("--out", help="Write backtest.json into this directory (any settings)."),
    ] = None,
) -> None:
    """Hindsight strategy backtest: the recommendation vs the top-10 finishers' real plans.

    Every dry race with an official classification, with the soft-bias fix on and off
    (ADR 0010, 0011). Writes reports/backtest/<season>/backtest.json with default
    settings; with --rounds, --n-sims or --seed only with --out.
    """
    from tyresim.data.io import write_text
    from tyresim.eval.backtest import (
        BacktestError,
        backtest_json,
        backtest_season,
        default_variant,
    )

    round_list = _parse_rounds(rounds)
    cfg, log = _start("backtest")
    try:
        shown = default_variant(cfg)
        result = backtest_season(season, cfg, log, rounds=round_list, n_sims=n_sims, seed=seed)
    except BacktestError as exc:
        _fail(str(exc))
    log.info(
        "backtest_run",
        season=season,
        seed=result.seed,
        n_sims=result.n_sims,
        races=len(result.races[shown]),
        skipped=len(result.skipped),
    )
    for r in result.races[shown]:
        _log_flags(log, r.flags, season, r.round)
        med = r.median_regret("model")
        rep = r.median_regret("replay")
        typer.echo(
            f"[{season} R{r.round:02d}] {_ascii(r.race_name)[:26]:<26} {r.recommended.label:<14} "
            f"top-10 regret {'-' if med is None else f'{med:+.1f}'} s "
            f"(real SC {'-' if rep is None else f'{rep:+.1f}'} s), scored {len(r.scored)}/{r.n_top}"
        )
    for rnd, reason in sorted(result.skipped.items()):
        typer.echo(f"[{season} R{rnd:02d}] SKIPPED  {_ascii(reason)}")
    payload = result.to_dict(cfg)
    summary = payload["variants"][shown]["summary"]
    typer.echo(
        f"Backtested {summary['n_races']} race(s) ({shown}, the default), skipped "
        f"{len(result.skipped)}. Median top-10 "
        f"regret: {summary['regret_model']['median_s']} s (modelled SC), "
        f"{summary['regret_replay']['median_s']} s (real SC replayed)."
    )
    if not result.races[shown]:
        _fail("no race could be backtested")
    overrides = any(x is not None for x in (round_list, n_sims, seed))
    target = (
        out
        if out is not None
        else (None if overrides else cfg.reports_dir / "backtest" / str(season))
    )
    if target is None:
        typer.echo("Not written: settings were overridden; pass --out DIR to save this run.")
        return
    write_text(backtest_json(payload), target / "backtest.json")
    typer.echo(f"Wrote {target / 'backtest.json'}")


@app.command()
def report(season: Annotated[int, typer.Option("--season", help="Season year.")]) -> None:
    """Render reports/<season>/index.md and index.html from the backtest and deg reports."""
    from tyresim.eval.backtest_report import ReportError, write_report

    cfg, _log = _start("report")
    try:
        md, page = write_report(cfg.reports_dir, season)
    except ReportError as exc:
        _fail(f"report failed: {exc}")
    typer.echo(f"Wrote {md} and {page}")


if __name__ == "__main__":
    app()
