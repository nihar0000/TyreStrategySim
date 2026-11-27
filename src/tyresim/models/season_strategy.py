"""
Fit and save the strategy inputs for a season: race facts and pit loss.

  race facts  artifacts/race/<season>/rNN.joblib  every ingested race (wet ones
              too: their Safety Cars aren't used for dry races, but
              Phase 4 compares strategies there)
  pit loss    artifacts/pit/<season>/rNN.joblib   every race with a
              degradation model (its in-lap/out-lap reference)

Nothing season-level is saved: the slow-stop tail, the SC/VSC pit-loss
multipliers and the Safety Car hazard are recomputed from these per-race
artifacts whenever a race is simulated, so they can always leave the target
race out (and the Safety Car model can read every season's race facts).

Provenance: the registry sidecar has one data-hash field. For race facts it
hashes the raw-data manifest together with the circuits file (the venue);
for pit loss, the manifest together with the degradation artifact it used.
"""

from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import pandera.errors
import pyarrow as pa

from tyresim.data.circuits import load_venues
from tyresim.data.clean import neutralisations
from tyresim.data.ingest import IngestError, Manifest
from tyresim.data.io import clean_laps_path, clean_season_dir, raw_table_path, read_parquet
from tyresim.data.schemas import validate_raw
from tyresim.features.race_facts import (
    RACE_FACTS_VERSION,
    RaceFacts,
    RaceFactsError,
    build_race_facts,
)
from tyresim.logging import git_sha
from tyresim.models.degradation import DegFit
from tyresim.models.pit_loss import PIT_LOSS_VERSION, PitLossModel, fit_pit_loss
from tyresim.models.registry import (
    ArtifactError,
    ArtifactMeta,
    load_artifact,
    load_meta,
    save_artifact,
    sidecar_path,
)
from tyresim.models.season import (
    KIND_RACE,
    SeasonFitError,
    file_hash,
    matching_round,
    race_artifact_path,
)

if TYPE_CHECKING:
    from collections.abc import Mapping
    from pathlib import Path

    import structlog

    from tyresim.config import Settings

KIND_RACE_FACTS = "race_facts"
KIND_PIT_LOSS = "pit_loss"


def race_facts_path(artifacts_dir: Path, season: int, round_num: int) -> Path:
    return artifacts_dir / "race" / str(season) / f"r{round_num:02d}.joblib"


def pit_loss_path(artifacts_dir: Path, season: int, round_num: int) -> Path:
    return artifacts_dir / "pit" / str(season) / f"r{round_num:02d}.joblib"


def combined_hash(*parts: str) -> str:
    return hashlib.sha256("|".join(parts).encode()).hexdigest()[:16]


@dataclass
class StrategyFitResult:
    season: int
    facts: list[RaceFacts] = field(default_factory=list)
    facts_failed: dict[int, str] = field(default_factory=dict)
    pit: list[PitLossModel] = field(default_factory=list)
    pit_skipped: dict[int, str] = field(default_factory=dict)
    removed: list[Path] = field(default_factory=list)


def _clean_files(cfg: Settings, season: int) -> list[Path]:
    files = sorted(clean_season_dir(cfg.data_dir, season).glob("r??/laps.parquet"))
    if not files:
        msg = f"no clean data for {season}; run `tyresim clean --season {season}` first"
        raise SeasonFitError(msg)
    return files


def _manifest(cfg: Settings, season: int) -> Manifest:
    try:
        return Manifest.load(cfg.data_dir, season)
    except IngestError as exc:
        raise SeasonFitError(str(exc)) from exc


def _remove(path: Path, log: structlog.BoundLogger, removed: list[Path]) -> None:
    log.warning("removing_stale_artifact", path=str(path))
    path.unlink()
    sidecar_path(path).unlink(missing_ok=True)
    removed.append(path)


def _meta(
    kind: str,
    version: str,
    cfg: Settings,
    season: int,
    round_num: int,
    race_name: str,
    data_hash: str,
    nominations_hash: str,
    code_version: str,
    metrics: Mapping[str, float],
    flags: tuple[str, ...],
) -> ArtifactMeta:
    return ArtifactMeta(
        kind=kind,
        model_version=version,
        season=season,
        round=round_num,
        race_name=race_name,
        training_rounds=(round_num,),
        data_hash=data_hash,
        nominations_hash=nominations_hash,
        git_sha=code_version,
        config_hash=cfg.config_hash(),
        seed=cfg.random_seed,
        # A NaN can't go into the JSON sidecar (e.g. no green stops at all).
        metrics={k: round(v, 6) for k, v in metrics.items() if math.isfinite(v)},
        flags=flags,
    )


def fit_race_facts(
    season: int, cfg: Settings, log: structlog.BoundLogger, circuit: str | None = None
) -> StrategyFitResult:
    """Build and save race facts for every cleaned race (or the one `circuit` names).

    A full-season run removes race-facts artifacts of rounds it no longer
    produces. CircuitsError propagates if the venue file disagrees with the data.
    """
    clean_files = _clean_files(cfg, season)
    manifest = _manifest(cfg, season)
    target = matching_round(clean_files, season, circuit) if circuit is not None else None
    venues = load_venues(cfg.circuits_file)
    data_hash = combined_hash(manifest.content_hash, file_hash(cfg.circuits_file))
    nominations_hash = file_hash(cfg.compound_nominations_file)
    code_version = git_sha()
    result = StrategyFitResult(season)
    for path in clean_files:
        round_num = int(path.parent.name[1:])
        if target is not None and round_num != target:
            continue
        clean = read_parquet(clean_laps_path(cfg.data_dir, season, round_num))
        race_name = str(clean["race_name"].iloc[0])
        venue = venues.for_race(season, round_num, race_name)
        results_path = raw_table_path(cfg.data_dir, season, round_num, "results")
        try:
            results = (
                validate_raw("results", read_parquet(results_path))
                if results_path.exists()
                else None
            )
        except (pandera.errors.SchemaErrors, OSError, ValueError, pa.ArrowException) as exc:
            # Results are optional, but a broken file fails this round, never the run.
            cases = len(exc.failure_cases) if isinstance(exc, pandera.errors.SchemaErrors) else 0
            reason = (
                f"results.parquet unreadable or invalid ({type(exc).__name__}, {cases} cases); "
                "re-run `tyresim ingest --results-only`"
            )
            result.facts_failed[round_num] = reason
            log.error("race_facts_failed", season=season, round=round_num, reason=reason)
            continue
        if results is None:
            log.warning("results_missing", season=season, round=round_num)
        try:
            facts = build_race_facts(
                clean,
                read_parquet(raw_table_path(cfg.data_dir, season, round_num, "stints")),
                read_parquet(raw_table_path(cfg.data_dir, season, round_num, "race_control")),
                venue=venue,
                cfg=cfg,
                results=results,
            )
        except RaceFactsError as exc:
            result.facts_failed[round_num] = str(exc)
            log.error("race_facts_failed", season=season, round=round_num, reason=str(exc))
            continue
        result.facts.append(facts)
        meta = _meta(
            KIND_RACE_FACTS,
            RACE_FACTS_VERSION,
            cfg,
            season,
            round_num,
            race_name,
            data_hash,
            nominations_hash,
            code_version,
            {"n_laps": float(facts.n_laps), "exposure_laps": float(facts.exposure_laps)},
            facts.notes,
        )
        save_artifact(facts, meta, race_facts_path(cfg.artifacts_dir, season, round_num))
    if target is None:
        keep = {race_facts_path(cfg.artifacts_dir, season, f.round) for f in result.facts}
        for stale in sorted((cfg.artifacts_dir / "race" / str(season)).glob("r??.joblib")):
            if stale not in keep:
                _remove(stale, log, result.removed)
    return result


def fit_pit_season(
    season: int,
    cfg: Settings,
    log: structlog.BoundLogger,
    circuit: str | None = None,
    deg_fits: Mapping[int, DegFit] | None = None,
) -> StrategyFitResult:
    """Measure and save pit loss for every race with a degradation model.

    Needs the season's race facts on disk (`fit --models race` first).
    `deg_fits` are this run's degradation fits; without them the saved
    degradation artifacts are used. A race without a degradation model,
    race facts, or a wet race, gets no pit-loss model (reason recorded), and a
    full-season run removes its old artifact.
    """
    clean_files = _clean_files(cfg, season)
    manifest = _manifest(cfg, season)
    target = matching_round(clean_files, season, circuit) if circuit is not None else None
    nominations_hash = file_hash(cfg.compound_nominations_file)
    code_version = git_sha()
    result = StrategyFitResult(season)
    for path in clean_files:
        round_num = int(path.parent.name[1:])
        if target is not None and round_num != target:
            continue
        deg_path = race_artifact_path(cfg.artifacts_dir, season, round_num)
        facts_path = race_facts_path(cfg.artifacts_dir, season, round_num)
        if not facts_path.exists():
            result.pit_skipped[round_num] = "no race facts (run `fit --models race`)"
            continue
        given = (deg_fits or {}).get(round_num)
        if given is None and not deg_path.exists():
            result.pit_skipped[round_num] = "no degradation model"
            continue
        try:
            fit = given if given is not None else load_artifact(deg_path, KIND_RACE, DegFit)[0]
            deg_sha = load_meta(deg_path).payload_sha256
            facts, facts_meta = load_artifact(facts_path, KIND_RACE_FACTS, RaceFacts)
            facts_sha = facts_meta.payload_sha256
        except ArtifactError as exc:
            result.pit_skipped[round_num] = str(exc)
            continue
        if not facts.dry:
            result.pit_skipped[round_num] = "wet race"
            continue
        clean = read_parquet(clean_laps_path(cfg.data_dir, season, round_num))
        race_control = read_parquet(raw_table_path(cfg.data_dir, season, round_num, "race_control"))
        periods = neutralisations(
            clean, race_control, restart_link_laps=cfg.track_status_restart_link_laps
        )
        model = fit_pit_loss(
            clean,
            facts,
            read_parquet(raw_table_path(cfg.data_dir, season, round_num, "pits")),
            periods,
            fit,
            cfg,
        )
        result.pit.append(model)
        for flag in model.flags:
            log.warning(
                "physics_flag", season=season, round=round_num, code=flag.code, message=flag.message
            )
        q1, q3 = model.green_quartiles
        meta = _meta(
            KIND_PIT_LOSS,
            PIT_LOSS_VERSION,
            cfg,
            season,
            round_num,
            model.race_name,
            combined_hash(manifest.content_hash, deg_sha, facts_sha),
            nominations_hash,
            code_version,
            {
                "green_median_s": model.green_median,
                "green_q1_s": q1,
                "green_q3_s": q3,
                "n_green": float(model.n_green),
            },
            tuple(f.code for f in model.flags),
        )
        save_artifact(model, meta, pit_loss_path(cfg.artifacts_dir, season, round_num))
    if target is None:
        keep = {pit_loss_path(cfg.artifacts_dir, season, m.round) for m in result.pit}
        for stale in sorted((cfg.artifacts_dir / "pit" / str(season)).glob("r??.joblib")):
            if stale not in keep:
                _remove(stale, log, result.removed)
    return result


# ---------------------------------------------------------------------------
# Loading (simulator, reports, app)
# ---------------------------------------------------------------------------


def load_all_race_facts(artifacts_dir: Path) -> list[RaceFacts]:
    """Every season's race facts on disk (the Safety Car model's history)."""
    out: list[RaceFacts] = []
    for path in sorted((artifacts_dir / "race").glob("*/r??.joblib")):
        facts, _ = load_artifact(path, KIND_RACE_FACTS, RaceFacts)
        out.append(facts)
    return out


def load_pit_models(artifacts_dir: Path, season: int) -> list[PitLossModel]:
    """One season's pit-loss models on disk."""
    out: list[PitLossModel] = []
    for path in sorted((artifacts_dir / "pit" / str(season)).glob("r??.joblib")):
        model, _ = load_artifact(path, KIND_PIT_LOSS, PitLossModel)
        out.append(model)
    return out
