"""
Fit the degradation model for every race of a season and save the artifacts.

Steps per season: build features from the clean layer, fit each race that
isn't excluded (form selection, bootstrap), run the physics flags, pool
slopes across races by C-number, save one artifact per race plus a season
summary. Validation (eval/deg_validation.py) runs afterwards on the same
fits.

Reproducibility: each race's random stream is seeded from (seed, season,
round), so a race gets the same bootstrap draws whether it is fitted alone
(--circuit) or with the whole season.
"""

from __future__ import annotations

import hashlib
import math
import unicodedata
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import numpy as np
import pandera.errors

from tyresim.data.ingest import IngestError, Manifest
from tyresim.data.io import (
    clean_laps_path,
    clean_season_dir,
    features_laps_path,
    raw_table_path,
    read_parquet,
    write_parquet,
)
from tyresim.data.nominations import load_nominations
from tyresim.features.stints import FeatureError, build_features, model_frame
from tyresim.logging import git_sha
from tyresim.models.degradation import (
    DRY_ORDER,
    MODEL_VERSION,
    DegFit,
    DegFitError,
    PhysicsFlag,
    fit_race,
    physics_flags,
)
from tyresim.models.pooling import PooledCompound, PooledGap, pool_gaps, pool_season
from tyresim.models.registry import ArtifactMeta, save_artifact, sidecar_path

if TYPE_CHECKING:
    from collections.abc import Mapping
    from pathlib import Path

    import pandas as pd
    import structlog

    from tyresim.config import Settings

KIND_RACE = "deg_race"
KIND_SEASON = "deg_season"
# Recorded as the season artifact's model_version and checked on load:
# deg-season-2 added the pooled fresh-tyre gaps (ADR 0010).
SEASON_DEG_VERSION = "deg-season-2"


class SeasonFitError(RuntimeError):
    """The season can't be fitted at all (no clean data, no manifest)."""


@dataclass(frozen=True)
class SeasonDeg:
    """Season-level degradation summary: pooled slopes per C-number (the
    shrinkage targets) and, for reference, the mean race-progress slope
    (gamma is not pooled)."""

    season: int
    rounds: tuple[int, ...]
    gamma_mean: float
    pooled: dict[int, PooledCompound]
    # Fresh-tyre gap between neighbouring compounds, by (harder, softer) C-number.
    gaps: dict[tuple[int, int], PooledGap] = field(default_factory=dict)


@dataclass
class RaceOutcome:
    round: int
    race_name: str
    frame: pd.DataFrame
    fit: DegFit | None = None
    flags: tuple[PhysicsFlag, ...] = ()
    skipped: str = ""  # why the race wasn't fitted (excluded, not identifiable)


@dataclass
class SeasonFitResult:
    season: int
    races: list[RaceOutcome] = field(default_factory=list)
    season_deg: SeasonDeg | None = None
    # Rounds the manifest lists that couldn't be fitted because ingest failed
    # or the race hasn't happened (round -> reason), so reports can list them.
    not_ingested: dict[int, str] = field(default_factory=dict)
    # Rounds whose old race artifact a --circuit run removed because the
    # refit failed, so the CLI can tell the user.
    removed_artifacts: list[int] = field(default_factory=list)

    @property
    def fitted(self) -> list[DegFit]:
        return [r.fit for r in self.races if r.fit is not None]


def deg_artifact_dir(artifacts_dir: Path, season: int) -> Path:
    return artifacts_dir / "deg" / str(season)


def race_artifact_path(artifacts_dir: Path, season: int, round_num: int) -> Path:
    return deg_artifact_dir(artifacts_dir, season) / f"r{round_num:02d}.joblib"


def season_artifact_path(artifacts_dir: Path, season: int) -> Path:
    return deg_artifact_dir(artifacts_dir, season) / "season_pooled.joblib"


def race_seed(cfg: Settings, season: int, round_num: int) -> np.random.Generator:
    return np.random.default_rng([cfg.random_seed, season, round_num])


def matches_circuit(race_name: str, round_num: int, query: str) -> bool:
    """`--circuit` matches a round number or part of the race name ("sao paulo")."""
    if query.strip().isdigit():
        return int(query) == round_num

    def fold(text: str) -> str:
        return unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode().lower()

    return fold(query).strip() in fold(race_name)


def file_hash(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()[:16]


def matching_round(clean_files: list[Path], season: int, circuit: str) -> int:
    """The one round whose race `--circuit` names (round number or part of the name).

    Raises SeasonFitError if the query is empty or matches no race or more
    than one.
    """
    if not circuit.strip():
        msg = "--circuit can't be empty"
        raise SeasonFitError(msg)
    names = {int(f.parent.name[1:]): str(read_parquet(f)["race_name"].iloc[0]) for f in clean_files}
    hits = [r for r, n in names.items() if matches_circuit(n, r, circuit)]
    if not hits:
        msg = f"no {season} race matches --circuit {circuit!r}"
        raise SeasonFitError(msg)
    if len(hits) > 1:
        options = ", ".join(f"R{r} {names[r]}" for r in hits)
        msg = f"--circuit {circuit!r} matches several races ({options}); be more specific"
        raise SeasonFitError(msg)
    return hits[0]


def fit_season(
    season: int, cfg: Settings, log: structlog.BoundLogger, circuit: str | None = None
) -> SeasonFitResult:
    """Fit every cleanable race (or the one matching `circuit`); save artifacts.

    Raises SeasonFitError if there is no clean data or raw manifest, or if
    `circuit` is empty or doesn't match exactly one race. NominationsError
    propagates if the nominations file is broken or disagrees with the data.
    A full-season run deletes artifacts of rounds it didn't fit (and the
    season artifact when nothing fits), so a race that is no longer fittable
    can't leave a stale model behind. A --circuit run rewrites one race but
    can't re-pool, so it deletes the season artifact: re-run the full season
    before using pooled slopes. If that race no longer fits, its old race
    artifact is deleted too. A race whose features or fit fail on a data
    problem is skipped with the reason; the rest of the season still runs.
    """
    if circuit is not None and not circuit.strip():
        msg = "--circuit can't be empty"
        raise SeasonFitError(msg)
    clean_files = sorted(clean_season_dir(cfg.data_dir, season).glob("r??/laps.parquet"))
    if not clean_files:
        msg = f"no clean data for {season}; run `tyresim clean --season {season}` first"
        raise SeasonFitError(msg)
    try:
        manifest = Manifest.load(cfg.data_dir, season)
    except IngestError as exc:
        raise SeasonFitError(str(exc)) from exc
    nominations = load_nominations(cfg.compound_nominations_file)
    nominations_hash = file_hash(cfg.compound_nominations_file)
    # Read once: every artifact of one run must name the same code version,
    # even if the working tree changes while the run is going.
    code_version = git_sha()

    target = matching_round(clean_files, season, circuit) if circuit is not None else None

    result = SeasonFitResult(season)
    result.not_ingested = {
        r.round: f"{r.status}: {r.reason}" for r in manifest.rounds if r.status != "ok"
    }
    for path in clean_files:
        round_num = int(path.parent.name[1:])
        clean = read_parquet(clean_laps_path(cfg.data_dir, season, round_num))
        race_name = str(clean["race_name"].iloc[0])
        if target is not None and round_num != target:
            continue
        stints = read_parquet(raw_table_path(cfg.data_dir, season, round_num, "stints"))
        try:
            features = build_features(clean, stints, nominations)
        except (FeatureError, pandera.errors.SchemaErrors) as exc:
            reason = f"features failed: {type(exc).__name__}: {str(exc)[:200]}"
            result.races.append(RaceOutcome(round_num, race_name, clean.iloc[0:0], skipped=reason))
            log.error("race_features_failed", season=season, round=round_num, reason=reason)
            continue
        write_parquet(features, features_laps_path(cfg.data_dir, season, round_num))
        frame = model_frame(features)
        outcome = RaceOutcome(round_num, race_name, frame)
        result.races.append(outcome)

        if bool(clean["race_excluded"].any()):
            outcome.skipped = "race excluded by cleaning (wet or disrupted)"
            log.info("race_excluded", season=season, round=round_num)
            continue
        nomination = nominations.for_race(season, round_num, race_name)
        c_numbers: Mapping[str, int | None] = {
            c: (nomination.c_number(c) if nomination is not None else None) for c in DRY_ORDER
        }
        log.info("fitting_race", season=season, round=round_num, laps=len(frame))
        try:
            fit = fit_race(
                frame,
                season=season,
                round_num=round_num,
                race_name=race_name,
                c_numbers=c_numbers,
                cfg=cfg,
                rng=race_seed(cfg, season, round_num),
            )
        except DegFitError as exc:
            outcome.skipped = str(exc)
            log.warning("race_not_fitted", season=season, round=round_num, reason=str(exc))
            continue
        outcome.fit = fit
        outcome.flags = physics_flags(fit, cfg)
        if nomination is None:
            outcome.flags = (
                *outcome.flags,
                PhysicsFlag("c_number_unknown", "race missing from compound nominations"),
            )
        meta = _meta(
            KIND_RACE,
            cfg,
            season,
            (round_num,),
            manifest.content_hash,
            nominations_hash,
            code_version,
            round_num=round_num,
            race_name=race_name,
            fit=fit,
            flags=outcome.flags,
        )
        outcome.flags = (
            *outcome.flags,
            *(
                PhysicsFlag(code, "metric is NaN/inf; left out of the sidecar")
                for code in meta.flags
                if code.startswith("non_finite_metric:")
            ),
        )
        for flag in outcome.flags:
            log.warning(
                "physics_flag", season=season, round=round_num, code=flag.code, message=flag.message
            )
        save_artifact(fit, meta, race_artifact_path(cfg.artifacts_dir, season, round_num))

    fits = result.fitted
    if circuit is not None:
        # The matched race was refitted and failed: its old model is no
        # longer valid, so it mustn't stay on disk for the simulator.
        for outcome in result.races:
            old = race_artifact_path(cfg.artifacts_dir, season, outcome.round)
            if outcome.fit is None and old.exists():
                _remove_artifact(old, log)
                result.removed_artifacts.append(outcome.round)
    if circuit is None:
        current = {race_artifact_path(cfg.artifacts_dir, season, f.round) for f in fits}
        for stale in sorted(deg_artifact_dir(cfg.artifacts_dir, season).glob("r??.joblib")):
            if stale not in current:
                _remove_artifact(stale, log)
    if circuit is not None or not fits:
        # The season artifact pools every race; it no longer matches.
        season_path = season_artifact_path(cfg.artifacts_dir, season)
        if season_path.exists():
            _remove_artifact(season_path, log)
    if circuit is None and fits:
        pooled = pool_season(fits, cfg.pooling_min_races, cfg.deg_interval_level)
        gaps = pool_gaps(fits, cfg.pooling_min_races, cfg.deg_interval_level)
        result.season_deg = SeasonDeg(
            season=season,
            rounds=tuple(f.round for f in fits),
            gamma_mean=float(np.mean([f.gamma for f in fits])),
            pooled=dict(pooled),
            gaps=dict(gaps),
        )
        save_artifact(
            result.season_deg,
            _meta(
                KIND_SEASON,
                cfg,
                season,
                result.season_deg.rounds,
                manifest.content_hash,
                nominations_hash,
                code_version,
                metrics={"gamma_mean": result.season_deg.gamma_mean},
                model_version=SEASON_DEG_VERSION,
            ),
            season_artifact_path(cfg.artifacts_dir, season),
        )
    return result


def _remove_artifact(path: Path, log: structlog.BoundLogger) -> None:
    log.warning("removing_stale_artifact", path=str(path))
    path.unlink()
    sidecar_path(path).unlink(missing_ok=True)


def _meta(
    kind: str,
    cfg: Settings,
    season: int,
    rounds: tuple[int, ...],
    data_hash: str,
    nominations_hash: str,
    code_version: str,
    *,
    round_num: int | None = None,
    race_name: str | None = None,
    fit: DegFit | None = None,
    flags: tuple[PhysicsFlag, ...] = (),
    metrics: dict[str, float] | None = None,
    model_version: str | None = None,
) -> ArtifactMeta:
    values: dict[str, float] = dict(metrics or {})
    if fit is not None:
        values.update(
            {
                "gamma": fit.gamma,
                "cv_mae": fit.cv_mae,
                "cv_mae_linear": fit.cv_mae_linear,
                "sigma_pooled": fit.sigma_pooled,
                **{f"beta:{c}": fit.beta(c) for c in fit.spec.compounds},
            }
        )
    return ArtifactMeta(
        kind=kind,
        model_version=model_version or (fit.model_version if fit is not None else MODEL_VERSION),
        season=season,
        round=round_num,
        race_name=race_name,
        training_rounds=rounds,
        data_hash=data_hash,
        nominations_hash=nominations_hash,
        git_sha=code_version,
        config_hash=cfg.config_hash(),
        seed=cfg.random_seed,
        metrics={k: round(v, 6) for k, v in values.items() if math.isfinite(v)},
        # A non-finite metric can't go into JSON; it is recorded as a flag so
        # the sidecar shows the problem instead of just lacking the key.
        flags=(
            *(f.code for f in flags),
            *(f"non_finite_metric:{k}" for k, v in values.items() if not math.isfinite(v)),
        ),
    )
