"""
What the Streamlit app reads and computes, kept out of the pages so it is typed and tested.

The app (app/) never calls an API and never fits anything: it reads the saved
artifacts, the season reports and the model-ready laps (data/features), and
runs the same simulator as the CLI. Every function here is plain Python with
no Streamlit import; the pages only add caching, widgets and layout.

Two "what if" controls change a loaded race model before simulating, and
nothing else (with_overrides):
  - a Safety Car multiplier scales the fitted per-lap risk (and the lap-1
    risk), capped at certainty. 0 means a race with no neutralisations;
    2 means "twice as likely as history suggests". Why it is useful: SC risk
    is the least certain input, so seeing whether the ranking survives a
    riskier or calmer race is how an engineer judges a plan's robustness.
  - a pit-loss override replaces this race's median green stop cost (the
    spread and slow-stop tail stay). Why: pit-lane changes (speed limit,
    lane length) or a different garage position shift that cost, and the
    trade between one and two stops hinges on it. The median is then treated as
    known, so its estimation uncertainty is dropped.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any

import numpy as np

from tyresim.data.io import features_laps_path, read_parquet
from tyresim.features.stints import model_frame
from tyresim.models.degradation import DegFit
from tyresim.models.registry import ArtifactError, load_artifact, load_meta
from tyresim.models.season import KIND_RACE, race_artifact_path
from tyresim.models.season_strategy import pit_loss_path, race_facts_path
from tyresim.sim.engine import draw_race, lap_designs, simulate
from tyresim.sim.strategy import StrategySet

if TYPE_CHECKING:
    from collections.abc import Sequence
    from pathlib import Path

    import pandas as pd

    from tyresim.config import Settings
    from tyresim.sim.race import RaceModel
    from tyresim.sim.strategy import Strategy

FloatArray = np.ndarray


class AppDataError(RuntimeError):
    """A file the app needs is missing or unreadable."""


@dataclass(frozen=True)
class RaceEntry:
    """One race the artifacts know about, and which models it has."""

    season: int
    round: int
    race_name: str
    has_deg: bool
    has_pit: bool

    @property
    def label(self) -> str:
        return f"R{self.round} {self.race_name}"

    @property
    def simulable(self) -> bool:
        """The simulator needs the race facts (always here), deg and pit loss."""
        return self.has_deg and self.has_pit


def available_races(artifacts_dir: Path) -> list[RaceEntry]:
    """Every race with saved race facts, by season and round."""
    out: list[RaceEntry] = []
    race_root = artifacts_dir / "race"
    if not race_root.is_dir():
        return out
    for season_dir in sorted(p for p in race_root.iterdir() if p.name.isdigit()):
        season = int(season_dir.name)
        for path in sorted(season_dir.glob("r??.joblib")):
            round_num = int(path.stem[1:])
            try:
                name = load_meta(race_facts_path(artifacts_dir, season, round_num)).race_name
            except ArtifactError as exc:
                raise AppDataError(str(exc)) from exc
            out.append(
                RaceEntry(
                    season=season,
                    round=round_num,
                    race_name=str(name),
                    has_deg=race_artifact_path(artifacts_dir, season, round_num).exists(),
                    has_pit=pit_loss_path(artifacts_dir, season, round_num).exists(),
                )
            )
    return out


def _read_json(path: Path) -> dict[str, Any] | None:
    if not path.exists():
        return None
    try:
        data: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        msg = f"{path} is unreadable: {exc}"
        raise AppDataError(msg) from exc
    return data


@dataclass(frozen=True)
class DegView:
    """Everything the Degradation page shows for one race."""

    fit: DegFit
    flags: tuple[str, ...]  # physics-flag codes from the artifact's sidecar (always present)
    laps: pd.DataFrame | None  # the rows the model was fitted on; None if not shipped
    summary: dict[str, Any] | None  # this race's entry in reports/deg/<season>/fits.json
    validation: dict[str, Any] | None  # this race's entry in validation.json


def _race_entry(report: dict[str, Any] | None, round_num: int) -> dict[str, Any] | None:
    if report is None:
        return None
    hits = [r for r in report.get("races", []) if r.get("round") == round_num]
    return hits[0] if hits else None


def load_deg(cfg: Settings, season: int, round_num: int) -> DegView:
    """The fitted degradation model of one race, its laps and its report entries."""
    path = race_artifact_path(cfg.artifacts_dir, season, round_num)
    if not path.exists():
        msg = f"{season} R{round_num} has no degradation model"
        raise AppDataError(msg)
    try:
        fit, meta = load_artifact(path, KIND_RACE, DegFit)
    except ArtifactError as exc:
        raise AppDataError(str(exc)) from exc
    laps_path = features_laps_path(cfg.data_dir, season, round_num)
    laps = None
    if laps_path.exists():
        try:
            laps = model_frame(read_parquet(laps_path))
        except (OSError, ValueError, KeyError) as exc:  # pyarrow errors are ValueErrors
            msg = f"{laps_path} is unreadable: {type(exc).__name__}: {exc}"
            raise AppDataError(msg) from exc
    deg_dir = cfg.reports_dir / "deg" / str(season)
    return DegView(
        fit=fit,
        flags=tuple(meta.flags),
        laps=laps,
        summary=_race_entry(_read_json(deg_dir / "fits.json"), round_num),
        validation=_race_entry(_read_json(deg_dir / "validation.json"), round_num),
    )


def deg_skipped(cfg: Settings, season: int) -> list[tuple[str, str]] | None:
    """(race, why) for every race of the season without a degradation model.

    None when the season's fits.json isn't there: "unknown", not "none skipped".
    """
    fits = _read_json(cfg.reports_dir / "deg" / str(season) / "fits.json")
    if fits is None:
        return None
    rows = [(f"R{r}", str(why)) for r, why in fits.get("not_ingested", {}).items()]
    rows += [
        (f"R{r['round']} {r['race_name']}", str(r["skipped"]))
        for r in fits.get("races", [])
        if r.get("skipped")
    ]
    return sorted(rows, key=lambda row: int(row[0].split()[0][1:]))


# Held-out comparison, in the order the methodology introduces the baselines.
_BASELINES: tuple[tuple[str, str], ...] = (
    ("structured", "Structured model (fuel/track + tyre curve)"),
    ("constant", "Baseline: constant pace per stint"),
    ("no_progress", "Baseline: linear deg, no fuel/track correction"),
    ("gbm", "Challenger: structured + gradient-boosted residuals"),
)


def deg_comparison_rows(validation: dict[str, Any] | None) -> list[list[str]]:
    """[model, held-out MAE (s), stint slope error (s/lap)] for one race."""
    if validation is None or not validation.get("mae"):
        return []
    mae, slope = validation["mae"], validation.get("slope_error") or {}
    rows = []
    for key, label in _BASELINES:
        if key not in mae or mae[key] is None:
            continue
        s = slope.get(key)
        rows.append([label, f"{mae[key]:.3f}", "-" if s is None else f"{s:.3f}"])
    # Scored only on the stints both races' compounds cover, so it is shown
    # next to the structured model's score on those same stints.
    prev, own = validation.get("mae_prev"), validation.get("mae_structured_on_prev")
    if prev is not None and own is not None:
        n = validation.get("n_stints_prev", 0)
        rows.append(
            [
                f"Baseline: the previous race's model ({n} stints; structured {own:.3f} on them)",
                f"{prev:.3f}",
                "-",
            ]
        )
    return rows


# ---------------------------------------------------------------------------
# What-if controls and extra simulator views
# ---------------------------------------------------------------------------


def with_overrides(
    race: RaceModel, *, sc_multiplier: float = 1.0, pit_loss_s: float | None = None
) -> RaceModel:
    """The race with its Safety Car risk scaled and/or its median pit loss replaced."""
    if not (math.isfinite(sc_multiplier) and sc_multiplier >= 0):
        msg = f"Safety Car multiplier must be a finite number >= 0, got {sc_multiplier}"
        raise ValueError(msg)
    if pit_loss_s is not None and not (math.isfinite(pit_loss_s) and pit_loss_s > 0):
        msg = f"pit loss must be a positive number of seconds, got {pit_loss_s}"
        raise ValueError(msg)
    out = race
    if sc_multiplier != 1.0:
        h = race.hazard
        note = f"x{sc_multiplier:g} (app override)"
        hazard = replace(
            h,
            rate={k: min(1.0, v * sc_multiplier) for k, v in h.rate.items()},
            p_lap1=min(1.0, h.p_lap1 * sc_multiplier),
            sources={**h.sources, "override": note},
        )
        out = replace(out, hazard=hazard)
    if pit_loss_s is not None:
        p = race.pit
        pit = replace(
            p,
            median_s=float(pit_loss_s),
            # The user fixed the median, so it is no longer an uncertain estimate.
            median_se_s=0.0,
            sources={**p.sources, "core": f"app override: {pit_loss_s:g} s"},
        )
        out = replace(out, pit=pit)
    return out


def sc_probability(race: RaceModel) -> float:
    """P(at least one Safety Car or VSC) under the race's (possibly scaled) risk.

    Same formula as ScHazard.p_any (per-lap SC and VSC rates added, overlaps
    ignored), but with that per-lap sum capped at 1: a scaled-up risk can push
    it past 1, where p_any's power term stops being a probability.
    """
    h = race.hazard
    per_lap = min(1.0, sum(h.rate.values()))
    return 1.0 - (1.0 - h.p_lap1) * (1.0 - per_lap) ** max(race.n_laps - 1, 0)


def distribution(
    race: RaceModel, strategies: Sequence[Strategy], n_sims: int, seed: int, sc_mode: str
) -> FloatArray:
    """Race times (n_plans, n_sims) of the given plans in the same simulated races (CRN)."""
    plans = StrategySet.from_strategies(list(strategies), race.compounds, race.n_laps)
    return simulate(race, plans, draw_race(race, n_sims, seed, sc_mode))


def expected_lap_times(race: RaceModel, strategy: Strategy) -> FloatArray:
    """Expected time of every lap of one plan (mean parameters, no noise, no SC).

    Car pace (base + gamma x lap) plus the tyre terms, and the expected stop
    cost on each in-lap. Summed, it is the plan's stage-1 expected time
    (`expected_times`), so the cumulative-gap chart and the ranking agree.
    """
    plans = StrategySet.from_strategies([strategy], race.compounds, race.n_laps)
    mean = race.lap.mean()
    laps = np.arange(1, race.n_laps + 1, dtype=np.float64)
    car = mean.base[0] + mean.gamma[0] * laps
    design = lap_designs(plans, race.n_laps, mean)[0]  # (C, 4, L)
    coef = np.stack([mean.offset[0], mean.beta[0], mean.warmup[0], mean.cliff[0]], axis=-1)
    tyre = np.einsum("ctl,ct->l", design, coef)
    pit = np.zeros(race.n_laps)
    for lap in strategy.pit_laps:
        pit[lap - 1] += race.pit.expected_green_s
    out: FloatArray = car + tyre + pit
    return out


def cumulative_gaps(
    race: RaceModel, strategies: Sequence[Strategy], reference: Strategy
) -> dict[str, FloatArray]:
    """Per plan: cumulative expected time minus the reference plan's, lap by lap.

    Negative means ahead of the reference on the road (single-car time).
    """
    ref = np.cumsum(expected_lap_times(race, reference))
    return {s.label: np.cumsum(expected_lap_times(race, s)) - ref for s in strategies}
