"""
Degradation report: what was fitted, what was flagged, how it validated.

Writes reports/deg/{season}/:
  fits.json        per-race estimates with bootstrap intervals and flags
  validation.json  held-out scores (eval/deg_validation.py), if run
  report.md        the same, as tables a race engineer can read

Every number comes from the pipeline run; nothing is typed in by hand.
No timestamps, so a re-run with the same data/config/code gives the same
bytes.
"""

from __future__ import annotations

import json
import math
import unicodedata
from typing import TYPE_CHECKING

from tyresim.models.degradation import DRY_ORDER

if TYPE_CHECKING:
    from pathlib import Path

    from tyresim.config import Settings
    from tyresim.eval.deg_validation import SeasonValidation
    from tyresim.models.season import RaceOutcome, SeasonFitResult


def report_dir(reports_dir: Path, season: int) -> Path:
    return reports_dir / "deg" / str(season)


def _num(value: float | None, fmt: str = ".3f") -> str:
    return "-" if value is None or not math.isfinite(value) else format(value, fmt)


def _ascii(text: str) -> str:
    return unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode()


def fits_summary(result: SeasonFitResult, cfg: Settings) -> list[dict[str, object]]:
    """One JSON-friendly record per race (fitted or not)."""
    rows: list[dict[str, object]] = []
    for race in result.races:
        row: dict[str, object] = {
            "round": race.round,
            "race_name": race.race_name,
            "model_ready_laps": len(race.frame),
            "skipped": race.skipped or None,
            "flags": [{"code": f.code, "message": f.message} for f in race.flags],
        }
        fit = race.fit
        if fit is not None:
            lo, hi = fit.interval("gamma", cfg.deg_interval_level)
            row["gamma"] = {"estimate": fit.gamma, "lo": lo, "hi": hi}
            row["compounds"] = {
                c: {
                    "c_number": fit.c_numbers.get(c),
                    "form": fit.spec.forms[c].name,
                    "beta": fit.beta(c),
                    "beta_lo": fit.interval(f"beta:{c}", cfg.deg_interval_level)[0],
                    "beta_hi": fit.interval(f"beta:{c}", cfg.deg_interval_level)[1],
                    "laps": fit.n_laps[c],
                    "stints": fit.n_stints[c],
                    "pooled_beta": _pooled(result, fit.season, fit.c_numbers.get(c), race.round),
                }
                for c in fit.spec.compounds
            }
            row["thin_compounds"] = list(fit.thin_compounds)
            row["sigma_pooled"] = fit.sigma_pooled
            row["cv_mae"] = fit.cv_mae
            row["cv_mae_linear"] = fit.cv_mae_linear
            row["multi_stint_drivers"] = fit.n_multi_stint_drivers
        rows.append(row)
    return rows


def _pooled(
    result: SeasonFitResult, season: int, c_number: int | None, round_num: int
) -> float | None:
    if result.season_deg is None or c_number is None:
        return None
    pooled = result.season_deg.pooled.get(c_number)
    slope = pooled.for_round(round_num) if pooled is not None else None
    return slope.pooled if slope is not None else None


def _clean_json(obj: object) -> object:
    if isinstance(obj, float):
        return round(obj, 6) if math.isfinite(obj) else None
    if isinstance(obj, dict):
        return {str(k): _clean_json(v) for k, v in obj.items()}
    if isinstance(obj, list | tuple):
        return [_clean_json(v) for v in obj]
    return obj


def fits_json(result: SeasonFitResult, cfg: Settings, validation_run: bool = True) -> str:
    payload = {
        "validation_run": validation_run,
        "not_ingested": {str(k): v for k, v in sorted(result.not_ingested.items())},
        "season": result.season,
        "config_hash": cfg.config_hash(),
        "interval_level": cfg.deg_interval_level,
        "gamma_mean": result.season_deg.gamma_mean if result.season_deg else None,
        "races": fits_summary(result, cfg),
    }
    return json.dumps(_clean_json(payload), indent=2, sort_keys=True) + "\n"


def _fit_line(race: RaceOutcome, cfg: Settings) -> str:
    fit = race.fit
    name = _ascii(race.race_name)
    if fit is None:
        return f"| {race.round} | {name} | - | - | - | - | - | not fitted: {_ascii(race.skipped)} |"
    lo, hi = fit.interval("gamma", cfg.deg_interval_level)
    betas = []
    for c in DRY_ORDER:
        if c in fit.spec.compounds:
            b_lo, b_hi = fit.interval(f"beta:{c}", cfg.deg_interval_level)
            cn = fit.c_numbers.get(c)
            label = f"C{cn}" if cn is not None else c[0]
            form = "" if fit.spec.forms[c].name == "linear" else f" ({fit.spec.forms[c].name})"
            betas.append(f"{label} {fit.beta(c):.3f} [{b_lo:.3f}, {b_hi:.3f}]{form}")
        else:
            betas.append("-")
    flags = ", ".join(f.code for f in race.flags) or "-"
    return (
        f"| {race.round} | {name} | {fit.gamma:+.3f} [{lo:+.3f}, {hi:+.3f}] | "
        + " | ".join(betas)
        + f" | {fit.sigma_pooled:.2f} | {flags} |"
    )


def report_markdown(
    result: SeasonFitResult, cfg: Settings, validation: SeasonValidation | None
) -> str:
    level = round(cfg.deg_interval_level * 100)
    lines = [
        f"# Tyre degradation: {result.season}",
        "",
        "Generated by `tyresim fit`. Every number below comes from that run.",
        "",
        f"Config hash `{cfg.config_hash()}`, seed {cfg.random_seed}. "
        f"Intervals are {level} % bootstrap intervals (driver-stints resampled).",
        "",
        "## Fitted models",
        "",
        "gamma = race-progress slope (fuel burn + track evolution, s/lap; negative = "
        "car getting faster). Compound columns: C-number, tyre slope beta (s lost per lap "
        "of tyre age), interval, and the curve form when it isn't plain linear.",
        "",
        "| Rd | Race | gamma | Hard | Medium | Soft | sigma (s) | Flags |",
        "|---:|---|---|---|---|---|---:|---|",
    ]
    lines += [_fit_line(r, cfg) for r in result.races]
    flagged = [(r, f) for r in result.races for f in r.flags]
    if flagged:
        lines += ["", "## Physics flags", ""]
        lines += [
            f"- R{r.round} {_ascii(r.race_name)}: `{f.code}`: {f.message}" for r, f in flagged
        ]
    if result.season_deg is not None:
        lines += [
            "",
            "## Season pooling (by C-number)",
            "",
            f"Mean gamma across fitted races: {result.season_deg.gamma_mean:+.3f} s/lap.",
            "",
            "| C-number | Races | Season mean beta | tau^2 (between-race variance) | Pooled? |",
            "|---|---:|---:|---:|---|",
        ]
        for c, p in sorted(result.season_deg.pooled.items()):
            lines.append(
                f"| C{c} | {len(p.races)} | {p.season_mean:.3f} | {_num(p.tau2, '.5f')} | "
                f"{'yes' if p.pooled else f'no (< {cfg.pooling_min_races} races)'} |"
            )
    if result.not_ingested:
        lines += ["", "## Rounds not in the data", ""]
        lines += [
            f"- R{rnd}: {_ascii(reason)}" for rnd, reason in sorted(result.not_ingested.items())
        ]
    if validation is not None:
        lines += ["", *validation_markdown(validation)]
    else:
        lines += [
            "",
            "## Held-out validation",
            "",
            "NOT RUN for this report (`--skip-validation`, or no race was fitted). The "
            "baseline comparison required by spec section 9 is missing.",
        ]
    return "\n".join(lines) + "\n"


def validation_markdown(v: SeasonValidation) -> list[str]:
    s = v.summary
    lines = [
        "## Held-out validation",
        "",
        "Anchored-stint protocol: the first laps of each held-out stint set its level, every "
        "model predicts the rest. MAE in seconds per lap; lower is better.",
        "",
        f"Headline comparisons (a race counts only with at least "
        f"{s.get('min_compare_stints')} scored stints):",
        "",
        "Within each race (stints held out, model refitted on the race's other stints; the "
        "curve shape was chosen on the full race, ADR 0003). Races where the structured "
        "model has the lower held-out MAE:",
        "",
        f"- vs constant pace: {s.get('beats_constant')} of {s.get('compared_constant')}",
        f"- vs linear deg without fuel/track correction: {s.get('beats_no_progress')} of "
        f"{s.get('compared_no_progress')}",
        f"- vs previous race's model (same C-number, same stints): {s.get('beats_prev_race')} "
        f"of {s.get('compared_prev_race')}",
        f"- GBM on residuals beat the structured model in {s.get('gbm_beats_structured')} of "
        f"{s.get('compared_gbm')} races",
        "",
        "Across races (spec section 9: slopes learned from other races, applied to this one). "
        "Races where the transferred curve beats constant pace on the same stints:",
        "",
        f"- leave-one-race-out: {s.get('loro_beats_constant')} of {s.get('compared_loro')}",
        f"- forward chaining (earlier races only): {s.get('fwd_beats_constant')} of "
        f"{s.get('compared_fwd')}",
        "",
        f"Stint-slope interval coverage (target {_num(_level(v), '.0%')}): parameter "
        f"{_num(_f(s.get('coverage_param')), '.0%')}, predictive "
        f"{_num(_f(s.get('coverage_predictive')), '.0%')} over {s.get('n_coverage')} stints. "
        f"CV folds skipped (unidentifiable or optimiser failure): {s.get('folds_skipped')}; "
        f"scored folds left out of the coverage (no bootstrap interval): "
        f"{s.get('calibration_folds_skipped')}; fold and calibration fits that hit max_iter: "
        f"{s.get('fits_not_converged')}.",
        "",
        "LORO and Fwd columns show the transferred curve's MAE with constant pace on the same "
        "stints in brackets.",
        "",
        "| Rd | Race | Stints | Structured | Constant | No fuel corr. | GBM | Prev race (vs ours) "
        "| LORO (const) | Fwd chain (const) | Slope err |",
        "|---:|---|---:|---:|---:|---:|---:|---|---|---|---:|",
    ]
    for r in v.races:
        if r.n_stints == 0:
            lines.append(
                f"| {r.round} | {_ascii(r.race_name)} | 0 | {r.note or '-'} | | | | | | | |"
            )
            continue
        prev = (
            f"{_num(r.mae_prev)} ({_num(r.mae_structured_on_prev)}, n={r.n_stints_prev})"
            if r.n_stints_prev
            else "-"
        )
        lines.append(
            f"| {r.round} | {_ascii(r.race_name)} | {r.n_stints} | {_num(r.mae['structured'])} | "
            f"{_num(r.mae['constant'])} | {_num(r.mae['no_progress'])} | {_num(r.mae['gbm'])} | "
            f"{prev} | {_num(r.mae_loro)} ({_num(r.mae_constant_on_transfer)}) | "
            f"{_num(r.mae_fwd)} ({_num(r.mae_constant_on_fwd)}) | "
            f"{_num(r.slope_error.get('structured'), '.4f')} |"
        )
    return lines


def _f(value: object) -> float | None:
    return float(value) if isinstance(value, int | float) else None


def _level(v: SeasonValidation) -> float | None:
    level = v.summary.get("interval_level")
    return float(level) if isinstance(level, int | float) else None
