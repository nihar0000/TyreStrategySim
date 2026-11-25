"""
Season report of the strategy inputs: pit loss, Safety Car risk, race facts.

Written by `tyresim fit` to reports/strategy_inputs/<season>/report.{md,json}
from the saved artifacts only. Every season-level number carries its source
(data or config fallback). Season numbers here use every race; the
simulator recomputes them leaving out the race being simulated, so its
per-race values differ slightly. Each race's Safety Car risk already leaves
that race out, as the simulator does.
Plain ASCII, no timestamps: re-running on the same artifacts gives the same bytes.
"""

from __future__ import annotations

import json
import math
from typing import TYPE_CHECKING, Any

from tyresim.data.clean import NEUTRAL_SC, NEUTRAL_VSC
from tyresim.models.pit_loss import neutral_multipliers, slow_stop_tail
from tyresim.models.safety_car import KINDS, ScHazard, estimate_hazard

if TYPE_CHECKING:
    from collections.abc import Sequence
    from pathlib import Path

    from tyresim.config import Settings
    from tyresim.features.race_facts import RaceFacts
    from tyresim.models.pit_loss import PitLossModel


def report_dir(reports_dir: Path, season: int) -> Path:
    return reports_dir / "strategy_inputs" / str(season)


def p_any_neutralisation(hazard: ScHazard, n_laps: int) -> float:
    """P(at least one SC or VSC in the race), ignoring overlaps between periods."""
    return hazard.p_any(n_laps)


def _num(value: float | None, fmt: str = ".1f") -> str:
    """Format a number; None or NaN (no data) prints as '-'."""
    return "-" if value is None or not math.isfinite(value) else format(value, fmt)


def _finite(value: float) -> float | None:
    return round(value, 6) if math.isfinite(value) else None


def _ascii(text: str) -> str:
    import unicodedata

    return unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode()


def _plan(compounds: Sequence[str], pit_laps: Sequence[int]) -> str:
    parts = [compounds[0][0]]
    for lap, c in zip(pit_laps, compounds[1:], strict=True):
        parts += [str(lap), c[0]]
    return "-".join(parts)


def build_report(
    season: int,
    facts_all: Sequence[RaceFacts],
    pit_models: Sequence[PitLossModel],
    cfg: Settings,
) -> dict[str, Any]:
    """Everything the report shows, as JSON-ready data."""
    facts = sorted((f for f in facts_all if f.season == season), key=lambda f: f.round)
    pit_by_round = {m.round: m for m in pit_models}
    tail = slow_stop_tail(pit_models, cfg, exclude=None)
    mults = neutral_multipliers(pit_models, cfg, exclude=None)
    races: list[dict[str, Any]] = []
    for f in facts:
        hazard = estimate_hazard(
            facts_all, season=season, round_num=f.round, venue=f.venue, cfg=cfg
        )
        pit = pit_by_round.get(f.round)
        q1, q3 = pit.green_quartiles if pit is not None else (math.nan, math.nan)
        races.append(
            {
                "round": f.round,
                "race_name": f.race_name,
                "venue": f.venue,
                "n_laps": f.n_laps,
                "dry": f.dry,
                "baseline": None
                if f.baseline is None
                else {
                    "plan": _plan(f.baseline.compounds, f.baseline.pit_laps),
                    "drivers": f.baseline.n_drivers,
                    "finishers": f.baseline.n_finishers,
                },
                "stint_caps": dict(f.stint_caps),
                "sc_events": [[e.kind, e.start_lap, e.end_lap] for e in f.sc_events],
                "pit": None
                if pit is None
                else {
                    "usable": pit.usable,
                    "n_green": pit.n_green,
                    "green_median_s": _finite(pit.green_median),
                    "green_iqr_s": [_finite(q1), _finite(q3)],
                    "median_se_s": _finite(pit.green_median_se),
                    "lane_median_s": _finite(pit.lane_median),
                    "n_sc": int(pit.losses(NEUTRAL_SC).size),
                    "n_vsc": int(pit.losses(NEUTRAL_VSC).size),
                    "counts": vars(pit.counts),
                    "flags": [fl.code for fl in pit.flags],
                },
                "safety_car": {
                    "per_100_laps": {k: _finite(100 * hazard.rate[k]) for k in KINDS},
                    "venue_rr": _finite(hazard.venue_rr),
                    "venue_observed": hazard.venue_observed,
                    "venue_expected": _finite(hazard.venue_expected),
                    "venue_races": hazard.venue_races,
                    "p_lap1": _finite(hazard.p_lap1),
                    "p_any": _finite(p_any_neutralisation(hazard, f.n_laps)),
                    "lap_factor": {k: _finite(hazard.lap_factor[k]) for k in KINDS},
                    "flags": [fl.code for fl in hazard.flags],
                },
                "notes": list(f.notes),
            }
        )
    one = (
        estimate_hazard(facts_all, season=season, round_num=0, venue=None, cfg=cfg)
        if facts
        else None
    )
    return {
        "season": season,
        "config_hash": cfg.config_hash(),
        "slow_stop_tail": {
            "p_slow": _finite(tail.p_slow),
            "mean_excess_s": _finite(tail.mean_excess_s),
            "threshold_s": tail.threshold_s,
            "source": tail.source,
        },
        "pit_multipliers": {
            k: {"value": _finite(m.value), "source": m.source} for k, m in mults.items()
        },
        "season_safety_car": None
        if one is None
        else {
            "per_100_laps": {k: _finite(100 * one.season_rate[k]) for k in KINDS},
            "lap_factor": {k: _finite(one.lap_factor[k]) for k in KINDS},
            "durations": {k: list(one.durations[k]) for k in KINDS},
            "sources": dict(one.sources),
        },
        "races": races,
    }


def report_json(data: dict[str, Any]) -> str:
    return json.dumps(data, indent=2, sort_keys=True, allow_nan=False) + "\n"


def report_markdown(data: dict[str, Any]) -> str:
    """Human-readable version of build_report's data."""
    season = data["season"]
    lines = [
        f"# Strategy inputs {season}: pit loss and Safety Car risk",
        "",
        f"Config hash `{data['config_hash']}`. Built from the saved race-facts and pit-loss "
        "artifacts. Season numbers use every race; the simulator recomputes them leaving out "
        "the race being simulated. Each race's Safety Car risk below already leaves it out.",
        "",
        "## Season numbers",
        "",
    ]
    tail = data["slow_stop_tail"]
    lines.append(
        f"- Slow-stop tail: P(slow) = {_num(tail['p_slow'], '.3f')}, excess beyond "
        f"{tail['threshold_s']:g} s ~ exponential, mean {_num(tail['mean_excess_s'])} s "
        f"({tail['source']})."
    )
    for kind, m in data["pit_multipliers"].items():
        lines.append(f"- Pit loss under {kind}: x{_num(m['value'], '.2f')} ({m['source']}).")
    sc = data["season_safety_car"]
    if sc is not None:
        lines.append(
            "- Deployments per 100 green laps: "
            f"SC {_num(sc['per_100_laps'][NEUTRAL_SC], '.2f')}, "
            f"VSC {_num(sc['per_100_laps'][NEUTRAL_VSC], '.2f')} "
            f"({sc['sources'].get('rate:SC', '')}; {sc['sources'].get('rate:VSC', '')})."
        )
        lines.append(
            f"- Lap time under SC x{_num(sc['lap_factor'][NEUTRAL_SC], '.2f')}, "
            f"under VSC x{_num(sc['lap_factor'][NEUTRAL_VSC], '.2f')}; "
            f"{sc['sources'].get('lap1', '')} (all seasons)."
        )
    lines += [
        "",
        "## Pit loss per race",
        "",
        "Green stop: (in-lap + out-lap) minus the degradation model's laps for that car. "
        "Median [IQR] in seconds; SE is the median's standard error (sampled by the simulator). "
        "Lane = OpenF1 pit-lane time, a cross-check only.",
        "",
        "| R | Race | Venue | Green stops | Median [IQR] | SE | Lane | SC / VSC stops | Flags |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for r in data["races"]:
        p = r["pit"]
        if p is None:
            continue
        iqr = p["green_iqr_s"]
        lines.append(
            f"| {r['round']} | {_ascii(r['race_name'])} | {r['venue'] or '-'} | {p['n_green']} | "
            f"{_num(p['green_median_s'])} [{_num(iqr[0])}, "
            f"{_num(iqr[1])}] | {_num(p['median_se_s'], '.2f')} | "
            f"{_num(p['lane_median_s'])} | {p['n_sc']} / {p['n_vsc']} | "
            f"{', '.join(p['flags']) or '-'} |"
        )
    lines += [
        "",
        "## Safety Car risk and race facts",
        "",
        "Per 100 green laps after lap 1, venue-adjusted. RR = venue relative risk "
        "(observed / expected deployments at this venue in other races, shrunk to 1). "
        "P(any) = probability of at least one SC or VSC.",
        "",
        "| R | Race | Laps | Actual SC/VSC | SC / VSC per 100 | RR (obs/exp, races) | P(any) "
        "| Baseline | Stint caps |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for r in data["races"]:
        s = r["safety_car"]
        actual = ", ".join(f"{k} {a}-{b}" for k, a, b in r["sc_events"]) or "none"
        base = r["baseline"]
        plan = f"{base['plan']} ({base['drivers']}/{base['finishers']})" if base else "-"
        caps = " ".join(f"{c[0]}{n}" for c, n in sorted(r["stint_caps"].items()))
        wet = "" if r["dry"] else " (wet)"
        lines.append(
            f"| {r['round']} | {_ascii(r['race_name'])}{wet} | {r['n_laps']} | {actual} | "
            f"{_num(s['per_100_laps'][NEUTRAL_SC], '.2f')} / "
            f"{_num(s['per_100_laps'][NEUTRAL_VSC], '.2f')} | "
            f"{_num(s['venue_rr'], '.2f')} ({s['venue_observed']}/"
            f"{_num(s['venue_expected'], '.2f')}, {s['venue_races']}) | "
            f"{_num(s['p_any'], '.2f')} | "
            f"{plan} | "
            f"{caps or '-'} |"
        )
    notes = [(r["round"], n) for r in data["races"] for n in r["notes"]]
    if notes:
        lines += ["", "## Notes", ""]
        lines += [f"- R{rnd}: {n}" for rnd, n in notes]
    return "\n".join(lines) + "\n"
