"""
Text and Markdown views of an optimiser result (`tyresim optimise`).

The console table is ASCII only (it must print on any terminal). Gaps are
shown against the best plan, race by race under the same simulated
conditions, because that is what a strategist compares; absolute race
times swing by minutes with Safety Car luck, which hits every plan alike.
"""

from __future__ import annotations

import math
import unicodedata
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from tyresim.sim.optimise import OptimiseResult, PlanStats
    from tyresim.sim.race import RaceModel


def _ascii(text: str) -> str:
    return unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode()


def clock(seconds: float) -> str:
    """5381.27 -> '1:29:41.3'."""
    if not math.isfinite(seconds):
        return "NaN"
    tenths = round(seconds * 10)  # round first, so 59.97 s becomes 1:00.0, never 0:59.100
    hours, rest = divmod(tenths, 36_000)
    minutes, rest = divmod(rest, 600)
    return f"{hours}:{minutes:02d}:{rest // 10:02d}.{rest % 10}"


def _pct(x: float | None) -> str:
    return "-" if x is None else f"{100 * x:.0f}%"


def _window(result: OptimiseResult, plan: PlanStats) -> str:
    parts = [
        f"{w.first}" if w.first == w.last else f"{w.first}-{w.last}"
        for w in result.windows_for(plan.strategy.family)
    ]
    return ", ".join(parts) or "-"


def header_lines(result: OptimiseResult, race: RaceModel) -> list[str]:
    p, h = race.pit, race.hazard
    excluded = ", ".join(f"{c} ({why})" for c, why in race.excluded_compounds.items())
    car = "median car" if race.driver is None else f"car {race.driver}"
    p_any = h.p_any(race.n_laps)
    lines = [
        f"{result.season} R{result.round:02d} {_ascii(result.race_name)}: {result.n_laps} laps, "
        f"{result.n_sims} simulated races per plan, seed {result.seed}, {car}",
        f"Stage 1 scored {result.n_candidates:,} legal plans; {result.n_simulated} went to the "
        "Monte Carlo stage.",
        f"Pit loss {p.median_s:.1f} s (median, +/-{p.median_se_s:.1f} s), under SC "
        f"x{p.multiplier['SC']:.2f}, under VSC x{p.multiplier['VSC']:.2f}. "
        f"P(at least one SC/VSC) ~{p_any:.0%} (venue risk x{h.venue_rr:.2f}).",
        f"Compounds: {', '.join(race.compounds)}"
        + (f"; left out: {excluded}" if excluded else "")
        + f". Slopes: {race.beta_source}.",
        f"Fresh-tyre offsets: {race.offset_source}.",
    ]
    return lines


def table_lines(result: OptimiseResult) -> list[str]:
    """The ranked table, one row per compound sequence."""
    head = (
        f"{'#':>2}  {'Plan':<17}{'Stops':>5}  {'Pit window':<22}{'Mean time':>11}  "
        f"{'Gap':>6}  {'Gap P10..P90':>14}  {'Beats best':>10}  {'Beats base':>10}  "
        f"{'Rank no SC/SC':>13}  {'Race P10 / P50 / P90':>32}  {'CVaR90':>10}"
    )
    lines = [head, "-" * len(head)]
    best = result.rows[0].mean if result.rows else math.nan
    for i, r in enumerate(result.rows, 1):
        gap = r.mean - best
        lines.append(
            f"{i:>2}  {r.strategy.label:<17}{r.strategy.n_stops:>5}  {_window(result, r):<22}"
            f"{clock(r.mean):>11}  {gap:>+6.1f}  {f'{r.gap_p10:+.1f}..{r.gap_p90:+.1f}':>14}  "
            f"{('-' if i == 1 else _pct(r.p_beats_best)):>10}  {_pct(r.p_beats_baseline):>10}  "
            f"{f'{r.rank_no_sc} / {r.rank_forced_sc}':>13}  "
            f"{f'{clock(r.p10)} / {clock(r.p50)} / {clock(r.p90)}':>32}  {clock(r.cvar90):>10}"
        )
    return lines


def footer_lines(result: OptimiseResult, race: RaceModel) -> list[str]:
    lines: list[str] = []
    b = result.baseline
    if b is not None and result.rows:
        lines.append(
            f"Baseline (most common real plan): {b.strategy.label}, mean {clock(b.mean)} "
            f"({b.mean - result.rows[0].mean:+.1f} s vs the best plan)"
            + (f"; {result.baseline_note}" if result.baseline_note else "")
        )
    else:
        lines.append(f"Baseline: none ({result.baseline_note})")
    if race.flags:
        lines.append(f"Flags: {', '.join(race.flags)}")
    lines.append(
        "Times are model race time (sum of modelled laps; the standing start, the same for "
        "every plan, is left out). Gap P10..P90 and 'Beats' compare plans race by race under "
        "the same simulated conditions. Ranks: with Safety Cars off / with one forced. Pit "
        "windows are per stop: each stop's own range within the window tolerance of the "
        "plan's best, taken alone."
    )
    return lines


def optimise_text(result: OptimiseResult, race: RaceModel) -> str:
    return "\n".join(
        [*header_lines(result, race), "", *table_lines(result), "", *footer_lines(result, race)]
    )


def optimise_markdown(result: OptimiseResult, race: RaceModel) -> str:
    lines = [
        f"# Strategy: {result.season} R{result.round} {_ascii(result.race_name)}",
        "",
        *(f"- {line}" for line in header_lines(result, race)),
        "",
        "| # | Plan | Stops | Pit window | Mean time | Gap (s) | Gap P10..P90 | Beats best | "
        "Beats baseline | Rank no SC / SC | Race P10 / P50 / P90 | CVaR90 |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    best = result.rows[0].mean if result.rows else math.nan
    for i, r in enumerate(result.rows, 1):
        lines.append(
            f"| {i} | {r.strategy.label} | {r.strategy.n_stops} | {_window(result, r)} | "
            f"{clock(r.mean)} | {r.mean - best:+.1f} | {r.gap_p10:+.1f}..{r.gap_p90:+.1f} | "
            f"{'-' if i == 1 else _pct(r.p_beats_best)} | {_pct(r.p_beats_baseline)} | "
            f"{r.rank_no_sc} / {r.rank_forced_sc} | {clock(r.p10)} / {clock(r.p50)} / "
            f"{clock(r.p90)} | {clock(r.cvar90)} |"
        )
    lines += ["", *footer_lines(result, race)]
    return "\n".join(lines) + "\n"
