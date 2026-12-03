"""
Text and Markdown views of a reactive Safety Car policy result (`tyresim policy`).

The question each row answers: "if we run this plan, should we box under a
Safety Car, in which laps, and what does that buy us?" Savings are the fixed
plan's race time minus the policy's, race by race on the same simulated
races, so they measure the rule and nothing else. Most simulated races have
no Safety Car in the window, so the average saving is small even when a
reaction saves many seconds on the races where it happens: both are shown.
"""

from __future__ import annotations

import unicodedata
from typing import TYPE_CHECKING

from tyresim.eval.optimise_report import clock
from tyresim.sim.policy import kinds_label

if TYPE_CHECKING:
    from tyresim.sim.policy import PolicyResult, PolicyStats
    from tyresim.sim.race import RaceModel


def _ascii(text: str) -> str:
    """The console output must print on any terminal."""
    return unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode()


def _pct(x: float) -> str:
    return f"{100 * x:.0f}%"


def _rule(s: PolicyStats) -> str:
    p = s.policy
    if p.window is None:
        return "no reaction"
    a, b = p.window
    laps = f"lap {a}" if a == b else f"laps {a}-{b}"
    return f"box on first {kinds_label(p.kinds)}, {laps}"


def _when_hit(s: PolicyStats) -> str:
    return "-" if s.saving_when_triggered is None else f"{s.saving_when_triggered:+.1f}"


def _plan(s: PolicyStats) -> str:
    return s.policy.base.label + (" (baseline)" if s.is_baseline else "")


def header_lines(result: PolicyResult, race: RaceModel) -> list[str]:
    p, h = race.pit, race.hazard
    car = "median car" if race.driver is None else f"car {race.driver}"
    return [
        f"{result.season} R{result.round:02d} {_ascii(result.race_name)}: {result.n_laps} laps, "
        f"{result.n_sims} simulated races, {car}",
        f"Pit loss {p.median_s:.1f} s, under SC x{p.multiplier['SC']:.2f}, under VSC "
        f"x{p.multiplier['VSC']:.2f}. P(at least one SC/VSC) ~{h.p_any(race.n_laps):.0%}.",
        f"Windows chosen on the draws of seed {result.seed}; every number below is from "
        f"independent draws (seed {result.scoring_seed}). Triggers searched: "
        f"{', '.join(kinds_label(k) for k in result.kinds_options)}.",
    ]


def _columns(s: PolicyStats) -> list[str]:
    return [
        _plan(s),
        _rule(s),
        clock(s.fixed_mean),
        clock(s.policy_mean),
        f"{s.saving_mean:+.2f}",
        _pct(s.trigger_rate),
        _when_hit(s),
        _pct(s.p_faster),
        _pct(s.p_slower),
        f"{clock(s.policy_p10)} / {clock(s.policy_p50)} / {clock(s.policy_p90)}",
        clock(s.policy_cvar90),
    ]


HEADINGS = [
    "Plan",
    "Reaction rule",
    "Fixed mean",
    "Policy mean",
    "Saving (s)",
    "Reacts",
    "Saving if reacts (s)",
    "Faster",
    "Slower",
    "Policy P10 / P50 / P90",
    "CVaR90",
]


def table_lines(result: PolicyResult) -> list[str]:
    rows = [HEADINGS, *(_columns(s) for s in result.rows)]
    widths = [max(len(r[i]) for r in rows) for i in range(len(HEADINGS))]
    out = ["  ".join(c.ljust(w) for c, w in zip(r, widths, strict=True)).rstrip() for r in rows]
    out.insert(1, "-" * len(out[0]))
    return out


def summary_line(result: PolicyResult) -> str:
    """Fastest fixed plan vs the fastest plan once a reaction rule is allowed."""
    if not result.rows:
        return "No plans evaluated."
    fixed = min(result.rows, key=lambda s: (s.fixed_mean, s.policy.base.label))
    best = result.rows[0]  # rows are sorted by policy mean
    if best.policy.base == fixed.policy.base:
        verdict = (
            f"its rule saves {best.saving_mean:+.2f} s on average"
            if best.policy.reacts
            else "no reaction rule helps it"
        )
        return f"Fastest plan: {fixed.policy.base.label}; {verdict}."
    return (
        f"Fastest fixed plan: {fixed.policy.base.label}. Fastest with a reaction rule: "
        f"{best.policy.label} ({best.policy_mean - fixed.fixed_mean:+.2f} s vs that fixed plan)."
    )


def footer_lines() -> list[str]:
    return [
        "Saving = fixed plan time - policy time, race by race on the same simulated races "
        "(positive: the rule helps). 'Reacts' is the share of races where the rule fired; "
        "most races have no Safety Car in the window, so the average saving is small even "
        "when a reaction is worth many seconds.",
        "A reaction moves the plan's next stop to the first lap of the Safety Car, if the "
        "plan still obeys the stint rules; one reaction per race. Time only: in a real race "
        "most of the field pits too (queues, lost places), which this single-car model "
        "doesn't see, so the savings are an upper bound.",
    ]


def policy_text(result: PolicyResult, race: RaceModel) -> str:
    return "\n".join([*header_lines(result, race), "", *table_lines(result), "", *footer_lines()])


def policy_markdown(result: PolicyResult, race: RaceModel) -> str:
    lines = [
        f"# Safety Car reactions: {result.season} R{result.round} {_ascii(result.race_name)}",
        "",
        *(f"- {line}" for line in header_lines(result, race)),
        "",
        "| " + " | ".join(HEADINGS) + " |",
        "|" + "---|" * len(HEADINGS),
        *("| " + " | ".join(_columns(s)) + " |" for s in result.rows),
        "",
        f"**{summary_line(result)}**",
        "",
        *footer_lines(),
    ]
    return "\n".join(lines) + "\n"
