"""
Text and Markdown views of a reactive Safety Car policy result (`tyresim policy`).

The question each row answers: "if we run this plan, should we box under a
Safety Car, in which laps, and what does that buy us?" Savings are the fixed
plan's race time minus the policy's, race by race on the same simulated
races, so they measure the rule and nothing else. Most simulated races have
no Safety Car in the window, so the average saving is small even when a
reaction saves many seconds on the races where it happens: both are shown,
the average with its standard error, so a rule within simulation noise is
visibly so ("not confirmed").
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


def rule_text(s: PolicyStats) -> str:
    """The rule, or why there is none: shared by the report and the app."""
    if s.policy.reacts:
        return s.policy.rule
    return f"no reaction: {s.no_reaction_reason}" if s.no_reaction_reason else "no reaction"


def confirmed_text(s: PolicyStats) -> str:
    return "-" if s.confirmed is None else ("yes" if s.confirmed else "not confirmed")


def _when_hit(s: PolicyStats) -> str:
    return "-" if s.saving_when_triggered is None else f"{s.saving_when_triggered:+.1f}"


def _plan(s: PolicyStats) -> str:
    return s.policy.base.label + (" (baseline)" if s.is_baseline else "")


def header_lines(result: PolicyResult, race: RaceModel) -> list[str]:
    p, h = race.pit, race.hazard
    car = "median car" if race.driver is None else f"car {race.driver}"
    lines = [
        f"{result.season} R{result.round:02d} {_ascii(result.race_name)}: {result.n_laps} laps, "
        f"{result.n_sims} simulated races, {car}",
        f"Pit loss {p.median_s:.1f} s, under SC x{p.multiplier['SC']:.2f}, under VSC "
        f"x{p.multiplier['VSC']:.2f}. P(at least one SC/VSC) ~{h.p_any(race.n_laps):.0%}.",
        f"Windows chosen on the draws of seed {result.seed} (a rule must save at least "
        f"{result.min_gain_s:g} s there); every number below is from independent draws "
        f"(seed {result.scoring_seed}). Triggers searched: "
        f"{', '.join(kinds_label(k) for k in result.kinds_options)}.",
    ]
    note = result.context.get("baseline_note")
    if not any(s.is_baseline for s in result.rows):
        lines.append(f"Baseline: none ({note or 'no real plan to compare'}).")
    elif note:
        lines.append(f"Baseline note: {_ascii(str(note))}")
    return lines


def _columns(s: PolicyStats) -> list[str]:
    return [
        _plan(s),
        rule_text(s),
        f"{s.saving_mean:+.2f} +/- {s.saving_se:.2f}",
        confirmed_text(s),
        _pct(s.trigger_rate),
        _when_hit(s),
        _pct(s.p_faster),
        _pct(s.p_slower),
        f"{s.vs_best_fixed_s:+.2f} +/- {s.vs_best_fixed_se:.2f}",
        clock(s.policy_mean),
        f"{clock(s.policy_p10)} / {clock(s.policy_p50)} / {clock(s.policy_p90)}",
        clock(s.policy_cvar90),
    ]


HEADINGS = [
    "Plan",
    "Reaction rule",
    "Saving (s)",
    "Confirmed",
    "Reacts",
    "Saving if reacts (s)",
    "Faster",
    "Slower",
    "Vs fastest fixed (s)",
    "Policy mean",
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
    """The verdict: is any confirmed rule clearly faster than the fastest fixed plan?

    "Clearly" = faster by more than confirm_z paired standard errors, race by
    race on the scoring draws. Rules that aren't confirmed, or margins inside
    the noise, are never presented as wins.
    """
    if not result.rows:
        return "No plans evaluated."
    z = result.confirm_z
    fixed = min(result.rows, key=lambda s: (s.fixed_mean, s.policy.base.label))
    better = [
        s for s in result.rows if s.confirmed and s.vs_best_fixed_s + z * s.vs_best_fixed_se < 0
    ]
    if not better:
        own = (
            f"its rule ({fixed.policy.rule}) is not confirmed: saves "
            f"{fixed.saving_mean:+.2f} +/- {fixed.saving_se:.2f} s"
            if fixed.policy.reacts and not fixed.confirmed
            else rule_text(fixed)
        )
        return (
            f"Fastest fixed plan: {fixed.policy.base.label}; no reaction rule is clearly faster "
            f"({own})."
        )
    best = min(better, key=lambda s: (s.policy_mean, s.policy.base.label))
    if best.policy.base == fixed.policy.base:
        return (
            f"Fastest plan: {fixed.policy.base.label}; its rule ({best.policy.rule}) saves "
            f"{best.saving_mean:.2f} +/- {best.saving_se:.2f} s on average."
        )
    return (
        f"Fastest fixed plan: {fixed.policy.base.label}. With a reaction rule, "
        f"{best.policy.label} is faster by {-best.vs_best_fixed_s:.2f} +/- "
        f"{best.vs_best_fixed_se:.2f} s."
    )


def footer_lines(result: PolicyResult) -> list[str]:
    return [
        "Saving = fixed plan time - policy time, race by race on the same simulated races "
        "(positive: the rule helps), with its standard error. 'Confirmed': the saving on "
        f"these independent races is more than {result.confirm_z:g} standard errors above "
        "zero. 'Reacts' is "
        "the share of races where the rule fired; most races have no Safety Car in the "
        "window, so the average saving is small even when a reaction is worth seconds. "
        "'Vs fastest fixed': this policy against the fastest fixed plan in the table "
        "(negative: faster).",
        "A reaction moves the plan's next stop to the first lap of the Safety Car (or VSC), "
        "if the plan still obeys the stint rules; at most one reaction per race. The SC stop "
        "cost is an assumed config value (it can't be measured from lap times), and the "
        "savings scale with it. Time only: in a real race most of the field pits too "
        "(queues, lost places), which this single-car model doesn't see, so the savings are "
        "likely optimistic.",
    ]


def policy_text(result: PolicyResult, race: RaceModel) -> str:
    return "\n".join(
        [
            *header_lines(result, race),
            "",
            *table_lines(result),
            "",
            summary_line(result),
            "",
            *footer_lines(result),
        ]
    )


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
        *footer_lines(result),
    ]
    return "\n".join(lines) + "\n"
