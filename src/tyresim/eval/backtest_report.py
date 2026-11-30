"""
Season report: `tyresim report --season S` -> reports/<S>/index.md and index.html.

Pure rendering. It reads what the pipeline already wrote and never runs a
simulation:
  - reports/backtest/<S>/backtest.json  (tyresim backtest)
  - reports/deg/<S>/validation.json     (tyresim fit: held-out deg validation)
  - reports/deg/<S>/fits.json           (tyresim fit: physics flags per race)
Every number in the report comes from those files, so the report can't show
anything the pipeline didn't produce.
"""

from __future__ import annotations

import html
import json
import unicodedata
from typing import TYPE_CHECKING, Any

from tyresim.eval.backtest import BACKTEST_VERSION
from tyresim.viz.plots import figures_html, regret_figure, stops_figure, windows_figure

if TYPE_CHECKING:
    from pathlib import Path

    import plotly.graph_objects as go


class ReportError(RuntimeError):
    """An input the report needs is missing or unreadable."""


def _ascii(text: str) -> str:
    return unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode()


def _load(path: Path, how: str) -> dict[str, Any]:
    if not path.exists():
        msg = f"{path} is missing; run `{how}` first"
        raise ReportError(msg)
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        msg = f"{path} is unreadable ({exc}); re-run `{how}`"
        raise ReportError(msg) from exc
    if not isinstance(data, dict):
        msg = f"{path} is not a JSON object; re-run `{how}`"
        raise ReportError(msg)
    return data


def load_inputs(reports_dir: Path, season: int) -> dict[str, Any]:
    """The pipeline outputs the report renders (deg files are optional)."""
    backtest = _load(
        reports_dir / "backtest" / str(season) / "backtest.json",
        f"tyresim backtest --season {season}",
    )
    if backtest.get("version") != BACKTEST_VERSION:
        msg = (
            f"backtest.json is {backtest.get('version')!r}, this report reads {BACKTEST_VERSION}; "
            f"re-run `tyresim backtest --season {season}`"
        )
        raise ReportError(msg)
    if backtest.get("default_variant") not in backtest.get("variants", {}):
        msg = (
            "backtest.json names no valid default variant; "
            f"re-run `tyresim backtest --season {season}`"
        )
        raise ReportError(msg)
    if backtest.get("season") != season:
        msg = f"backtest.json is for season {backtest.get('season')}, not {season}"
        raise ReportError(msg)
    deg_dir = reports_dir / "deg" / str(season)
    validation = (
        _load(deg_dir / "validation.json", f"tyresim fit --season {season}")
        if (deg_dir / "validation.json").exists()
        else None
    )
    fits = (
        _load(deg_dir / "fits.json", f"tyresim fit --season {season}")
        if (deg_dir / "fits.json").exists()
        else None
    )
    return {"backtest": backtest, "validation": validation, "fits": fits}


# ---------------------------------------------------------------------------
# Formatting
# ---------------------------------------------------------------------------


def _s(x: float | None, fmt: str = "+.1f") -> str:
    return "-" if x is None else f"{x:{fmt}} s"


def _rate(d: dict[str, Any]) -> str:
    # The percentage comes from the counts, not the stored (rounded) rate:
    # 58/147 is 39 %, while the 3-decimal rate 0.395 would print 40 %.
    if d["judged"] == 0:
        return "-"
    return f"{d['hits']}/{d['judged']} ({d['hits'] / d['judged']:.0%})"


# Public name for callers outside the report (the Streamlit home page).
rate_text = _rate


def _yes(x: bool | None) -> str:
    return "-" if x is None else ("yes" if x else "no")


def _windows(r: dict[str, Any]) -> str:
    return ", ".join(f"stop {s}: L{a}-{b}" for s, a, b in r["windows"]) or "-"


# ---------------------------------------------------------------------------
# Content, as rows (shared by Markdown and HTML)
# ---------------------------------------------------------------------------


def headline_rows(summary: dict[str, Any]) -> list[tuple[str, str]]:
    tol = summary["tolerance_s"]
    rm, rr = summary["regret_model"], summary["regret_replay"]
    return [
        ("Races backtested", str(summary["n_races"])),
        (
            "Median regret of the top 10 (modelled Safety Cars), median over races",
            _s(rm["median_s"]),
        ),
        ("Same, with the race's real Safety Cars replayed", _s(rr["median_s"])),
        (
            f"Races where the top 10's median regret is <= {tol:g} s (modelled SC)",
            _rate(rm["within_tolerance"]),
        ),
        ("Same, real Safety Cars replayed", _rate(rr["within_tolerance"])),
        (
            "Top-10 drivers who stopped inside the window for the sequence they ran",
            _rate(summary["window_hit_drivers"]),
        ),
        (
            "Races whose baseline plan is inside its sequence's window",
            _rate(summary["window_hit_baseline"]),
        ),
        (
            "Recommended stop count = the top 10's single most common "
            f"(ties not judged: {summary['stop_ties']})",
            _rate(summary["stop_agreement"]),
        ),
        (
            "Recommended compound sequence = the top 10's single most common "
            f"(ties not judged: {summary['sequence_ties']})",
            _rate(summary["sequence_agreement"]),
        ),
        (
            "Scored top-10 plans with a known bias: used sets / unconfirmed stops / "
            "short of full distance / outside the search space",
            " / ".join(
                str(summary["biased_plans"].get(k, 0))
                for k in ("n_used_sets", "n_unconfirmed", "n_partial_distance", "n_outside_search")
            ),
        ),
        (
            "Recommended stops (races)",
            ", ".join(f"{k}-stop: {v}" for k, v in summary["recommended_stops"].items()) or "-",
        ),
    ]


def variant_rows(variants: dict[str, Any]) -> tuple[list[str], list[list[str]]]:
    head = ["Measure", "Fix on (pooled gaps + order guard)", "Fix off (raw race offsets)"]
    on, off = variants["fix_on"]["summary"], variants["fix_off"]["summary"]
    rows = [
        [
            "Median regret, modelled SC",
            _s(on["regret_model"]["median_s"]),
            _s(off["regret_model"]["median_s"]),
        ],
        [
            "Mean regret, modelled SC",
            _s(on["regret_model"]["mean_s"]),
            _s(off["regret_model"]["mean_s"]),
        ],
        [
            "Median regret, real SC replayed",
            _s(on["regret_replay"]["median_s"]),
            _s(off["regret_replay"]["median_s"]),
        ],
        ["Window hit (drivers)", _rate(on["window_hit_drivers"]), _rate(off["window_hit_drivers"])],
        ["Stop-count agreement", _rate(on["stop_agreement"]), _rate(off["stop_agreement"])],
        [
            "Compound-sequence agreement",
            _rate(on["sequence_agreement"]),
            _rate(off["sequence_agreement"]),
        ],
    ]
    return head, rows


def race_rows(races: list[dict[str, Any]]) -> tuple[list[str], list[list[str]]]:
    head = [
        "Rd",
        "Race",
        "Recommended",
        "Window",
        "Baseline (regret model / replay)",
        "Top-10 median regret (model / replay)",
        "Window hits",
        "Stops agree",
        "Scored",
        "Biased (used / unconf. / short / outside)",
        "Flags",
    ]
    rows = []
    for r in races:
        br = r["baseline_regret"]
        base = (
            f"{r['baseline']} ({_s(br['model']['mean_s'])} / {_s(br['replay']['mean_s'])})"
            if r["baseline"] and br
            else "-"
        )
        mr = r["median_regret_s"]
        flags = r["flags"]
        rows.append(
            [
                str(r["round"]),
                _ascii(r["race_name"]),
                r["recommended"],
                _windows(r),
                base,
                f"{_s(mr['model'])} / {_s(mr['replay'])}",
                f"{r['window_hits']}/{r['window_judged']}" if r["window_judged"] else "-",
                _yes(r["stop_agreement"]),
                f"{r['n_scored']}/{r['n_top']}",
                "/".join(
                    str(r[k])
                    for k in (
                        "n_used_sets",
                        "n_unconfirmed",
                        "n_partial_distance",
                        "n_outside_search",
                    )
                ),
                "; ".join(_ascii(f) for f in flags) or "-",
            ]
        )
    return head, rows


def deg_rows(validation: dict[str, Any] | None) -> list[tuple[str, str]]:
    if validation is None:
        return []
    s = validation["summary"]

    def of(a: str, b: str) -> str:
        return f"{s[a]} of {s[b]}"

    return [
        (
            "Within race: structured model beats constant pace",
            of("beats_constant", "compared_constant"),
        ),
        (
            "Within race: beats linear deg without fuel/track correction",
            of("beats_no_progress", "compared_no_progress"),
        ),
        (
            "Within race: beats the previous race's model",
            of("beats_prev_race", "compared_prev_race"),
        ),
        ("GBM on residuals beats the structured model", of("gbm_beats_structured", "compared_gbm")),
        (
            "Across races, leave-one-race-out beats constant pace",
            of("loro_beats_constant", "compared_loro"),
        ),
        (
            "Across races, forward chaining beats constant pace",
            of("fwd_beats_constant", "compared_fwd"),
        ),
        (
            f"Predictive interval coverage (target {s['interval_level']:.0%})",
            f"{s['coverage_predictive']:.0%} over {s['n_coverage']} stints"
            if s.get("coverage_predictive") is not None
            else "-",
        ),
        (
            "Median held-out MAE: structured / constant / no correction / GBM (s/lap)",
            " / ".join(
                f"{s[k]:.3f}" if s.get(k) is not None else "-"
                for k in (
                    "median_mae_structured",
                    "median_mae_constant",
                    "median_mae_no_progress",
                    "median_mae_gbm",
                )
            ),
        ),
    ]


def _flag_text(f: Any) -> str:
    """One physics flag from fits.json: {"code", "message"} (a bare code is accepted)."""
    if isinstance(f, dict):
        return f"{f['code']}: {f['message']}"
    if isinstance(f, str):
        return f
    msg = f"unexpected physics flag {f!r} in fits.json"
    raise TypeError(msg)


def physics_flag_rows(fits: dict[str, Any]) -> list[tuple[str, str]]:
    """Every race's physics flags (hard rule 10: they must reach the report)."""
    out = []
    for r in fits["races"]:
        flags = [_flag_text(f) for f in r["flags"]]
        if flags:
            out.append((f"R{r['round']} {_ascii(r['race_name'])}", "; ".join(flags)))
    return out


def other_variant_rows(races: list[dict[str, Any]]) -> tuple[list[str], list[list[str]]]:
    """The non-default variant's recommendation, offsets and flags per race,
    so the on-vs-off comparison shows what the fix actually did."""
    head = ["Rd", "Race", "Recommended", "Top-10 median regret (model / replay)"]
    head += ["Offsets", "Flags"]
    rows = [
        [
            str(r["round"]),
            _ascii(r["race_name"]),
            r["recommended"],
            f"{_s(r['median_regret_s']['model'])} / {_s(r['median_regret_s']['replay'])}",
            _ascii(r["offset_source"]),
            "; ".join(_ascii(f) for f in r["flags"]) or "-",
        ]
        for r in races
    ]
    return head, rows


def gap_rows(gaps: list[dict[str, Any]]) -> tuple[list[str], list[list[str]]]:
    """Season fresh-tyre gaps per C-number pair: what the fix pools towards."""
    head = ["Pair (harder -> softer)", "Races", "Season gap (s/lap)", "Pooled", "Used as target"]
    rows = [
        [
            f"C{g['c_pair'][0]} -> C{g['c_pair'][1]}",
            str(g["n_races"]),
            f"{g['season_mean_s']:+.3f}",
            _yes(g["pooled"]),
            "no (inverted)" if g["inverted"] else _yes(g["pooled"]),
        ]
        for g in gaps
    ]
    return head, rows


def skipped_rows(inputs: dict[str, Any]) -> list[tuple[str, str]]:
    """Rounds not backtested, including rounds that were never ingested."""
    skipped = dict(inputs["backtest"]["skipped"])
    fits = inputs["fits"]
    # fits.json not_ingested is {round: why} from the ingest manifest.
    for rnd, why in (fits["not_ingested"] if fits is not None else {}).items():
        skipped.setdefault(str(rnd), f"not ingested ({why})")
    return [(f"R{k}", _ascii(v)) for k, v in sorted(skipped.items(), key=lambda kv: int(kv[0]))]


def _not_available(what: str, season: int) -> str:
    return (
        f"Not available: reports/deg/{season}/{what} is missing; "
        f"run `tyresim fit --season {season}`."
    )


CAVEATS = [
    "**Hindsight backtest.** Each race's tyre model is fitted on that race's own laps. This tests "
    "the optimiser and simulator (given the tyre behaviour seen that day, was the teams' plan "
    "close to optimal?), not whether that behaviour could be forecast before the race "
    "(Phase 6: fitting on Friday practice). Pit-loss tails and Safety Car risk leave the race out.",
    "**Time, not position.** The model minimises one car's race time with no traffic. Teams "
    "optimise finishing position (track position, undercuts, rivals, Safety Car luck), so a "
    "positive regret is not proof a team was wrong.",
    "**Regret** = simulated race time of the real plan minus the recommendation's, on the same "
    "simulated races (common random numbers). It is reported with random Safety Cars (what the "
    "optimiser plans for) and with the race's real Safety Cars replayed, which credits a team "
    "that pitted under a real Safety Car.",
    "Real plans with any stint started on a used set are simulated on new tyres, cars short "
    "of the full distance (lapped or a late retirement) are simulated to the full distance, "
    "and plans outside the optimiser's search space are still scored; each "
    "is counted per race (Biased column). A red flag is simulated as a Safety Car (its free tyre "
    "change is not modelled) and flagged. **Timing** is judged against the window of the "
    "sequence each driver actually ran; **sequence** agreement is reported separately.",
    "Unofficial data (OpenF1, Jolpica). Not affiliated with Formula 1, the FIA, Pirelli or any "
    "team.",
]


# ---------------------------------------------------------------------------
# Markdown
# ---------------------------------------------------------------------------


def _md_table(head: list[str], rows: list[list[str]]) -> list[str]:
    def cell(x: str) -> str:
        return x.replace("|", "/")

    out = ["| " + " | ".join(head) + " |", "|" + "|".join("---" for _ in head) + "|"]
    out += ["| " + " | ".join(cell(c) for c in row) + " |" for row in rows]
    return out


def _md_pairs(
    rows: list[tuple[str, str]], head: tuple[str, str] = ("Measure", "Value")
) -> list[str]:
    return _md_table(list(head), [list(r) for r in rows])


GAPS_NOTE = (
    "Softer minus harder compound, fresh-tyre pace in s/lap (negative = softer faster, the "
    "physical order), precision-weighted over the season's races. A pair needs at least "
    "pooling_min_races races to be pooled; an inverted season gap is not used as a target."
)

VARIANT_NOTE = (
    "Each variant's regret is scored in its own tyre model, so regret is not comparable across "
    "variants; timing and agreement with the teams are."
)

VARIANT_LABEL = {
    "fix_on": "soft-bias fix on",
    "fix_off": "soft-bias fix off",
}


def _default(bt: dict[str, Any]) -> tuple[str, dict[str, Any]]:
    """(label, variant) of the default variant: what `tyresim optimise` runs."""
    name = bt["default_variant"]
    return f"{VARIANT_LABEL.get(name, name)}, the default", bt["variants"][name]


def _other(bt: dict[str, Any]) -> tuple[str, dict[str, Any]]:
    """(label, variant) of the variant that isn't the default."""
    others = [v for v in bt["variants"] if v != bt["default_variant"]]
    if len(others) != 1:
        msg = f"backtest.json has variants {sorted(bt['variants'])}; expected fix_on and fix_off"
        raise KeyError(msg)
    name = others[0]
    return VARIANT_LABEL.get(name, name), bt["variants"][name]


def report_markdown(inputs: dict[str, Any]) -> str:
    bt = inputs["backtest"]
    season = bt["season"]
    label, on = _default(bt)
    other_label, other = _other(bt)
    lines = [
        f"# {season} season: strategy backtest",
        "",
        f"{bt['kind']}. {bt['n_sims']:,} simulated races per plan, seed {bt['seed']}, top "
        f"{bt['top_n']} classified finishers, config {bt['config_hash']}, {bt['version']}.",
        "",
        "## Read this first",
        "",
        *[f"- {c}" for c in CAVEATS],
        "",
        f"## Headline ({label})",
        "",
        *_md_pairs(headline_rows(on["summary"])),
        "",
        "## Soft-bias fix: on vs off (ADR 0010)",
        "",
        VARIANT_NOTE,
        "",
        *_md_table(*variant_rows(bt["variants"])),
        "",
        f"## Per race ({label})",
        "",
        *_md_table(*race_rows(on["races"])),
        "",
        f"## Per race ({other_label}): offsets and flags",
        "",
        *_md_table(*other_variant_rows(other["races"])),
        "",
        "### Season fresh-tyre gaps the fix pools towards",
        "",
        GAPS_NOTE,
        "",
        *(_md_table(*gap_rows(bt["season_gaps"])) if bt["season_gaps"] else ["None saved."]),
        "",
    ]
    skipped = skipped_rows(inputs)
    if skipped:
        lines += ["## Not backtested", "", *[f"- {k}: {v}" for k, v in skipped], ""]
    lines += ["## Degradation model vs baselines (held out)", ""]
    if inputs["validation"] is None:
        lines += [_not_available("validation.json", season), ""]
    else:
        lines += [
            f"From reports/deg/{season}/validation.json; see reports/deg/{season}/report.md for "
            "the per-race table.",
            "",
            *_md_pairs(deg_rows(inputs["validation"])),
            "",
        ]
    lines += ["## Physics flags from the degradation fits", ""]
    if inputs["fits"] is None:
        lines += [_not_available("fits.json", season), ""]
    else:
        flags = physics_flag_rows(inputs["fits"])
        lines += [*(_md_pairs(flags, ("Race", "Flags")) if flags else ["None."]), ""]
    lines += ["Interactive figures: [index.html](index.html).", ""]
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# HTML
# ---------------------------------------------------------------------------


def _html_table(head: list[str], rows: list[list[str]]) -> str:
    th = "".join(f"<th>{html.escape(h)}</th>" for h in head)
    body = "".join(
        "<tr>" + "".join(f"<td>{html.escape(c)}</td>" for c in row) + "</tr>" for row in rows
    )
    return f"<table><thead><tr>{th}</tr></thead><tbody>{body}</tbody></table>"


def _md_inline(text: str) -> str:
    """The caveats' **bold** markers as <strong> (the only markup they use)."""
    parts = html.escape(text).split("**")
    return "".join(f"<strong>{p}</strong>" if i % 2 else p for i, p in enumerate(parts))


def figures(inputs: dict[str, Any]) -> list[go.Figure]:
    bt = inputs["backtest"]
    label, default = _default(bt)
    races = default["races"]
    season = bt["season"]
    other_label, other_variant = _other(bt)
    other = other_variant["races"]
    return [
        regret_figure(races, f"{season}: median top-10 regret per race ({label})"),
        regret_figure(other, f"{season}: median top-10 regret per race ({other_label})"),
        windows_figure(
            races, f"{season}: recommended plan's pit windows (bars) vs top-10 stops ({label})"
        ),
        stops_figure(races, f"{season}: recommended vs real stop counts ({label})"),
    ]


def report_html(inputs: dict[str, Any]) -> str:
    """Tables first, then the interactive figures (figures_html's layout)."""
    bt = inputs["backtest"]
    label, on = _default(bt)
    other_label, other = _other(bt)
    season = bt["season"]
    sections = [
        "<p>"
        + html.escape(
            f"{bt['kind']}. {bt['n_sims']:,} simulated races per plan, seed {bt['seed']}."
        )
        + "</p>",
        "<h2>Read this first</h2><ul>"
        + "".join(f"<li>{_md_inline(c)}</li>" for c in CAVEATS)
        + "</ul>",
        f"<h2>Headline ({html.escape(label)})</h2>"
        + _html_table(["Measure", "Value"], [list(r) for r in headline_rows(on["summary"])]),
        "<h2>Soft-bias fix: on vs off (ADR 0010)</h2>"
        + f"<p>{html.escape(VARIANT_NOTE)}</p>"
        + _html_table(*variant_rows(bt["variants"])),
        f"<h2>Per race ({html.escape(label)})</h2>" + _html_table(*race_rows(on["races"])),
        f"<h2>Per race ({html.escape(other_label)}): offsets and flags</h2>"
        + _html_table(*other_variant_rows(other["races"])),
        "<h3>Season fresh-tyre gaps the fix pools towards</h3>"
        + f"<p>{html.escape(GAPS_NOTE)}</p>"
        + (
            _html_table(*gap_rows(bt["season_gaps"])) if bt["season_gaps"] else "<p>None saved.</p>"
        ),
    ]
    skipped = skipped_rows(inputs)
    if skipped:
        sections.append(
            "<h2>Not backtested</h2>" + _html_table(["Round", "Why"], [list(r) for r in skipped])
        )
    deg_html = (
        f"<p>{html.escape(_not_available('validation.json', season))}</p>"
        if inputs["validation"] is None
        else _html_table(["Measure", "Value"], [list(r) for r in deg_rows(inputs["validation"])])
    )
    sections.append("<h2>Degradation model vs baselines (held out)</h2>" + deg_html)
    if inputs["fits"] is None:
        flags_html = f"<p>{html.escape(_not_available('fits.json', season))}</p>"
    else:
        flags = physics_flag_rows(inputs["fits"])
        flags_html = (
            _html_table(["Race", "Flags"], [list(r) for r in flags]) if flags else "<p>None.</p>"
        )
    sections.append("<h2>Physics flags from the degradation fits</h2>" + flags_html)
    page = figures_html(figures(inputs), f"{season} season: strategy backtest")
    style = (
        "<style>body{font-family:system-ui,sans-serif;max-width:1200px;margin:auto;padding:0 16px}"
        "table{border-collapse:collapse;font-size:13px;margin:8px 0 24px}"
        "td,th{border:1px solid #ccc;padding:4px 6px;text-align:left}</style>"
    )
    head_end = page.index("</head>")
    page = page[:head_end] + style + page[head_end:]
    body_at = page.index("</h1>") + len("</h1>")
    return page[:body_at] + "\n" + "\n".join(sections) + "\n" + page[body_at:]


def write_report(reports_dir: Path, season: int) -> tuple[Path, Path]:
    """Render and write reports/<season>/index.md and index.html.

    Raises ReportError when an input is missing, unreadable, of another
    version or missing a field (both pages are rendered before either is
    written, so a bad input never leaves a half-updated report).
    """
    from tyresim.data.io import write_text

    inputs = load_inputs(reports_dir, season)
    try:
        md_text, html_text = report_markdown(inputs), report_html(inputs)
    except (KeyError, TypeError, IndexError, ValueError) as exc:
        msg = (
            f"backtest.json or the deg reports are missing a field ({type(exc).__name__}: {exc}); "
            f"re-run `tyresim backtest --season {season}`"
        )
        raise ReportError(msg) from exc
    out = reports_dir / str(season)
    md, page = out / "index.md", out / "index.html"
    write_text(md_text, md)
    write_text(html_text, page)
    return md, page
