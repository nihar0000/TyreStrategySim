"""Season report rendering: reads pipeline JSON only, deterministic, honest about gaps."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from tyresim.eval.backtest_report import (
    ReportError,
    headline_rows,
    load_inputs,
    report_html,
    report_markdown,
    write_report,
)


def _race(rnd: int, rec: str = "M-20-H", **kw: Any) -> dict[str, Any]:
    reg = {"mean_s": 2.0, "p10_s": 0.5, "p90_s": 4.0}
    row = {
        "round": rnd,
        "race_name": {21: "São Paulo Grand Prix", 4: "Grand Prix <Night> & Co"}.get(
            rnd, f"GP {rnd}"
        ),
        "n_laps": 57,
        "recommended": rec,
        "recommended_stops": rec.count("-") // 2,
        "windows": [[1, 18, 23]],
        "baseline": "M-21-H",
        "baseline_regret": {"model": reg, "replay": reg},
        "baseline_in_window": True,
        "median_regret_s": {"model": 1.5, "replay": -0.5},
        "stop_agreement": True,
        "sequence_agreement": False,
        "window_hits": 3,
        "window_judged": 4,
        "n_top": 10,
        "n_scored": 9,
        "n_used_sets": 2,
        "n_unconfirmed": 0,
        "n_partial_distance": 1,
        "n_outside_search": 0,
        "top": [
            {
                "driver": 1,
                "position": 1,
                "plan": "M-21-H",
                "stops": 1,
                "regret": {"model": reg, "replay": reg},
                "window_hit": True,
                "used_sets": False,
                "unconfirmed_stops": False,
            }
        ],
        "unscored": [{"driver": 4, "position": 2, "family": "I-H", "stops": 1, "reason": "wet"}],
        "sc_events": [["SC", 10, 12]],
        "flags": ["red_flag: free tyre change not modelled"],
        "offset_source": "gaps pooled",
    }
    return row | kw


def _summary(n: int, median_s: float = 1.5) -> dict[str, Any]:
    share = {"hits": 1, "judged": n, "rate": 1 / n}
    reg = {"races": n, "median_s": median_s, "mean_s": 2.25, "within_tolerance": share}
    return {
        "n_races": n,
        "regret_model": reg,
        "regret_replay": reg | {"median_s": -0.5},
        "window_hit_drivers": {"hits": 6, "judged": 8, "rate": 0.75},
        "window_hit_baseline": share,
        "stop_agreement": share,
        "sequence_agreement": {"hits": 0, "judged": n, "rate": 0.0},
        "stop_ties": 0,
        "sequence_ties": 1,
        "biased_plans": {"n_partial_distance": 1, "n_used_sets": 2},
        "recommended_stops": {"1": n},
        "tolerance_s": 5.0,
    }


def _backtest(season: int = 2025) -> dict[str, Any]:
    races = [_race(4), _race(21)]
    return {
        "version": "backtest-3",
        "default_variant": "fix_off",
        "season": season,
        "seed": 42,
        "n_sims": 10000,
        "config_hash": "abcd",
        "top_n": 10,
        "kind": "hindsight: each race's own fitted tyre model",
        # Distinct numbers per variant, so a swapped column would show.
        "variants": {
            "fix_on": {
                "settings": {},
                "summary": _summary(2, median_s=7.7),
                "races": [r | {"offset_source": "gaps pooled: SOFT vs MEDIUM"} for r in races],
            },
            "fix_off": {"settings": {}, "summary": _summary(2), "races": races},
        },
        "skipped": {"10": "wet race", "2": "no pit-loss model"},
        "season_gaps": [
            {
                "c_pair": [1, 2],
                "n_races": 3,
                "season_mean_s": 0.116,
                "tau2": 0.0,
                "pooled": True,
                "inverted": True,
            },
            {
                "c_pair": [2, 3],
                "n_races": 9,
                "season_mean_s": -0.31,
                "tau2": 0.01,
                "pooled": True,
                "inverted": False,
            },
        ],
    }


def _write(reports: Path, season: int = 2025, validation: bool = True) -> None:
    bt = reports / "backtest" / str(season)
    bt.mkdir(parents=True)
    (bt / "backtest.json").write_text(json.dumps(_backtest(season)), encoding="utf-8")
    if validation:
        deg = reports / "deg" / str(season)
        deg.mkdir(parents=True)
        summary = {
            "beats_constant": 14,
            "compared_constant": 20,
            "beats_no_progress": 15,
            "compared_no_progress": 20,
            "beats_prev_race": 12,
            "compared_prev_race": 19,
            "gbm_beats_structured": 3,
            "compared_gbm": 20,
            "loro_beats_constant": 6,
            "compared_loro": 20,
            "fwd_beats_constant": 5,
            "compared_fwd": 19,
            "coverage_predictive": 0.68,
            "interval_level": 0.8,
            "n_coverage": 659,
            "median_mae_structured": 0.389,
        }
        (deg / "validation.json").write_text(json.dumps({"summary": summary}), encoding="utf-8")
        # The shape `tyresim fit` writes: flags are {"code", "message"} objects.
        fits = {
            "not_ingested": {"1": "failed: stints failed schema validation"},
            "races": [
                {
                    "round": 4,
                    "race_name": "Bahrain",
                    "flags": [
                        {
                            "code": "softer_degrades_slower:MEDIUM<HARD",
                            "message": "MEDIUM beta below HARD beta",
                        }
                    ],
                },
                {"round": 5, "race_name": "Saudi", "flags": []},
            ],
        }
        (deg / "fits.json").write_text(json.dumps(fits), encoding="utf-8")


def test_headline_rows_use_summary_numbers() -> None:
    rows = dict(headline_rows(_summary(4)))
    assert rows["Races backtested"] == "4"
    assert rows["Same, with the race's real Safety Cars replayed"] == "-0.5 s"
    assert (
        rows["Top-10 drivers who stopped inside the window for the sequence they ran"]
        == "6/8 (75%)"
    )


def test_markdown_has_caveats_tables_and_skips(tmp_path: Path) -> None:
    _write(tmp_path)
    md = report_markdown(load_inputs(tmp_path, 2025))
    assert md.index("Hindsight backtest") < md.index("## Headline")
    assert "| 21 | Sao Paulo Grand Prix | M-20-H |" in md  # ASCII race names
    assert "- R2: no pit-loss model" in md and md.index("- R2:") < md.index("- R10:")
    assert "14 of 20" in md  # deg model vs constant pace, from validation.json
    assert "softer_degrades_slower:MEDIUM<HARD" in md
    assert "Not affiliated with Formula 1" in md


def test_html_is_self_contained_and_escaped(tmp_path: Path) -> None:
    _write(tmp_path)
    page = report_html(load_inputs(tmp_path, 2025))
    assert page.startswith("<!doctype html>")
    assert "<strong>Hindsight backtest.</strong>" in page
    assert "<table>" in page and 'id="figure-0"' in page
    assert "Grand Prix &lt;Night&gt; &amp; Co" in page  # cell text is escaped
    assert "<Night>" not in page


def test_missing_deg_files_are_reported_not_hidden(tmp_path: Path) -> None:
    _write(tmp_path, validation=False)
    md = report_markdown(load_inputs(tmp_path, 2025))
    assert "## Degradation model vs baselines" in md
    assert "Not available: reports/deg/2025/validation.json is missing" in md
    assert "Not available: reports/deg/2025/fits.json is missing" in md


def test_physics_flags_render_code_and_message(tmp_path: Path) -> None:
    _write(tmp_path)
    md = report_markdown(load_inputs(tmp_path, 2025))
    assert "softer_degrades_slower:MEDIUM<HARD: MEDIUM beta below HARD beta" in md
    assert "R5 Saudi" not in md  # a race without flags gets no row


def test_unknown_physics_flag_shape_is_an_error(tmp_path: Path) -> None:
    _write(tmp_path)
    path = tmp_path / "deg" / "2025" / "fits.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    data["races"][0]["flags"] = [42]
    path.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(ReportError, match="missing a field"):
        write_report(tmp_path, 2025)


def test_rounds_never_ingested_are_listed(tmp_path: Path) -> None:
    _write(tmp_path)
    md = report_markdown(load_inputs(tmp_path, 2025))
    assert "- R1: not ingested (failed: stints failed schema validation)" in md
    assert md.index("- R1:") < md.index("- R2:")


def test_headline_is_the_default_variant_and_columns_are_not_swapped(tmp_path: Path) -> None:
    from tyresim.eval.backtest_report import variant_rows

    _write(tmp_path)
    inputs = load_inputs(tmp_path, 2025)
    md = report_markdown(inputs)
    headline = md[md.index("## Headline") : md.index("## Soft-bias fix")]
    assert "fix off, the default" in headline and "+1.5 s" in headline and "+7.7 s" not in headline
    head, rows = variant_rows(inputs["backtest"]["variants"])
    assert head[1].startswith("Fix on") and head[2].startswith("Fix off")
    assert rows[0] == ["Median regret, modelled SC", "+7.7 s", "+1.5 s"]


def test_other_variant_offsets_and_flags_are_shown(tmp_path: Path) -> None:
    _write(tmp_path)
    md = report_markdown(load_inputs(tmp_path, 2025))
    assert "## Per race (soft-bias fix on): offsets and flags" in md
    assert "gaps pooled: SOFT vs MEDIUM" in md


def test_rates_are_computed_from_counts_not_the_rounded_rate() -> None:
    from tyresim.eval.backtest_report import _rate

    # 58/147 = 39.46 %; the stored 3-decimal rate 0.395 would print 40 %.
    assert _rate({"hits": 58, "judged": 147, "rate": 0.395}) == "58/147 (39%)"
    assert _rate({"hits": 0, "judged": 0, "rate": None}) == "-"


def test_missing_summary_key_is_an_error_not_a_zero(tmp_path: Path) -> None:
    _write(tmp_path)
    path = tmp_path / "backtest" / "2025" / "backtest.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    del data["variants"]["fix_off"]["summary"]["stop_ties"]
    path.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(ReportError, match="stop_ties"):
        write_report(tmp_path, 2025)


def test_missing_backtest_says_what_to_run(tmp_path: Path) -> None:
    with pytest.raises(ReportError, match="tyresim backtest --season 2025"):
        load_inputs(tmp_path, 2025)


def test_unreadable_backtest_is_refused(tmp_path: Path) -> None:
    bt = tmp_path / "backtest" / "2025"
    bt.mkdir(parents=True)
    (bt / "backtest.json").write_text("{nope", encoding="utf-8")
    with pytest.raises(ReportError, match="unreadable"):
        load_inputs(tmp_path, 2025)


def test_write_report_is_byte_identical_on_rerun(tmp_path: Path) -> None:
    _write(tmp_path)
    md, page = write_report(tmp_path, 2025)
    first = (md.read_bytes(), page.read_bytes())
    write_report(tmp_path, 2025)
    assert (md.read_bytes(), page.read_bytes()) == first
    assert md == tmp_path / "2025" / "index.md"


def test_other_backtest_version_is_refused(tmp_path: Path) -> None:
    _write(tmp_path)
    path = tmp_path / "backtest" / "2025" / "backtest.json"
    data = json.loads(path.read_text(encoding="utf-8")) | {"version": "backtest-0"}
    path.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(ReportError, match="re-run `tyresim backtest"):
        load_inputs(tmp_path, 2025)


# QA additions: the `tyresim report` command's exit codes and outputs.


def test_report_cli_writes_both_files(tmp_path: Path) -> None:
    from typer.testing import CliRunner

    from tyresim.cli import app

    _write(tmp_path / "reports")  # the hermetic cwd is tmp_path; reports_dir is relative
    result = CliRunner().invoke(app, ["report", "--season", "2025"])
    assert result.exit_code == 0, result.output
    assert (tmp_path / "reports" / "2025" / "index.md").exists()
    assert (tmp_path / "reports" / "2025" / "index.html").exists()


def test_report_cli_without_backtest_exits_1(tmp_path: Path) -> None:
    from typer.testing import CliRunner

    from tyresim.cli import app

    result = CliRunner().invoke(app, ["report", "--season", "2025"])
    assert result.exit_code == 1
    assert "tyresim backtest --season 2025" in result.output
    assert not (tmp_path / "reports" / "2025").exists()


def test_season_mismatch_is_refused(tmp_path: Path) -> None:
    _write(tmp_path)
    path = tmp_path / "backtest" / "2025" / "backtest.json"
    data = json.loads(path.read_text(encoding="utf-8")) | {"season": 2024}
    path.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(ReportError, match="season 2024, not 2025"):
        load_inputs(tmp_path, 2025)


def test_missing_field_is_a_report_error_and_writes_nothing(tmp_path: Path) -> None:
    _write(tmp_path)
    path = tmp_path / "backtest" / "2025" / "backtest.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    del data["variants"]["fix_off"]["summary"]
    path.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(ReportError, match="missing a field"):
        write_report(tmp_path, 2025)
    assert not (tmp_path / "2025").exists()


def test_html_lists_skipped_rounds_and_physics_flags(tmp_path: Path) -> None:
    _write(tmp_path)
    page = report_html(load_inputs(tmp_path, 2025))
    assert "Not backtested" in page and "no pit-loss model" in page
    assert "softer_degrades_slower:MEDIUM&lt;HARD: MEDIUM beta below HARD beta" in page
    assert "offsets and flags" in page


def test_stops_figure_keeps_real_zero_stop_plans() -> None:
    from tyresim.viz.plots import stops_figure

    race = _race(1) | {
        "unscored": [{"driver": 9, "position": 3, "family": "M", "stops": 0, "reason": "red"}]
    }
    fig = stops_figure([race], "t")
    z = [list(row) for row in fig.data[0].z]
    assert list(fig.data[0].x) == ["0", "1", "2", "3+"]
    # Row "1" (recommended one stop): one real 0-stop plan, one real 1-stop plan.
    assert z[0][:2] == [1, 1]
    assert sum(map(sum, z)) == 2


def test_season_gaps_are_published(tmp_path: Path) -> None:
    _write(tmp_path)
    md = report_markdown(load_inputs(tmp_path, 2025))
    assert "| C1 -> C2 | 3 | +0.116 | yes | no (inverted) |" in md
    assert "| C2 -> C3 | 9 | -0.310 | yes | yes |" in md
