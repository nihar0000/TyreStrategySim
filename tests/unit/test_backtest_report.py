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


def _summary(n: int) -> dict[str, Any]:
    share = {"hits": 1, "judged": n, "rate": 1 / n}
    reg = {"races": n, "median_s": 1.5, "mean_s": 2.25, "within_tolerance": share}
    return {
        "n_races": n,
        "regret_model": reg,
        "regret_replay": reg | {"median_s": -0.5},
        "window_hit_drivers": {"hits": 6, "judged": 8, "rate": 0.75},
        "window_hit_baseline": share,
        "stop_agreement": share,
        "sequence_agreement": {"hits": 0, "judged": n, "rate": 0.0},
        "recommended_stops": {"1": n},
        "tolerance_s": 5.0,
    }


def _backtest(season: int = 2025) -> dict[str, Any]:
    races = [_race(4), _race(21)]
    return {
        "version": "backtest-2",
        "default_variant": "fix_off",
        "season": season,
        "seed": 42,
        "n_sims": 10000,
        "config_hash": "abcd",
        "top_n": 10,
        "kind": "hindsight: each race's own fitted tyre model",
        "variants": {
            v: {"settings": {}, "summary": _summary(2), "races": races}
            for v in ("fix_on", "fix_off")
        },
        "skipped": {"10": "wet race", "2": "no pit-loss model"},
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
            "coverage_predictive": 0.68,
            "interval_level": 0.8,
            "n_coverage": 659,
            "median_mae_structured": 0.389,
        }
        (deg / "validation.json").write_text(json.dumps({"summary": summary}), encoding="utf-8")
        fits = {
            "races": [
                {
                    "round": 4,
                    "race_name": "Bahrain",
                    "flags": ["softer_degrades_slower:MEDIUM<HARD"],
                }
            ]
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


def test_deg_files_are_optional(tmp_path: Path) -> None:
    _write(tmp_path, validation=False)
    md = report_markdown(load_inputs(tmp_path, 2025))
    assert "Degradation model vs baselines" not in md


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
    assert "softer_degrades_slower:MEDIUM&lt;HARD" in page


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
