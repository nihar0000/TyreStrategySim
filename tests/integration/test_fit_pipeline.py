"""End to end on committed fixtures: clean -> fit (features, artifacts, report).

Fixtures are 2024 Bahrain (dry), Saudi Arabia (dry, Safety Car) and São
Paulo (wet, excluded by cleaning). No network, no credentials.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest
from typer.testing import CliRunner

from tests.conftest import FIXTURE_DIR, REPO_ROOT
from tyresim.cli import app
from tyresim.models.degradation import DegFit
from tyresim.models.registry import load_artifact, sidecar_path
from tyresim.models.season import SEASON_DEG_VERSION, SeasonDeg, race_artifact_path

pytestmark = pytest.mark.integration
runner = CliRunner()


@pytest.fixture(scope="module")
def workdir(tmp_path_factory: pytest.TempPathFactory) -> Path:
    root = tmp_path_factory.mktemp("fit")
    shutil.copytree(FIXTURE_DIR / "raw", root / "data" / "raw")
    return root


def _env(root: Path) -> dict[str, str]:
    return {
        "TYRESIM_DATA_DIR": str(root / "data"),
        "TYRESIM_ARTIFACTS_DIR": str(root / "artifacts"),
        "TYRESIM_REPORTS_DIR": str(root / "reports"),
        "TYRESIM_COMPOUND_NOMINATIONS_FILE": str(
            REPO_ROOT / "configs" / "compound_nominations.yaml"
        ),
        "TYRESIM_CIRCUITS_FILE": str(REPO_ROOT / "configs" / "circuits.yaml"),
        # Smaller resampling keeps the test quick; the code path is identical.
        "TYRESIM_N_BOOTSTRAP": "30",
        "TYRESIM_VALIDATION_BOOTSTRAP": "10",
    }


@pytest.fixture(scope="module")
def fitted(workdir: Path) -> str:
    env = _env(workdir)
    clean = runner.invoke(app, ["clean", "--season", "2024"], env=env)
    assert clean.exit_code == 0, clean.output
    result = runner.invoke(app, ["fit", "--season", "2024"], env=env)
    assert result.exit_code == 0, result.output
    return result.output


def test_dry_races_fitted_wet_race_skipped(fitted: str) -> None:
    assert "R01] Bahrain Grand Prix" in fitted
    assert "R02] Saudi Arabian Grand Prix" in fitted
    sp = [line for line in fitted.splitlines() if "R21] Sao Paulo Grand Prix" in line]
    assert any("SKIPPED  race excluded" in line for line in sp)
    assert "Fitted 2 race(s), 1 skipped" in fitted


def test_race_facts_and_pit_loss(fitted: str, workdir: Path) -> None:
    from tyresim.features.race_facts import RaceFacts
    from tyresim.models.pit_loss import PitLossModel
    from tyresim.models.season_strategy import pit_loss_path, race_facts_path

    assert "Race facts for 3 race(s), 0 failed." in fitted
    sp = next(
        line for line in fitted.splitlines() if "R21] Sao Paulo" in line and "race facts" in line
    )
    assert "WET" in sp and "VSC 28-29" in sp and "RED 30-33" in sp
    assert "[2024 R21] pit loss SKIPPED  no degradation model" in fitted
    facts, meta = load_artifact(
        race_facts_path(workdir / "artifacts", 2024, 2), "race_facts", RaceFacts
    )
    assert facts.venue == "jeddah" and facts.n_laps == 50
    assert meta.training_rounds == (2,) and len(meta.data_hash) == 16
    bahrain, _ = load_artifact(
        pit_loss_path(workdir / "artifacts", 2024, 1), "pit_loss", PitLossModel
    )
    assert bahrain.usable
    assert 20.0 < bahrain.green_median < 30.0  # 2024 Bahrain: 24.5 s on the full data
    assert not pit_loss_path(workdir / "artifacts", 2024, 21).exists()


def test_strategy_inputs_report(fitted: str, workdir: Path) -> None:
    out = workdir / "reports" / "strategy_inputs" / "2024"
    md = (out / "report.md").read_text(encoding="utf-8")
    assert "## Pit loss per race" in md and "Bahrain Grand Prix" in md
    data = json.loads((out / "report.json").read_text(encoding="utf-8"))
    assert [r["round"] for r in data["races"]] == [1, 2, 21]
    saudi = data["races"][1]
    assert saudi["sc_events"] == [["SC", 7, 9]]
    assert saudi["baseline"]["plan"] == "M-7-H"
    assert data["pit_multipliers"]["SC"]["source"].startswith("config")


def test_pit_only_reuses_the_saved_degradation(fitted: str, workdir: Path) -> None:
    result = runner.invoke(app, ["fit", "--season", "2024", "--models", "pit"], env=_env(workdir))
    assert result.exit_code == 0, result.output
    assert "Fitted" not in result.output  # no degradation fit
    assert "Pit loss for 2 race(s)" in result.output


def test_unknown_model_name_is_a_usage_error(fitted: str, workdir: Path) -> None:
    result = runner.invoke(app, ["fit", "--season", "2024", "--models", "tyres"], env=_env(workdir))
    assert result.exit_code == 2


def test_artifacts_load_with_provenance(fitted: str, workdir: Path) -> None:
    path = race_artifact_path(workdir / "artifacts", 2024, 1)
    fit, meta = load_artifact(path, "deg_race", DegFit)
    assert fit.race_name == "Bahrain Grand Prix"
    assert dict(fit.c_numbers) == {"HARD": 1, "SOFT": 3}
    assert fit.gamma < 0  # the car gets faster as fuel burns off
    assert all(fit.beta(c) > 0 for c in fit.spec.compounds)  # tyres get slower
    assert meta.training_rounds == (1,)
    assert len(meta.data_hash) == 16
    assert len(meta.nominations_hash) == 16
    season_deg, season_meta = load_artifact(
        workdir / "artifacts" / "deg" / "2024" / "season_pooled.joblib", "deg_season", SeasonDeg
    )
    assert season_deg.rounds == (1, 2)
    assert season_meta.training_rounds == (1, 2)
    # deg-season-2: the pooled fresh-tyre gaps are saved (ADR 0010); 2 races < min_races,
    # so each pair is kept unpooled.
    assert season_meta.model_version == SEASON_DEG_VERSION
    assert season_deg.gaps and all(not g.pooled for g in season_deg.gaps.values())


def test_features_written(fitted: str, workdir: Path) -> None:
    assert (workdir / "data" / "features" / "2024" / "r01" / "laps.parquet").exists()
    assert (workdir / "data" / "features" / "2024" / "r21" / "laps.parquet").exists()


def test_report_files(fitted: str, workdir: Path) -> None:
    out = workdir / "reports" / "deg" / "2024"
    report = (out / "report.md").read_text(encoding="utf-8")
    assert "## Held-out validation" in report
    assert "Bahrain Grand Prix" in report
    fits = json.loads((out / "fits.json").read_text(encoding="utf-8"))
    assert [r["round"] for r in fits["races"]] == [1, 2, 21]
    validation = json.loads((out / "validation.json").read_text(encoding="utf-8"))
    assert validation["summary"]["races_scored"] == 2
    assert "plotly" in (out / "curves.html").read_text(encoding="utf-8").lower()


def test_rerun_is_byte_identical(fitted: str, workdir: Path) -> None:
    out = workdir / "reports" / "deg" / "2024"
    art = race_artifact_path(workdir / "artifacts", 2024, 2)
    before = {
        p: p.read_bytes()
        for p in (
            out / "fits.json",
            out / "validation.json",
            out / "report.md",
            out / "curves.html",
            art,
            sidecar_path(art),
        )
    }
    again = runner.invoke(app, ["fit", "--season", "2024"], env=_env(workdir))
    assert again.exit_code == 0, again.output
    for path, data in before.items():
        assert path.read_bytes() == data, path.name


def test_single_circuit(fitted: str, workdir: Path) -> None:
    result = runner.invoke(
        app, ["fit", "--season", "2024", "--circuit", "saudi"], env=_env(workdir)
    )
    assert result.exit_code == 0, result.output
    assert "Fitted 1 race(s)" in result.output
    assert "Bahrain" not in result.output
    # The refitted race is byte-identical to the full-season run (per-race
    # seeds), but the season report and pooled artifact no longer match the
    # set of race files, so they are removed and the user is told.
    out = workdir / "reports" / "deg" / "2024"
    assert "NOTE: removed the 2024 season report" in result.output
    assert not (out / "report.md").exists()
    assert not (workdir / "artifacts" / "deg" / "2024" / "season_pooled.joblib").exists()
    assert race_artifact_path(workdir / "artifacts", 2024, 1).exists()
    again = runner.invoke(app, ["fit", "--season", "2024"], env=_env(workdir))
    assert again.exit_code == 0, again.output


@pytest.mark.parametrize("query", ["grand prix", "a"])
def test_ambiguous_circuit_fails(fitted: str, workdir: Path, query: str) -> None:
    result = runner.invoke(app, ["fit", "--season", "2024", "--circuit", query], env=_env(workdir))
    assert result.exit_code == 1
    assert "matches several races" in result.output


def test_empty_circuit_fails(fitted: str, workdir: Path) -> None:
    result = runner.invoke(app, ["fit", "--season", "2024", "--circuit", "  "], env=_env(workdir))
    assert result.exit_code == 1
    assert "can't be empty" in result.output


def test_stale_artifact_removed_and_skip_validation_clears_old_scores(
    fitted: str, workdir: Path
) -> None:
    stale = race_artifact_path(workdir / "artifacts", 2024, 9)
    shutil.copy(race_artifact_path(workdir / "artifacts", 2024, 1), stale)
    shutil.copy(
        sidecar_path(race_artifact_path(workdir / "artifacts", 2024, 1)), sidecar_path(stale)
    )
    result = runner.invoke(app, ["fit", "--season", "2024", "--skip-validation"], env=_env(workdir))
    assert result.exit_code == 0, result.output
    assert not stale.exists()
    assert not sidecar_path(stale).exists()
    assert not (workdir / "reports" / "deg" / "2024" / "validation.json").exists()
    report = (workdir / "reports" / "deg" / "2024" / "report.md").read_text(encoding="utf-8")
    assert "NOT RUN" in report
    fits = json.loads((workdir / "reports" / "deg" / "2024" / "fits.json").read_text("utf-8"))
    assert fits["validation_run"] is False
    # Restore the full run for any test that runs after this one.
    again = runner.invoke(app, ["fit", "--season", "2024"], env=_env(workdir))
    assert again.exit_code == 0, again.output


def test_one_run_stamps_one_code_version(
    fitted: str, workdir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # If the working tree changes mid-run, every artifact of the run must
    # still name the code version the run started with.
    import itertools

    import tyresim.models.season as season_mod

    counter = itertools.count()
    monkeypatch.setattr(season_mod, "git_sha", lambda: f"sha{next(counter)}")
    result = runner.invoke(app, ["fit", "--season", "2024", "--skip-validation"], env=_env(workdir))
    assert result.exit_code == 0, result.output
    shas = {
        json.loads(p.read_text(encoding="utf-8"))["git_sha"]
        for p in (workdir / "artifacts" / "deg" / "2024").glob("*.json")
    }
    assert shas == {"sha0"}
    again = runner.invoke(app, ["fit", "--season", "2024"], env=_env(workdir))
    assert again.exit_code == 0, again.output


def test_failed_circuit_refit_removes_the_old_artifact(
    fitted: str, workdir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # A race that no longer fits (e.g. after a stricter identifiability
    # rule) must not leave its old model behind for the simulator.
    import tyresim.models.season as season_mod
    from tyresim.models.degradation import DegFitError

    saudi = race_artifact_path(workdir / "artifacts", 2024, 2)
    assert saudi.exists()

    def fails(*args, **kwargs):  # type: ignore[no-untyped-def]
        raise DegFitError("not identifiable")

    monkeypatch.setattr(season_mod, "fit_race", fails)
    try:
        result = runner.invoke(
            app, ["fit", "--season", "2024", "--circuit", "saudi"], env=_env(workdir)
        )
        assert result.exit_code == 1
        assert "NOTE: removed the old r02 model" in result.output
        assert not saudi.exists()
        assert not sidecar_path(saudi).exists()
        assert race_artifact_path(workdir / "artifacts", 2024, 1).exists()
    finally:
        # Restore the shared workdir even if an assert failed.
        monkeypatch.undo()
        again = runner.invoke(app, ["fit", "--season", "2024"], env=_env(workdir))
    assert again.exit_code == 0, again.output


def test_unknown_circuit_fails(fitted: str, workdir: Path) -> None:
    result = runner.invoke(
        app, ["fit", "--season", "2024", "--circuit", "monaco"], env=_env(workdir)
    )
    assert result.exit_code == 1
    assert "matches --circuit" in result.output


def test_no_clean_data_fails(tmp_path: Path) -> None:
    env = {**_env(tmp_path)}
    result = runner.invoke(app, ["fit", "--season", "2024"], env=env)
    assert result.exit_code == 1
    assert "tyresim clean" in result.output


# ---------------------------------------------------------------------------
# Simulator and optimiser on the fitted fixtures (Phase 3)
# ---------------------------------------------------------------------------


def test_optimise_prints_a_ranked_table(fitted: str, workdir: Path) -> None:
    # An override without --out prints the table but never replaces the report.
    quick = ["optimise", "--season", "2024", "--circuit", "bahrain", "--n-sims", "200"]
    dry = runner.invoke(app, quick, env=_env(workdir))
    assert dry.exit_code == 0, dry.output
    assert "Not written" in dry.output
    assert not (workdir / "reports" / "strategy" / "2024" / "r01.json").exists()
    out_dir = workdir / "reports" / "strategy" / "2024"
    argv = [*quick[:-1], "500", "--out", str(out_dir)]
    result = runner.invoke(app, argv, env=_env(workdir))
    assert result.exit_code == 0, result.output
    out = result.output
    assert "2024 R01 Bahrain Grand Prix: 57 laps" in out
    assert "Pit window" in out and "Race P10 / P50 / P90" in out
    assert "Baseline (most common real plan):" in out
    path = workdir / "reports" / "strategy" / "2024" / "r01.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    assert data["seed"] == 42 and data["n_sims"] == 500
    assert data["search"]["max_stops"] == 3
    assert len(data["ranking"]) >= 2 and data["ranking"][0]["windows"]
    families = [r["family"] for r in data["ranking"]]
    assert len(families) == len(set(families))  # one row per compound sequence
    assert data["context"]["safety_car"]["sources"]["venue"].startswith("bahrain")
    # Same seed, same artifacts: byte-identical output.
    first = path.read_bytes()
    again = runner.invoke(app, argv, env=_env(workdir))
    assert again.exit_code == 0, again.output
    assert path.read_bytes() == first


def test_policy_prints_reactions_and_writes_only_with_out(fitted: str, workdir: Path) -> None:
    quick = ["policy", "--season", "2024", "--circuit", "bahrain", "--n-sims", "300"]
    dry = runner.invoke(app, quick, env=_env(workdir))
    assert dry.exit_code == 0, dry.output
    assert "Not written" in dry.output
    assert not (workdir / "reports" / "policy" / "2024" / "r01.json").exists()
    out_dir = workdir / "reports" / "policy" / "2024"
    argv = [*quick, "--base", "3", "--out", str(out_dir)]
    result = runner.invoke(app, argv, env=_env(workdir))
    assert result.exit_code == 0, result.output
    assert "2024 R01 Bahrain Grand Prix: 57 laps" in result.output
    assert "Reaction rule" in result.output and "Saving if reacts" in result.output
    path = out_dir / "r01.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    assert data["version"] == "policy-2"
    assert data["min_gain_s"] == 0.1 and data["confirm_z"] == 2.0
    assert "baseline_note" in data["context"] and data["context"]["base_plans"] == 3
    assert data["seed"] == 42 and data["scoring_seed"] == 43 and data["n_sims"] == 300
    assert data["trigger_options"] == ["SC", "SC/VSC"]
    plans = [p["plan"] for p in data["policies"]]
    assert 2 <= len(plans) <= 4  # up to 3 best plans + the baseline, if it isn't one of them
    assert sum(p["is_baseline"] for p in data["policies"]) == 1
    for p in data["policies"]:
        if p["reacts"]:
            assert p["window"][0] <= p["window"][1]
            assert p["confirmed"] in (True, False) and p["no_reaction_reason"] is None
        else:
            assert p["confirmed"] is None and p["no_reaction_reason"]
        assert p["policy_mean_s"] == pytest.approx(p["fixed_mean_s"] - p["saving_mean_s"], abs=0.01)
    first = path.read_bytes()
    again = runner.invoke(app, argv, env=_env(workdir))
    assert again.exit_code == 0, again.output
    assert path.read_bytes() == first


def test_simulate_the_baseline_and_a_given_plan(fitted: str, workdir: Path) -> None:
    argv = ["simulate", "--season", "2024", "--circuit", "1", "--n-sims", "300"]
    result = runner.invoke(app, argv, env=_env(workdir))
    assert result.exit_code == 0, result.output
    assert "simulated races, seed 42, Safety Cars: model" in result.output
    two = runner.invoke(
        app,
        [*argv, "--strategy", "S-15-H", "--strategy", "H-30-S", "--sc", "off"],
        env=_env(workdir),
    )
    assert two.exit_code == 0, two.output
    assert "beats S-15-H in" in two.output


def test_simulate_rejects_bad_plans(fitted: str, workdir: Path) -> None:
    base = ["simulate", "--season", "2024", "--circuit", "1", "--n-sims", "100"]
    assert runner.invoke(app, [*base, "--strategy", "M22H"], env=_env(workdir)).exit_code == 2
    # The 2024 Bahrain model has no MEDIUM (nobody raced it).
    unmodelled = runner.invoke(app, [*base, "--strategy", "M-22-H"], env=_env(workdir))
    assert unmodelled.exit_code == 1
    assert "not among the modelled compounds" in unmodelled.output


def test_optimise_a_race_without_a_model_explains_why(fitted: str, workdir: Path) -> None:
    result = runner.invoke(
        app, ["optimise", "--season", "2024", "--circuit", "sao paulo"], env=_env(workdir)
    )
    assert result.exit_code == 1
    assert "no degradation model" in result.output
