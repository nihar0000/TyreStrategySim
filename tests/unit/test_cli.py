"""CLI tests (Typer CliRunner). No network: ingest/inspect internals are patched."""

from __future__ import annotations

import shutil
from datetime import UTC, datetime
from pathlib import Path

import pytest
from typer.testing import CliRunner

from tests.conftest import FIXTURE_DIR
from tyresim.cli import app
from tyresim.config import CONFIG_FILE_ENV_VAR, Settings
from tyresim.data.ingest import (
    IngestError,
    IngestResult,
    Manifest,
    ResultsBackfill,
    RoundStatus,
    UnknownRoundError,
)

runner = CliRunner()

COMMANDS = (
    "ingest",
    "clean",
    "inspect",
    "fit",
    "simulate",
    "optimise",
    "policy",
    "backtest",
    "report",
)


def _result(*statuses: str) -> IngestResult:
    now = datetime(2024, 12, 1, tzinfo=UTC)
    attempted = tuple(
        RoundStatus(
            round=i,
            race_name=f"GP {i}",
            status=s,  # type: ignore[arg-type]
            reason={"failed": "boom", "skipped": "race not finished"}.get(s, ""),
            session_key=1000 + i if s == "ok" else None,
            attempted_at=now,
        )
        for i, s in enumerate(statuses, 1)
    )
    manifest = Manifest(
        season=2024,
        tyresim_version="0",
        git_sha="x",
        config_hash="y",
        jolpica_base_url="j",
        openf1_base_url="o",
        updated_at=now,
        rounds=attempted,
        files=(),
    )
    return IngestResult(manifest=manifest, attempted=attempted)


def test_help_lists_every_command() -> None:
    result = runner.invoke(app, ["--help"])
    assert result.exit_code == 0
    for command in COMMANDS:
        assert command in result.output


class TestClean:
    def test_clean_fixture_season(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        shutil.copytree(FIXTURE_DIR / "raw", tmp_path / "raw")
        monkeypatch.setenv("TYRESIM_DATA_DIR", str(tmp_path))
        result = runner.invoke(app, ["clean", "--season", "2024"])
        assert result.exit_code == 0, result.output
        assert "[2024 R01]" in result.output
        assert "Cleaned 3 round(s)" in result.output

    def test_partial_clean_failure_exits_1_and_lists_the_round(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        shutil.copytree(FIXTURE_DIR / "raw", tmp_path / "raw")
        (tmp_path / "raw" / "2024" / "r02" / "weather.parquet").write_bytes(b"not parquet")
        monkeypatch.setenv("TYRESIM_DATA_DIR", str(tmp_path))
        result = runner.invoke(app, ["clean", "--season", "2024"])
        assert result.exit_code == 1
        assert "[2024 R02] FAILED" in result.output
        assert "[2024 R01]" in result.output
        assert "[2024 R21]" in result.output

    def test_rounds_not_ingested_and_older_data_are_listed(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        import json

        shutil.copytree(FIXTURE_DIR / "raw", tmp_path / "raw")
        path = tmp_path / "raw" / "2024" / "manifest.json"
        manifest = json.loads(path.read_text(encoding="utf-8"))
        manifest["rounds"].append(
            {
                **manifest["rounds"][0],
                "round": 5,
                "race_name": "GP 5",
                "status": "failed",
                "reason": "retries exhausted",
                "session_key": None,
            }
        )
        manifest["rounds"][0]["last_error"] = "HTTP 503"
        manifest["rounds"][0]["last_error_at"] = manifest["rounds"][0]["attempted_at"]
        manifest.pop("content_hash")
        path.write_text(json.dumps(manifest), encoding="utf-8")
        monkeypatch.setenv("TYRESIM_DATA_DIR", str(tmp_path))
        result = runner.invoke(app, ["clean", "--season", "2024"])
        assert result.exit_code == 0, result.output
        assert "[2024 R05] NOT INGESTED  failed: retries exhausted" in result.output
        assert "[2024 R01] NOTE  cleaned from older files; last ingest attempt: HTTP 503" in (
            result.output
        )
        assert "1 not ingested" in result.output

    def test_clean_without_data_fails(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("TYRESIM_DATA_DIR", str(tmp_path))
        result = runner.invoke(app, ["clean", "--season", "2024"])
        assert result.exit_code == 1
        assert "tyresim ingest" in result.output


class TestIngest:
    def test_success(self, monkeypatch: pytest.MonkeyPatch) -> None:
        seen: dict[str, object] = {}

        def fake(season: int, rounds: list[int] | None, cfg: Settings, log: object) -> IngestResult:
            seen["args"] = (season, rounds)
            return _result("ok", "skipped")

        monkeypatch.setattr("tyresim.data.ingest.ingest_season", fake)
        result = runner.invoke(app, ["ingest", "--season", "2024", "--rounds", "3, 1"])
        assert result.exit_code == 0, result.output
        assert seen["args"] == (2024, [1, 3])
        assert "Ingested 1 round(s), 0 failed" in result.output

    def test_results_warning_is_printed(self, monkeypatch: pytest.MonkeyPatch) -> None:
        from dataclasses import replace

        warned = replace(_result("ok"), results_warnings=((1, "results not refreshed (down)"),))
        monkeypatch.setattr("tyresim.data.ingest.ingest_season", lambda *a, **k: warned)
        result = runner.invoke(app, ["ingest", "--season", "2024"])
        assert result.exit_code == 0, result.output
        assert "RESULTS WARNING  results not refreshed (down)" in result.output

    def test_any_failed_round_exits_1(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(
            "tyresim.data.ingest.ingest_season", lambda *a, **k: _result("ok", "failed")
        )
        result = runner.invoke(app, ["ingest", "--season", "2024"])
        assert result.exit_code == 1
        assert "FAILED  boom" in result.output

    def test_nothing_ingested_exits_1(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr("tyresim.data.ingest.ingest_season", lambda *a, **k: _result("skipped"))
        assert runner.invoke(app, ["ingest", "--season", "2024"]).exit_code == 1

    def test_ingest_error_exits_1(self, monkeypatch: pytest.MonkeyPatch) -> None:
        def boom(*_a: object, **_k: object) -> None:
            raise IngestError("retries exhausted", status=429, attempts=4)

        monkeypatch.setattr("tyresim.data.ingest.ingest_season", boom)
        result = runner.invoke(app, ["ingest", "--season", "2024"])
        assert result.exit_code == 1
        assert "retries exhausted" in result.output

    def test_results_only_runs_the_backfill(self, monkeypatch: pytest.MonkeyPatch) -> None:
        seen: dict[str, object] = {}

        def fake(season: int, rounds: list[int] | None, cfg: Settings, log: object) -> object:
            seen["args"] = (season, rounds)
            return ResultsBackfill(_result("ok").manifest, (1, 3), ())

        monkeypatch.setattr("tyresim.data.ingest.ingest_results", fake)
        monkeypatch.setattr("tyresim.data.ingest.ingest_season", _unexpected)
        result = runner.invoke(
            app, ["ingest", "--season", "2024", "--rounds", "1,3", "--results-only"]
        )
        assert result.exit_code == 0, result.output
        assert seen["args"] == (2024, [1, 3])
        assert "[2024 R03] RESULTS OK" in result.output
        assert "Results written for 2 round(s), 0 failed" in result.output

    @pytest.mark.parametrize(
        ("written", "failed"), [((1,), ((2, "São Paulo: no results yet"),)), ((), ())]
    )
    def test_results_only_failure_exits_1(
        self,
        monkeypatch: pytest.MonkeyPatch,
        written: tuple[int, ...],
        failed: tuple[tuple[int, str], ...],
    ) -> None:
        monkeypatch.setattr(
            "tyresim.data.ingest.ingest_results",
            lambda *a, **k: ResultsBackfill(_result("ok").manifest, written, failed),
        )
        result = runner.invoke(app, ["ingest", "--season", "2024", "--results-only"])
        assert result.exit_code == 1
        if failed:
            assert "[2024 R02] RESULTS FAILED  Sao Paulo: no results yet" in result.output

    def test_results_only_error_exits_1(self, monkeypatch: pytest.MonkeyPatch) -> None:
        def boom(*_a: object, **_k: object) -> None:
            raise IngestError("cannot read manifest")

        monkeypatch.setattr("tyresim.data.ingest.ingest_results", boom)
        result = runner.invoke(app, ["ingest", "--season", "2024", "--results-only"])
        assert result.exit_code == 1
        assert "cannot read manifest" in result.output

    @pytest.mark.parametrize("bad", ["abc", "1,x", "0", ","])
    def test_bad_rounds_is_a_usage_error(self, bad: str) -> None:
        result = runner.invoke(app, ["ingest", "--season", "2024", "--rounds", bad])
        assert result.exit_code == 2


class TestInspect:
    def test_writes_report_to_out(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr("tyresim.data.inspect.inspect_round", lambda *a, **k: "# report\n")
        out = tmp_path / "r.md"
        result = runner.invoke(
            app, ["inspect", "--season", "2024", "--round", "1", "--out", str(out)]
        )
        assert result.exit_code == 0, result.output
        assert out.read_text(encoding="utf-8") == "# report\n"

    def test_failure_exits_1(self, monkeypatch: pytest.MonkeyPatch) -> None:
        def boom(*_a: object, **_k: object) -> str:
            raise UnknownRoundError("round 9 is not in the 2024 schedule")

        monkeypatch.setattr("tyresim.data.inspect.inspect_round", boom)
        result = runner.invoke(app, ["inspect", "--season", "2024", "--round", "9"])
        assert result.exit_code == 1


@pytest.mark.parametrize(
    ("argv", "message"),
    [
        (["backtest", "--season", "2024"], "no race facts for 2024"),
        (["report", "--season", "2024"], "tyresim backtest --season 2024"),
    ],
)
def test_backtest_and_report_without_inputs_exit_1(
    argv: list[str], message: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("TYRESIM_ARTIFACTS_DIR", str(tmp_path / "artifacts"))
    monkeypatch.setenv("TYRESIM_REPORTS_DIR", str(tmp_path / "reports"))
    result = runner.invoke(app, argv)
    assert result.exit_code == 1
    assert message in result.output


@pytest.mark.parametrize("command", ["simulate", "optimise", "policy"])
def test_simulator_without_artifacts_exits_1(command: str) -> None:
    result = runner.invoke(app, [command, "--season", "2024", "--circuit", "bahrain"])
    assert result.exit_code == 1
    assert "no race facts for 2024" in result.output


def test_simulate_rejects_unknown_safety_car_mode() -> None:
    result = runner.invoke(
        app, ["simulate", "--season", "2024", "--circuit", "bahrain", "--sc", "sometimes"]
    )
    assert result.exit_code == 2


def test_invalid_config_exits_1(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    cfg = tmp_path / "c.yaml"
    cfg.write_text("n_simz: 5\n", encoding="utf-8")
    monkeypatch.setenv(CONFIG_FILE_ENV_VAR, str(cfg))
    result = runner.invoke(app, ["clean", "--season", "2024"])
    assert result.exit_code == 1
    assert "invalid configuration" in result.output


def _unexpected(*_a: object, **_k: object) -> None:
    msg = "ingest_season must not run with --results-only"
    raise AssertionError(msg)
