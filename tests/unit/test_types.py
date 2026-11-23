"""Invariants enforced by the pipeline's types (RoundStatus, Manifest, FileEntry,
CleaningReport, RoundData, compound vocabulary)."""

from __future__ import annotations

from dataclasses import replace
from datetime import UTC, datetime

import pytest
from pydantic import ValidationError

from tests.synthetic import build
from tyresim.data.clean import CleaningError, CleaningReport
from tyresim.data.ingest import FileEntry, Manifest, RoundStatus, normalise_compound
from tyresim.data.schemas import FLAG_COLUMNS, Compound

NOW = datetime(2024, 12, 1, tzinfo=UTC)
SHA = "a" * 64


def status(**kw: object) -> RoundStatus:
    base: dict[str, object] = {
        "round": 1,
        "race_name": "GP",
        "status": "ok",
        "session_key": 9,
        "attempted_at": NOW,
    }
    return RoundStatus(**(base | kw))  # type: ignore[arg-type]


class TestRoundStatus:
    def test_valid_ok_and_failed(self) -> None:
        assert status().status == "ok"
        assert status(status="failed", reason="boom", session_key=None).status == "failed"

    @pytest.mark.parametrize(
        "bad",
        [
            {"session_key": None},  # ok without a session
            {"reason": "why?"},  # ok with a reason
            {"status": "failed"},  # failed without a reason
            {"status": "skipped", "reason": ""},
            {"last_error": "x"},  # last_error without its timestamp
            {"last_error_at": NOW},  # timestamp without last_error
            {"status": "failed", "reason": "r", "last_error": "x", "last_error_at": NOW},
            {"attempted_at": datetime(2024, 12, 1)},  # naive timestamp
            {"round": 0},
        ],
    )
    def test_invalid_combinations_rejected(self, bad: dict[str, object]) -> None:
        with pytest.raises(ValidationError):
            status(**bad)

    def test_failed_attempt_keeps_previous_ok(self) -> None:
        later = datetime(2024, 12, 2, tzinfo=UTC)
        merged = status(status="failed", reason="HTTP 503", session_key=None, attempted_at=later)
        result = merged.merged_with(status())
        assert result.status == "ok"
        assert result.attempted_at == NOW  # still when the files were written
        assert result.last_error == "failed: HTTP 503"
        assert result.last_error_at == later

    def test_ok_attempt_replaces_previous(self) -> None:
        new = status(session_key=10)
        assert new.merged_with(status()) is new

    def test_failure_over_failure_is_just_the_new_failure(self) -> None:
        old = status(status="failed", reason="a", session_key=None)
        new = status(status="failed", reason="b", session_key=None)
        assert new.merged_with(old) is new


class TestManifest:
    def manifest(self, **kw: object) -> Manifest:
        base: dict[str, object] = {
            "season": 2024,
            "tyresim_version": "0",
            "git_sha": "x",
            "config_hash": "y",
            "jolpica_base_url": "j",
            "openf1_base_url": "o",
            "updated_at": NOW,
            "rounds": (status(),),
            "files": (FileEntry(path="r01/laps.parquet", sha256=SHA, rows=10),),
        }
        return Manifest(**(base | kw))  # type: ignore[arg-type]

    def test_valid(self) -> None:
        assert self.manifest().ok_rounds() == [1]

    def test_duplicate_rounds_rejected(self) -> None:
        with pytest.raises(ValidationError, match="duplicate rounds"):
            self.manifest(rounds=(status(), status()))

    def test_duplicate_paths_rejected(self) -> None:
        entry = FileEntry(path="r01/laps.parquet", sha256=SHA, rows=1)
        with pytest.raises(ValidationError, match="duplicate file paths"):
            self.manifest(files=(entry, entry))

    def test_unknown_schema_version_rejected(self) -> None:
        with pytest.raises(ValidationError):
            self.manifest(schema_version=99)

    def test_unknown_field_rejected(self) -> None:
        with pytest.raises(ValidationError):
            self.manifest(surprise=1)

    @pytest.mark.parametrize(
        "bad",
        [
            {"path": "../etc/passwd", "sha256": SHA, "rows": 1},
            {"path": "r01/laps.parquet", "sha256": "zz", "rows": 1},
            {"path": "r01/laps.parquet", "sha256": SHA, "rows": -3},
        ],
    )
    def test_file_entry_fields_checked(self, bad: dict[str, object]) -> None:
        with pytest.raises(ValidationError):
            FileEntry(**bad)  # type: ignore[arg-type]


def report(**kw: object) -> CleaningReport:
    counts = dict.fromkeys(FLAG_COLUMNS, 0)
    base: dict[str, object] = {
        "season": 2024,
        "round_num": 1,
        "race_name": "X",
        "total_laps": 10,
        "removed_counts": counts,
        "first_rule_counts": counts,
        "total_removed": 0,
        "disruption_removed": 0,
        "exclusion_threshold": 0.5,
    }
    return CleaningReport(**(base | kw))  # type: ignore[arg-type]


class TestCleaningReport:
    @pytest.mark.parametrize("threshold", [0.0, 7.0, -0.5])
    def test_threshold_range(self, threshold: float) -> None:
        with pytest.raises(ValueError, match="exclusion_threshold"):
            report(exclusion_threshold=threshold)

    def test_first_rule_cannot_exceed_any_rule_count(self) -> None:
        removed = dict.fromkeys(FLAG_COLUMNS, 0)
        first = dict.fromkeys(FLAG_COLUMNS, 0)
        first["flag_traffic"] = 2  # but removed_counts says 0 traffic laps
        with pytest.raises(ValueError, match="exceeds removed_counts"):
            report(removed_counts=removed, first_rule_counts=first, total_removed=2)

    def test_zero_laps_rejected(self) -> None:
        with pytest.raises(ValueError, match="total_laps"):
            report(total_laps=0)

    def test_negative_diagnostic_rejected(self) -> None:
        with pytest.raises(ValueError, match="non-negative"):
            report(diagnostics={"laps_without_gap_data": -1})


class TestRoundData:
    def test_tables_from_another_round_rejected(self) -> None:
        data = build()
        other = data.weather.assign(round=2)
        with pytest.raises(CleaningError, match="weather has rows for"):
            replace(data, weather=other)

    def test_laps_from_two_rounds_rejected(self) -> None:
        data = build()
        laps = data.laps.copy()
        laps.loc[laps.index[0], "round"] = 2
        with pytest.raises(CleaningError, match="exactly one"):
            replace(data, laps=laps)

    def test_identity_equality_does_not_raise(self) -> None:
        a, b = build(), build()
        assert a == a
        assert a != b  # would raise "truth value of a DataFrame is ambiguous" with eq=True

    def test_season_and_round(self) -> None:
        data = build()
        assert (data.season, data.round_num) == (2024, 1)


def test_normalise_compound_returns_enum() -> None:
    assert normalise_compound("intermediate") is Compound.INTER
    assert normalise_compound(None) is None
