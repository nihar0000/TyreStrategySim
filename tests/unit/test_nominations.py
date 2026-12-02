"""Compound nominations: parsing, rules, lookups and the committed file itself."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from tyresim.data.nominations import (
    Nominations,
    NominationsError,
    RaceNomination,
    load_nominations,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
REAL_FILE = REPO_ROOT / "configs" / "compound_nominations.yaml"
FIXTURE_MANIFEST = REPO_ROOT / "tests" / "fixtures" / "raw" / "2024" / "manifest.json"

ENTRY = """\
    race_name: Test Grand Prix
    HARD: C2
    MEDIUM: C3
    SOFT: C4
    source: https://press.pirelli.com/x/
"""


def _write(tmp_path: Path, text: str) -> Path:
    path = tmp_path / "noms.yaml"
    path.write_text(text, encoding="utf-8")
    return path


class TestRaceNomination:
    def test_parses_c_labels(self) -> None:
        r = RaceNomination.model_validate(
            {"race_name": "X", "HARD": "C1", "MEDIUM": "C2", "SOFT": "C3", "source": "https://a"}
        )
        assert (r.hard, r.medium, r.soft) == (1, 2, 3)

    def test_lookup_by_label(self) -> None:
        r = RaceNomination(race_name="X", HARD=3, MEDIUM=4, SOFT=5, source="https://a")
        assert r.c_number("SOFT") == 5
        assert r.c_number("HARD") == 3
        assert r.c_number("INTER") is None
        assert r.c_number("WET") is None
        assert r.c_number("nonsense") is None

    def test_gap_between_steps_allowed(self) -> None:
        r = RaceNomination(race_name="X", HARD=1, MEDIUM=3, SOFT=4, source="https://a")
        assert r.medium == 3

    @pytest.mark.parametrize(
        ("hard", "medium", "soft"),
        [(3, 2, 4), (2, 2, 3), (4, 3, 2), (2, 4, 3)],
    )
    def test_order_enforced(self, hard: int, medium: int, soft: int) -> None:
        with pytest.raises(ValueError, match="HARD < MEDIUM < SOFT"):
            RaceNomination(race_name="X", HARD=hard, MEDIUM=medium, SOFT=soft, source="https://a")

    @pytest.mark.parametrize("bad", ["C0", "C7", 0, 7, "S", None])
    def test_range_enforced(self, bad: object) -> None:
        with pytest.raises(ValueError):
            RaceNomination.model_validate(
                {"race_name": "X", "HARD": bad, "MEDIUM": "C5", "SOFT": "C6", "source": "https://a"}
            )

    def test_source_must_be_url(self) -> None:
        with pytest.raises(ValueError):
            RaceNomination(race_name="X", HARD=1, MEDIUM=2, SOFT=3, source="Pirelli said so")

    def test_unknown_key_rejected(self) -> None:
        with pytest.raises(ValueError):
            RaceNomination.model_validate(
                {
                    "race_name": "X",
                    "HARD": 1,
                    "MEDIUM": 2,
                    "SOFT": 3,
                    "source": "https://a",
                    "SUPERSOFT": 4,
                }
            )


class TestLoad:
    def test_loads_and_looks_up(self, tmp_path: Path) -> None:
        noms = load_nominations(_write(tmp_path, f'"2024":\n  1:\n{ENTRY}'))
        assert len(noms) == 1
        assert noms.c_number(2024, 1, "MEDIUM") == 3
        assert noms.c_number(2024, 2, "MEDIUM") is None  # race not in file
        assert noms.seasons() == [2024]

    def test_empty_file_is_an_error(self, tmp_path: Path) -> None:
        with pytest.raises(NominationsError, match="empty"):
            load_nominations(_write(tmp_path, ""))

    def test_explicit_empty_mapping_is_allowed(self, tmp_path: Path) -> None:
        assert len(load_nominations(_write(tmp_path, "{}\n"))) == 0

    def test_missing_file_raises(self, tmp_path: Path) -> None:
        with pytest.raises(NominationsError, match="cannot read"):
            load_nominations(tmp_path / "nope.yaml")

    def test_duplicate_round_key_rejected(self, tmp_path: Path) -> None:
        text = f'"2024":\n  1:\n{ENTRY}  1:\n{ENTRY}'
        with pytest.raises(NominationsError, match="duplicate key"):
            load_nominations(_write(tmp_path, text))

    def test_int_and_str_season_for_same_round_rejected(self, tmp_path: Path) -> None:
        text = f'"2024":\n  1:\n{ENTRY}2024:\n  1:\n{ENTRY}'
        with pytest.raises(NominationsError, match="appears twice"):
            load_nominations(_write(tmp_path, text))

    @pytest.mark.parametrize(
        "text",
        [
            "- just a list\n",
            '"2024": [1, 2]\n',
            f'"twenty":\n  1:\n{ENTRY}',
            f'"2024":\n  first:\n{ENTRY}',
            f'"2024":\n  0:\n{ENTRY}',
            f"true:\n  1:\n{ENTRY}",
        ],
    )
    def test_bad_structure_rejected(self, tmp_path: Path, text: str) -> None:
        with pytest.raises(NominationsError):
            load_nominations(_write(tmp_path, text))

    def test_invalid_entry_names_the_race(self, tmp_path: Path) -> None:
        text = '"2024":\n  3:\n    race_name: X\n    HARD: C3\n    MEDIUM: C2\n    SOFT: C4\n'
        with pytest.raises(NominationsError, match="2024 round 3"):
            load_nominations(_write(tmp_path, text))

    def test_for_race_checks_name(self, tmp_path: Path) -> None:
        noms = load_nominations(_write(tmp_path, f'"2024":\n  1:\n{ENTRY}'))
        assert noms.for_race(2024, 1, "Test Grand Prix") is not None
        assert noms.for_race(2024, 9, "Anything") is None
        with pytest.raises(NominationsError, match="Other Grand Prix"):
            noms.for_race(2024, 1, "Other Grand Prix")

    def test_is_read_only(self) -> None:
        noms = Nominations({})
        with pytest.raises(TypeError):
            noms._races[(2024, 1)] = None  # type: ignore[index]


class TestCommittedFile:
    """The real, curated file: loads, and agrees with the ingested races."""

    def test_loads(self) -> None:
        noms = load_nominations(REAL_FILE)
        assert len(noms) >= 24

    def test_2024_is_complete(self) -> None:
        noms = load_nominations(REAL_FILE)
        assert all(noms.get(2024, r) is not None for r in range(1, 25))

    def test_race_names_match_fixture_manifest(self) -> None:
        noms = load_nominations(REAL_FILE)
        manifest = json.loads(FIXTURE_MANIFEST.read_text(encoding="utf-8"))
        for entry in manifest["rounds"]:
            assert noms.for_race(2024, entry["round"], entry["race_name"]) is not None

    def test_known_2024_values(self) -> None:
        # Spot checks against the Pirelli releases cited in the file.
        noms = load_nominations(REAL_FILE)
        assert noms.c_number(2024, 1, "HARD") == 1  # Bahrain C1/C2/C3
        assert noms.c_number(2024, 8, "SOFT") == 5  # Monaco C3/C4/C5
        assert noms.c_number(2024, 19, "HARD") == 2  # Austin C2/C3/C4
