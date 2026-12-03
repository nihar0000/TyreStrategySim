"""Venue file: parsing, rules, lookups and the committed file itself."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from tyresim.data.circuits import CircuitsError, RaceVenue, Venues, load_venues

REPO_ROOT = Path(__file__).resolve().parents[2]
REAL_FILE = REPO_ROOT / "configs" / "circuits.yaml"
NOMINATIONS = REPO_ROOT / "configs" / "compound_nominations.yaml"
FIXTURE_MANIFEST = REPO_ROOT / "tests" / "fixtures" / "raw" / "2024" / "manifest.json"

ENTRY = "    race_name: Test Grand Prix\n    venue: test_track\n"


def _write(tmp_path: Path, text: str) -> Path:
    path = tmp_path / "circuits.yaml"
    path.write_text(text, encoding="utf-8")
    return path


class TestRaceVenue:
    def test_slug_must_be_lower_snake(self) -> None:
        with pytest.raises(ValueError, match="venue"):
            RaceVenue.model_validate({"race_name": "X", "venue": "Test Track"})

    def test_source_must_be_a_url(self) -> None:
        with pytest.raises(ValueError, match="source"):
            RaceVenue.model_validate({"race_name": "X", "venue": "x", "source": "a press release"})

    def test_unknown_key_rejected(self) -> None:
        with pytest.raises(ValueError, match="circuit"):
            RaceVenue.model_validate({"race_name": "X", "venue": "x", "circuit": "y"})


class TestLoad:
    def test_loads_and_looks_up(self, tmp_path: Path) -> None:
        venues = load_venues(_write(tmp_path, f'"2024":\n  1:\n{ENTRY}'))
        assert len(venues) == 1
        assert venues.for_race(2024, 1, "Test Grand Prix") == "test_track"
        assert venues.for_race(2024, 2, "Anything") is None  # race not in file

    def test_for_race_checks_name(self, tmp_path: Path) -> None:
        venues = load_venues(_write(tmp_path, f'"2024":\n  1:\n{ENTRY}'))
        with pytest.raises(CircuitsError, match="Other Grand Prix"):
            venues.for_race(2024, 1, "Other Grand Prix")

    def test_empty_file_is_an_error(self, tmp_path: Path) -> None:
        with pytest.raises(CircuitsError, match="empty"):
            load_venues(_write(tmp_path, ""))

    def test_explicit_empty_mapping_is_allowed(self, tmp_path: Path) -> None:
        assert len(load_venues(_write(tmp_path, "{}\n"))) == 0

    def test_missing_file_raises(self, tmp_path: Path) -> None:
        with pytest.raises(CircuitsError, match="cannot read"):
            load_venues(tmp_path / "nope.yaml")

    def test_duplicate_round_key_rejected(self, tmp_path: Path) -> None:
        text = f'"2024":\n  1:\n{ENTRY}  1:\n{ENTRY}'
        with pytest.raises(CircuitsError, match="duplicate key"):
            load_venues(_write(tmp_path, text))

    def test_int_and_str_season_for_same_round_rejected(self, tmp_path: Path) -> None:
        text = f'"2024":\n  1:\n{ENTRY}2024:\n  1:\n{ENTRY}'
        with pytest.raises(CircuitsError, match="appears twice"):
            load_venues(_write(tmp_path, text))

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
        with pytest.raises(CircuitsError):
            load_venues(_write(tmp_path, text))

    def test_invalid_entry_names_the_race(self, tmp_path: Path) -> None:
        text = '"2024":\n  3:\n    race_name: X\n    venue: Not A Slug\n'
        with pytest.raises(CircuitsError, match="2024 round 3"):
            load_venues(_write(tmp_path, text))

    def test_is_read_only(self) -> None:
        venues = Venues({})
        with pytest.raises(TypeError):
            venues._races[(2024, 1)] = None  # type: ignore[index]


class TestCommittedFile:
    """The real, curated file: loads, is complete and agrees with the data."""

    def test_every_round_of_2024_to_2026_has_a_venue(self) -> None:
        venues = load_venues(REAL_FILE)
        counts = {2024: 24, 2025: 24, 2026: 23}
        for season, n in counts.items():
            assert all(venues.get(season, r) is not None for r in range(1, n + 1)), season

    def test_race_names_match_fixture_manifest(self) -> None:
        venues = load_venues(REAL_FILE)
        manifest = json.loads(FIXTURE_MANIFEST.read_text(encoding="utf-8"))
        for entry in manifest["rounds"]:
            assert venues.for_race(2024, entry["round"], entry["race_name"]) is not None

    def test_race_names_match_the_nominations_file(self) -> None:
        # Both files are curated from the same calendar; a disagreement means
        # one of them has a typo or a stale round number.
        from tyresim.data.nominations import load_nominations

        venues, noms = load_venues(REAL_FILE), load_nominations(NOMINATIONS)
        for season, n in {2024: 24, 2025: 24, 2026: 23}.items():
            for r in range(1, n + 1):
                nom = noms.get(season, r)
                if nom is not None:
                    assert venues.for_race(season, r, nom.race_name) is not None

    def test_renamed_2026_races_point_at_the_right_track(self) -> None:
        venues = load_venues(REAL_FILE)
        assert venues.for_race(2026, 14, "Spanish Grand Prix") == "madrid"
        assert venues.for_race(2026, 7, "Barcelona Grand Prix") == "barcelona"
        assert venues.for_race(2024, 10, "Spanish Grand Prix") == "barcelona"
        assert venues.for_race(2026, 16, "Bahrain Grand Prix in Malaysia") == "sepang"
        assert venues.for_race(2024, 1, "Bahrain Grand Prix") == "bahrain"
        # Unusual mappings carry their source.
        for season, r in ((2026, 7), (2026, 14), (2026, 16), (2026, 20)):
            entry = venues.get(season, r)
            assert entry is not None and entry.source is not None
