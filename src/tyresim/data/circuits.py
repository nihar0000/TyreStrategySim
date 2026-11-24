"""
Venue of each race: which physical track a (season, round) was held at.

Why this exists: Safety Car risk is a property of the track layout (walls,
run-off, how hard it is to recover a stopped car), so the Safety Car model
pools a venue's history across seasons (ADR 0008). Race names can't be used
as the key: in 2026 the "Spanish Grand Prix" moved to Madrid while Barcelona
hosted the "Barcelona Grand Prix", and the "Bahrain Grand Prix in Malaysia"
was held at Sepang. No API we use gives a venue id, so the mapping is
curated by hand in configs/circuits.yaml, like the compound nominations.
"""

from __future__ import annotations

from types import MappingProxyType
from typing import TYPE_CHECKING

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from tyresim.data.strict_yaml import as_int, load_strict

if TYPE_CHECKING:
    from collections.abc import Mapping
    from pathlib import Path


class CircuitsError(ValueError):
    """The venue file is missing, malformed or disagrees with the data."""


class RaceVenue(BaseModel):
    """Where one race was held."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    race_name: str = Field(min_length=1)
    venue: str = Field(pattern=r"^[a-z0-9_]+$")
    # Required only where the race name doesn't make the venue obvious.
    source: str | None = Field(default=None, pattern=r"^https?://")


class Venues:
    """Every curated venue, looked up by (season, round)."""

    def __init__(self, races: Mapping[tuple[int, int], RaceVenue]) -> None:
        self._races: Mapping[tuple[int, int], RaceVenue] = MappingProxyType(dict(races))

    def get(self, season: int, round_num: int) -> RaceVenue | None:
        return self._races.get((season, round_num))

    def for_race(self, season: int, round_num: int, race_name: str) -> str | None:
        """The race's venue slug, checking that the file's race name matches.

        A mismatch means the file and the data disagree about which race a
        round is (calendar change, typo); attaching the wrong track's Safety
        Car history would be silently wrong, so it fails loudly instead.
        Returns None if the race isn't in the file.
        """
        race = self.get(season, round_num)
        if race is None:
            return None
        if race.race_name != race_name:
            msg = (
                f"circuits file {season} round {round_num} says {race.race_name!r} "
                f"but the data says {race_name!r}"
            )
            raise CircuitsError(msg)
        return race.venue

    def __len__(self) -> int:
        return len(self._races)


def load_venues(path: Path) -> Venues:
    """Load and validate the venue file. Raises CircuitsError."""
    try:
        loaded = load_strict(path)
    except (OSError, yaml.YAMLError) as exc:
        msg = f"cannot read circuits file {path}: {exc}"
        raise CircuitsError(msg) from exc
    if loaded is None:
        msg = f"{path} is empty; write {{}} if no venues are intended"
        raise CircuitsError(msg)
    if not isinstance(loaded, dict):
        msg = f"{path} must map season -> round -> venue"
        raise CircuitsError(msg)

    races: dict[tuple[int, int], RaceVenue] = {}
    for season_key, rounds in loaded.items():
        season = _int(season_key, f"{path}: season key")
        if not isinstance(rounds, dict):
            msg = f"{path}: season {season} must map round -> venue"
            raise CircuitsError(msg)
        for round_key, entry in rounds.items():
            round_num = _int(round_key, f"{path}: {season} round key")
            if round_num < 1:
                msg = f"{path}: {season} round {round_num} must be >= 1"
                raise CircuitsError(msg)
            if (season, round_num) in races:
                msg = f"{path}: {season} round {round_num} appears twice"
                raise CircuitsError(msg)
            try:
                races[(season, round_num)] = RaceVenue.model_validate(entry)
            except ValidationError as exc:
                msg = f"{path}: {season} round {round_num} is invalid: {exc}"
                raise CircuitsError(msg) from exc
    return Venues(races)


def _int(value: object, what: str) -> int:
    try:
        return as_int(value)
    except ValueError as exc:
        msg = f"{what} must be an integer, got {value!r}"
        raise CircuitsError(msg) from exc
