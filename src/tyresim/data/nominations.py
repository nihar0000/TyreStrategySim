"""
Pirelli compound nominations: the C-number behind each race's HARD/MEDIUM/SOFT.

Why this matters: OpenF1 only says "SOFT", but the soft is the C3 at Suzuka
and the C5 at Monaco, two very different rubbers. Degradation is a property
of the rubber, so anything that compares races (pooling a thin soft-tyre
sample towards the season average, judging whether a softer tyre wears
faster) must use the C-number. The mapping comes from the hand-curated,
sourced file configs/compound_nominations.yaml.
"""

from __future__ import annotations

from types import MappingProxyType
from typing import TYPE_CHECKING, Annotated, Self

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

from tyresim.data.schemas import Compound

if TYPE_CHECKING:
    from collections.abc import Mapping
    from pathlib import Path

# C1 is the hardest compound in Pirelli's range. C6 existed in 2025 only;
# allowing it everywhere is harmless because each entry is sourced.
MIN_C_NUMBER = 1
MAX_C_NUMBER = 6

CNumber = Annotated[int, Field(ge=MIN_C_NUMBER, le=MAX_C_NUMBER)]


class NominationsError(ValueError):
    """The nominations file is missing, malformed or breaks a rule."""


def _parse_c(value: object) -> object:
    """Accept 'C3' (as written in the file) or 3; leave anything else to pydantic."""
    if isinstance(value, str) and value.upper().startswith("C") and value[1:].isdigit():
        return int(value[1:])
    return value


class RaceNomination(BaseModel):
    """The three dry compounds Pirelli nominated for one race."""

    model_config = ConfigDict(frozen=True, extra="forbid", populate_by_name=True)

    race_name: str = Field(min_length=1)
    hard: CNumber = Field(alias="HARD")
    medium: CNumber = Field(alias="MEDIUM")
    soft: CNumber = Field(alias="SOFT")
    source: str = Field(pattern=r"^https?://")

    @model_validator(mode="before")
    @classmethod
    def _c_numbers(cls, data: object) -> object:
        if isinstance(data, dict):
            return {
                k: _parse_c(v) if k in ("HARD", "MEDIUM", "SOFT") else v for k, v in data.items()
            }
        return data

    @model_validator(mode="after")
    def _ordered(self) -> Self:
        # Higher C-number = softer. A gap is allowed (2025 Austin: C1/C3/C4).
        if not self.hard < self.medium < self.soft:
            msg = (
                f"{self.race_name}: need HARD < MEDIUM < SOFT, got "
                f"C{self.hard}/C{self.medium}/C{self.soft}"
            )
            raise ValueError(msg)
        return self

    def c_number(self, compound: Compound | str) -> int | None:
        """C-number for a dry label; None for INTER/WET or anything else."""
        by_label: dict[str, int] = {
            Compound.HARD.value: self.hard,
            Compound.MEDIUM.value: self.medium,
            Compound.SOFT.value: self.soft,
        }
        return by_label.get(str(compound))


class Nominations:
    """All sourced nominations, looked up by (season, round)."""

    def __init__(self, races: Mapping[tuple[int, int], RaceNomination]) -> None:
        self._races: Mapping[tuple[int, int], RaceNomination] = MappingProxyType(dict(races))

    def get(self, season: int, round_num: int) -> RaceNomination | None:
        return self._races.get((season, round_num))

    def c_number(self, season: int, round_num: int, compound: Compound | str) -> int | None:
        """C-number of `compound` at that race, or None if the race isn't in the file."""
        race = self.get(season, round_num)
        return None if race is None else race.c_number(compound)

    def for_race(self, season: int, round_num: int, race_name: str) -> RaceNomination | None:
        """The race's nomination, checking that the file's race name matches.

        A mismatch means the file and the ingested data disagree about which
        race a round is (calendar change, typo), so using it could attach the
        wrong tyres to every lap. That fails loudly instead.
        """
        race = self.get(season, round_num)
        if race is not None and race.race_name != race_name:
            msg = (
                f"compound nominations {season} round {round_num} say "
                f"{race.race_name!r} but the data says {race_name!r}"
            )
            raise NominationsError(msg)
        return race

    def __len__(self) -> int:
        return len(self._races)

    def seasons(self) -> list[int]:
        return sorted({s for s, _ in self._races})


def load_nominations(path: Path) -> Nominations:
    """Load and validate the nominations file. Raises NominationsError."""
    try:
        loaded = yaml.load(path.read_text(encoding="utf-8"), Loader=_StrictLoader)  # noqa: S506
    except (OSError, yaml.YAMLError) as exc:
        msg = f"cannot read compound nominations {path}: {exc}"
        raise NominationsError(msg) from exc
    if loaded is None:
        # An empty file is almost always truncation, and would silently turn
        # off pooling for every race. An intentionally empty file says {}.
        msg = f"{path} is empty; write {{}} if no nominations are intended"
        raise NominationsError(msg)
    if not isinstance(loaded, dict):
        msg = f"{path} must map season -> round -> nomination"
        raise NominationsError(msg)

    races: dict[tuple[int, int], RaceNomination] = {}
    for season_key, rounds in loaded.items():
        season = _as_int(season_key, f"{path}: season key")
        if not isinstance(rounds, dict):
            msg = f"{path}: season {season} must map round -> nomination"
            raise NominationsError(msg)
        for round_key, entry in rounds.items():
            round_num = _as_int(round_key, f"{path}: {season} round key")
            if round_num < 1:
                msg = f"{path}: {season} round {round_num} must be >= 1"
                raise NominationsError(msg)
            if (season, round_num) in races:  # e.g. both 2024 and "2024" as keys
                msg = f"{path}: {season} round {round_num} appears twice"
                raise NominationsError(msg)
            try:
                races[(season, round_num)] = RaceNomination.model_validate(entry)
            except ValidationError as exc:
                msg = f"{path}: {season} round {round_num} is invalid: {exc}"
                raise NominationsError(msg) from exc
    return Nominations(races)


def _as_int(value: object, what: str) -> int:
    if isinstance(value, bool):
        msg = f"{what} must be an integer, got {value!r}"
        raise NominationsError(msg)
    try:
        return int(str(value))
    except ValueError as exc:
        msg = f"{what} must be an integer, got {value!r}"
        raise NominationsError(msg) from exc


class _StrictLoader(yaml.SafeLoader):
    """SafeLoader that rejects duplicate keys.

    Plain safe_load keeps the last of two identical keys without a word, so
    a round pasted twice with different compounds would silently win.
    """


def _no_duplicates(
    loader: _StrictLoader, node: yaml.MappingNode, deep: bool = False
) -> dict[object, object]:
    seen: set[object] = set()
    for key_node, _ in node.value:
        key = loader.construct_object(key_node, deep=deep)
        if key in seen:
            msg = f"duplicate key {key!r} at line {key_node.start_mark.line + 1}"
            raise NominationsError(msg)
        seen.add(key)
    return loader.construct_mapping(node, deep=deep)


_StrictLoader.add_constructor(yaml.resolver.BaseResolver.DEFAULT_MAPPING_TAG, _no_duplicates)
