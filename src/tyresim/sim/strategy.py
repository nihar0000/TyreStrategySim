"""
Pit strategies: what a plan is, and every legal plan for a race.

A strategy is the sequence of compounds and the in-lap of each stop, e.g.
MEDIUM until the end of lap 22, then HARD to the flag: "M-22-H". The rules
every generated plan obeys (PROJECT_SPEC §7.4):

  - at least two different dry compounds (the two-compound rule of a dry
    race, so at least one stop);
  - every stint at least sim_min_stint_laps long and no longer than that
    compound's cap at this race (race_facts.stint_caps: the tyre lives
    teams actually ran there, plus a margin), because the degradation
    curve is only measured that far;
  - 1 to max_stops stops, pit laps between lap 1 and the last lap.

For the optimiser the candidates live in padded NumPy arrays (StrategySet)
rather than objects: a 3-stop search at a 57-lap race has hundreds of
thousands of legal plans, and the deterministic screen scores all of them
in one vectorised pass.
"""

from __future__ import annotations

import itertools
import re
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
import numpy.typing as npt

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

IntArray = npt.NDArray[np.int64]

MAX_STOPS = 3
MAX_STINTS = MAX_STOPS + 1
LETTER: Mapping[str, str] = {"HARD": "H", "MEDIUM": "M", "SOFT": "S"}
COMPOUND_OF: Mapping[str, str] = {v: k for k, v in LETTER.items()}

_LABEL_RE = re.compile(r"^[HMS](-\d+-[HMS])+$")


class StrategyError(ValueError):
    """A strategy is malformed or breaks a rule."""


@dataclass(frozen=True)
class Strategy:
    """Compounds in order and the in-lap of each stop."""

    compounds: tuple[str, ...]
    pit_laps: tuple[int, ...]

    def __post_init__(self) -> None:
        if len(self.pit_laps) != len(self.compounds) - 1:
            msg = f"{len(self.compounds)} stints need {len(self.compounds) - 1} pit laps"
            raise StrategyError(msg)
        if len(self.pit_laps) > MAX_STOPS:
            msg = f"at most {MAX_STOPS} stops are simulated, got {len(self.pit_laps)}"
            raise StrategyError(msg)
        if any(c not in LETTER for c in self.compounds):
            msg = f"unknown compound in {self.compounds}"
            raise StrategyError(msg)
        if any(b <= a for a, b in itertools.pairwise(self.pit_laps)) or (
            self.pit_laps and self.pit_laps[0] < 1
        ):
            msg = f"pit laps must increase from lap 1: {self.pit_laps}"
            raise StrategyError(msg)

    @property
    def n_stops(self) -> int:
        return len(self.pit_laps)

    @property
    def family(self) -> str:
        """The compound sequence, e.g. 'M-H': plans that differ only in pit laps."""
        return "-".join(LETTER[c] for c in self.compounds)

    @property
    def label(self) -> str:
        parts = [LETTER[self.compounds[0]]]
        for lap, c in zip(self.pit_laps, self.compounds[1:], strict=True):
            parts += [str(lap), LETTER[c]]
        return "-".join(parts)

    def stint_lengths(self, n_laps: int) -> tuple[int, ...]:
        bounds = (0, *self.pit_laps, n_laps)
        return tuple(b - a for a, b in itertools.pairwise(bounds))

    def problems(self, n_laps: int, min_stint: int, caps: Mapping[str, int]) -> list[str]:
        """Rules this plan breaks at a race (empty list: legal)."""
        out: list[str] = []
        if len(set(self.compounds)) < 2:
            out.append("uses only one dry compound (two-compound rule)")
        if self.pit_laps and self.pit_laps[-1] >= n_laps:
            out.append(f"last stop on lap {self.pit_laps[-1]} of a {n_laps}-lap race")
        for c, length in zip(self.compounds, self.stint_lengths(n_laps), strict=True):
            cap = caps.get(c)
            if length < min_stint:
                out.append(f"{c} stint of {length} laps (< {min_stint})")
            if cap is None:
                out.append(f"{c} isn't modelled at this race")
            elif length > cap:
                out.append(f"{c} stint of {length} laps (> cap {cap})")
        return out

    @classmethod
    def parse(cls, text: str) -> Strategy:
        """'M-22-H-45-S' -> MEDIUM to lap 22, HARD to lap 45, then SOFT."""
        clean = text.strip().upper()
        if not _LABEL_RE.match(clean):
            msg = f"expected a plan like 'M-22-H' or 'S-15-M-40-H', got {text!r}"
            raise StrategyError(msg)
        parts = clean.split("-")
        return cls(tuple(COMPOUND_OF[p] for p in parts[::2]), tuple(int(p) for p in parts[1::2]))


@dataclass(frozen=True)
class StrategySet:
    """Many plans as padded arrays, for vectorised scoring.

    seq[i, j] is the compound index (into `compounds`) of stint j of plan i,
    -1 past the last stint; lengths[i, j] its length in laps (0 if padded).
    """

    compounds: tuple[str, ...]
    seq: IntArray
    lengths: IntArray

    def __post_init__(self) -> None:
        if self.seq.shape != self.lengths.shape or self.seq.ndim != 2:
            msg = "seq and lengths must be equal (N, stints) arrays"
            raise StrategyError(msg)

    def __len__(self) -> int:
        return int(self.seq.shape[0])

    @property
    def n_stops(self) -> IntArray:
        out: IntArray = (self.seq >= 0).sum(axis=1) - 1
        return out

    @property
    def pit_laps(self) -> IntArray:
        """(N, MAX_STOPS) in-laps, 0 where a plan has fewer stops."""
        ends = np.cumsum(self.lengths, axis=1)[:, :-1]
        out: IntArray = np.where(self.seq[:, 1:] >= 0, ends, 0)
        return out

    def family_keys(self) -> list[str]:
        letters = [LETTER[c] for c in self.compounds]
        return ["-".join(letters[k] for k in row if k >= 0) for row in self.seq.tolist()]

    def strategy(self, i: int) -> Strategy:
        stints = [k for k in self.seq[i].tolist() if k >= 0]
        laps = [int(x) for x in self.pit_laps[i].tolist()[: len(stints) - 1]]
        return Strategy(tuple(self.compounds[k] for k in stints), tuple(laps))

    def subset(self, index: Sequence[int] | IntArray) -> StrategySet:
        idx = np.asarray(index, dtype=np.int64)
        return StrategySet(self.compounds, self.seq[idx], self.lengths[idx])

    @classmethod
    def from_strategies(
        cls, strategies: Sequence[Strategy], compounds: Sequence[str], n_laps: int
    ) -> StrategySet:
        """Pack plans; every compound they use must be in `compounds`."""
        width = max([MAX_STINTS, *(len(s.compounds) for s in strategies)])
        seq = np.full((len(strategies), width), -1, dtype=np.int64)
        lengths = np.zeros((len(strategies), width), dtype=np.int64)
        for i, s in enumerate(strategies):
            missing = [c for c in s.compounds if c not in compounds]
            if missing:
                msg = f"{s.label}: {missing} not among the modelled compounds {list(compounds)}"
                raise StrategyError(msg)
            stints = s.stint_lengths(n_laps)
            if min(stints) < 1:
                msg = f"{s.label}: a stint of {min(stints)} laps in a {n_laps}-lap race"
                raise StrategyError(msg)
            seq[i, : len(s.compounds)] = [compounds.index(c) for c in s.compounds]
            lengths[i, : len(stints)] = stints
        return cls(tuple(compounds), seq, lengths)


def generate(
    n_laps: int,
    compounds: Sequence[str],
    *,
    max_stops: int,
    min_stint: int,
    caps: Mapping[str, int],
) -> StrategySet:
    """Every legal plan with 1 to max_stops stops on the given compounds.

    For each compound sequence that uses at least two compounds, every
    combination of stint lengths within [min_stint, cap] that adds up to the
    race distance (i.e. every pit lap within the feasible bounds).
    """
    if not 1 <= max_stops <= MAX_STOPS:
        msg = f"max_stops must be 1-{MAX_STOPS}, got {max_stops}"
        raise StrategyError(msg)
    upper = [min(caps.get(c, 0), n_laps) for c in compounds]
    seqs: list[IntArray] = []
    lens: list[IntArray] = []
    for stops in range(1, max_stops + 1):
        for combo in itertools.product(range(len(compounds)), repeat=stops + 1):
            if len(set(combo)) < 2 or any(upper[k] < min_stint for k in combo):
                continue
            # Free stint lengths for all but the last stint; the last one is
            # whatever is left, kept only if it is within its own bounds.
            grids = np.meshgrid(
                *(np.arange(min_stint, upper[k] + 1, dtype=np.int64) for k in combo[:-1]),
                indexing="ij",
            )
            free = np.stack([g.ravel() for g in grids], axis=1)
            last = n_laps - free.sum(axis=1)
            ok = (last >= min_stint) & (last <= upper[combo[-1]])
            if not ok.any():
                continue
            n = int(ok.sum())
            block = np.zeros((n, MAX_STINTS), dtype=np.int64)
            block[:, :stops] = free[ok]
            block[:, stops] = last[ok]
            seq = np.full((n, MAX_STINTS), -1, dtype=np.int64)
            seq[:, : stops + 1] = combo
            seqs.append(seq)
            lens.append(block)
    if not seqs:
        empty = np.zeros((0, MAX_STINTS), dtype=np.int64)
        return StrategySet(tuple(compounds), empty, empty.copy())
    return StrategySet(tuple(compounds), np.concatenate(seqs), np.concatenate(lens))
