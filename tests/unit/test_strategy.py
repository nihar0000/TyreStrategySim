"""Strategy objects, parsing, rule checks and the vectorised generator."""

from __future__ import annotations

import itertools

import numpy as np
import pytest

from tyresim.sim.strategy import (
    MAX_STINTS,
    Strategy,
    StrategyError,
    StrategySet,
    generate,
)

H, M, S = "HARD", "MEDIUM", "SOFT"


class TestStrategy:
    def test_label_family_and_stints(self) -> None:
        s = Strategy((M, H, S), (20, 45))
        assert s.label == "M-20-H-45-S"
        assert s.family == "M-H-S"
        assert s.n_stops == 2
        assert s.stint_lengths(57) == (20, 25, 12)

    @pytest.mark.parametrize("text", ["M-22-H", "s-15-m-40-h", " H-30-M "])
    def test_parse_round_trips(self, text: str) -> None:
        s = Strategy.parse(text)
        assert Strategy.parse(s.label) == s
        assert s.label == text.strip().upper()

    @pytest.mark.parametrize("text", ["M", "M-22", "M-H", "X-22-H", "M-22-H-", "M-x-H", ""])
    def test_bad_labels_rejected(self, text: str) -> None:
        with pytest.raises(StrategyError):
            Strategy.parse(text)

    @pytest.mark.parametrize(
        ("compounds", "pits"),
        [
            ((M, H), ()),
            ((M, H), (10, 20)),
            (("INTER", H), (10,)),
            ((M, H, S), (30, 20)),
            ((M, H), (0,)),
        ],
    )
    def test_malformed_rejected(self, compounds: tuple[str, ...], pits: tuple[int, ...]) -> None:
        with pytest.raises(StrategyError):
            Strategy(compounds, pits)

    def test_problems(self) -> None:
        caps = {H: 40, M: 30}
        assert Strategy((M, H), (25,)).problems(57, 5, caps) == []
        assert any("two-compound" in p for p in Strategy((H, H), (25,)).problems(57, 5, caps))
        assert any("cap" in p for p in Strategy((M, H), (35,)).problems(57, 5, caps))
        assert any("< 5" in p for p in Strategy((M, H), (3,)).problems(57, 5, caps))
        assert any("modelled" in p for p in Strategy((S, H), (20,)).problems(57, 5, caps))
        assert any("last stop" in p for p in Strategy((M, H), (57,)).problems(57, 5, caps))


def _brute_force(
    n_laps: int, compounds: tuple[str, ...], max_stops: int, min_stint: int, caps: dict[str, int]
) -> set[str]:
    out = set()
    for stops in range(1, max_stops + 1):
        for combo in itertools.product(compounds, repeat=stops + 1):
            if len(set(combo)) < 2:
                continue
            for pits in itertools.combinations(range(1, n_laps), stops):
                s = Strategy(combo, pits)
                if not s.problems(n_laps, min_stint, caps):
                    out.add(s.label)
    return out


class TestGenerate:
    @pytest.mark.parametrize("max_stops", [1, 2, 3])
    def test_matches_brute_force(self, max_stops: int) -> None:
        caps = {H: 12, M: 9, S: 5}
        got = generate(18, (H, M, S), max_stops=max_stops, min_stint=3, caps=caps)
        labels = [got.strategy(i).label for i in range(len(got))]
        assert len(labels) == len(set(labels))  # no duplicates
        assert set(labels) == _brute_force(18, (H, M, S), max_stops, 3, caps)

    def test_every_plan_obeys_the_rules(self) -> None:
        caps = {H: 40, M: 30, S: 18}
        plans = generate(57, (H, M, S), max_stops=3, min_stint=5, caps=caps)
        assert len(plans) > 10_000
        assert (plans.lengths.sum(axis=1) == 57).all()
        for i in np.random.default_rng(0).choice(len(plans), 500, replace=False):
            assert plans.strategy(int(i)).problems(57, 5, caps) == []

    def test_compound_whose_cap_is_below_the_minimum_is_never_used(self) -> None:
        plans = generate(40, (H, M, S), max_stops=2, min_stint=5, caps={H: 30, M: 30, S: 4})
        assert "SOFT" not in {c for i in range(len(plans)) for c in plans.strategy(i).compounds}

    def test_impossible_race_gives_an_empty_set(self) -> None:
        plans = generate(80, (H, M), max_stops=1, min_stint=5, caps={H: 20, M: 20})
        assert len(plans) == 0
        assert plans.seq.shape == (0, MAX_STINTS)

    @pytest.mark.parametrize("max_stops", [0, 4])
    def test_max_stops_range(self, max_stops: int) -> None:
        with pytest.raises(StrategyError):
            generate(50, (H, M), max_stops=max_stops, min_stint=5, caps={H: 40, M: 40})


class TestStrategySet:
    def test_pack_and_unpack(self) -> None:
        plans = [
            Strategy((M, H), (20,)),
            Strategy((S, M, H), (10, 30)),
            Strategy((S, M, S, H), (8, 20, 33)),
        ]
        packed = StrategySet.from_strategies(plans, (H, M, S), 50)
        assert len(packed) == 3
        assert packed.n_stops.tolist() == [1, 2, 3]
        assert packed.pit_laps.tolist() == [[20, 0, 0], [10, 30, 0], [8, 20, 33]]
        assert packed.family_keys() == ["M-H", "S-M-H", "S-M-S-H"]
        assert [packed.strategy(i) for i in range(3)] == plans
        sub = packed.subset([2, 0])
        assert [sub.strategy(i) for i in range(2)] == [plans[2], plans[0]]

    def test_unknown_compound_rejected(self) -> None:
        with pytest.raises(StrategyError, match="modelled"):
            StrategySet.from_strategies([Strategy((S, H), (20,))], (H, M), 50)

    def test_stop_past_the_flag_rejected(self) -> None:
        with pytest.raises(StrategyError, match="stint of"):
            StrategySet.from_strategies([Strategy((M, H), (50,))], (H, M), 50)

    def test_shapes_must_match(self) -> None:
        with pytest.raises(StrategyError):
            StrategySet((H, M), np.zeros((2, 4), dtype=np.int64), np.zeros((3, 4), dtype=np.int64))


def test_more_than_three_stops_rejected() -> None:
    with pytest.raises(StrategyError, match="at most 3 stops"):
        Strategy.parse("H-8-M-16-H-30-M-40-H")
