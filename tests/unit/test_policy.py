"""Reactive Safety Car policies: deployments, variants, realisation, window search."""

from __future__ import annotations

import numpy as np
import pytest

from tests.strategy_helpers import make_fit, make_race_model
from tyresim.models.safety_car import GREEN_STATE, SC_STATE, VSC_STATE
from tyresim.sim.engine import RaceDraws, simulate
from tyresim.sim.policy import (
    PolicyError,
    ScPolicy,
    deployment_laps,
    kinds_label,
    moved,
    next_deployment,
    policy_variants,
    realise,
    realise_from_triggers,
    trigger_laps,
)
from tyresim.sim.strategy import MAX_STOPS, Strategy

H, M, S = "HARD", "MEDIUM", "SOFT"
G, V, SC = GREEN_STATE, VSC_STATE, SC_STATE


def _state(*rows: list[int]) -> np.ndarray:
    return np.array(rows, dtype=np.int8)


def _race(n_laps: int = 30, caps: dict[str, int] | None = None, **kw: object) -> object:
    fit = make_fit(
        compounds=(H, M),
        intercept=90.0,
        gamma=-0.05,
        offsets={M: -0.5},
        betas={H: 0.05, M: 0.10},
        sigma=0.0,
    )
    return make_race_model(n_laps=n_laps, fit=fit, caps=caps or {H: 25, M: 25}, **kw)


def _draws(race: object, state: np.ndarray) -> RaceDraws:
    n = state.shape[0]
    return RaceDraws(
        draw_idx=np.zeros(n, dtype=np.int64),
        noise=np.zeros((n, race.n_laps)),
        state=state,
        pit_core=np.full((n, MAX_STOPS), race.pit.median_s),
        pit_slow=np.zeros((n, MAX_STOPS)),
        seed=0,
        sc_mode="model",
    )


class TestPolicyObject:
    def test_label_and_reacts(self) -> None:
        base = Strategy.parse("M-15-H")
        p = ScPolicy(base, (8, 14), frozenset({"SC", "VSC"}))
        assert p.reacts
        assert p.label == "M-15-H · box on first SC/VSC, laps 8-14"
        assert ScPolicy(base, (9, 9), frozenset({"SC"})).label.endswith("SC, lap 9")
        assert ScPolicy(base, None, frozenset({"SC"})).label == "M-15-H · no reaction"

    @pytest.mark.parametrize(
        ("window", "kinds"),
        [((5, 4), {"SC"}), ((0, 3), {"SC"}), ((3, 5), set()), ((3, 5), {"RED"})],
    )
    def test_rejects_bad_input(self, window: tuple[int, int], kinds: set[str]) -> None:
        with pytest.raises(PolicyError):
            ScPolicy(Strategy.parse("M-15-H"), window, frozenset(kinds))

    def test_kinds_label_order_is_fixed(self) -> None:
        assert kinds_label({"VSC", "SC"}) == "SC/VSC"


class TestDeployments:
    def test_sc_only_starts(self) -> None:
        st = _state([SC, SC, G, G, SC, G], [G, V, V, SC, SC, G])
        dep = deployment_laps(st, {"SC"})
        # lap 1 SC starts a deployment; VSC -> SC counts as an SC deployment
        assert dep.tolist() == [
            [True, False, False, False, True, False],
            [False, False, False, True, False, False],
        ]

    def test_sc_or_vsc_is_one_neutralisation(self) -> None:
        st = _state([G, V, V, SC, SC, G, V])
        dep = deployment_laps(st, {"SC", "VSC"})
        assert dep.tolist() == [[False, True, False, False, False, False, True]]

    def test_vsc_only(self) -> None:
        st = _state([G, V, SC, V, G])
        assert deployment_laps(st, {"VSC"}).tolist() == [[False, True, False, True, False]]

    def test_next_deployment(self) -> None:
        dep = np.array([[False, True, False, False, True], [False] * 5])
        nxt = next_deployment(dep)
        assert nxt.shape == (2, 7)
        # columns: 0 (= col 1), laps 1..5, sentinel 6
        assert nxt[0].tolist() == [2, 2, 2, 5, 5, 5, 6]
        assert nxt[1].tolist() == [6] * 7


class TestVariants:
    def test_moved(self) -> None:
        base = Strategy.parse("M-10-H-20-M")
        assert moved(base, 7) == Strategy.parse("M-7-H-20-M")
        assert moved(base, 15) == Strategy.parse("M-10-H-15-M")
        assert moved(base, 20) is None  # already stopping on lap 20
        assert moved(base, 10) is None  # already stopping on lap 10
        assert moved(base, 25) is None  # no stop left

    def test_one_stop_variants_respect_cap_and_min_stint(self) -> None:
        # 30 laps, M-15-H, HARD capped at 20: the moved stop must leave <= 20 laps
        # on the HARD (t >= 10) and >= 5 on the MEDIUM (t >= 5) -> t in 10..14.
        base = Strategy.parse("M-15-H")
        vset, var = policy_variants(base, 30, min_stint=5, caps={H: 20, M: 25}, compounds=(H, M))
        legal = [t for t in range(31) if var[t] > 0]
        assert legal == [10, 11, 12, 13, 14]
        assert vset.strategy(0) == base
        for t in legal:
            assert vset.strategy(int(var[t])) == Strategy(base.compounds, (t,))

    def test_two_stop_moves_the_next_stop_only(self) -> None:
        base = Strategy.parse("M-10-H-20-M")
        _, var = policy_variants(base, 30, min_stint=5, caps={H: 25, M: 25}, compounds=(H, M))
        legal = [t for t in range(31) if var[t] > 0]
        # stop 1 can move to 5..9 (MEDIUM >= 5 laps); stop 2 to 15..19 (HARD >= 5 laps)
        assert legal == [5, 6, 7, 8, 9, 15, 16, 17, 18, 19]

    def test_illegal_base_never_reacts(self) -> None:
        base = Strategy.parse("M-3-H")  # first stint under the minimum
        vset, var = policy_variants(base, 30, min_stint=5, caps={H: 30, M: 30}, compounds=(H, M))
        assert len(vset) == 1
        assert not var.any()


class TestRealise:
    def test_picks_variant_of_first_usable_deployment(self) -> None:
        race = _race()
        base = Strategy.parse("M-15-H")
        _, var = policy_variants(base, 30, min_stint=5, caps=race.caps, compounds=race.compounds)
        st = np.zeros((4, 30), dtype=np.int8)
        st[0, 11:13] = SC  # SC laps 12-13 -> react on 12
        st[1, 2:4] = SC  # SC laps 3-4: too early (MEDIUM < 5 laps) -> ignored
        st[1, 13] = SC  # ... then SC lap 14 -> react on 14
        st[2, 11:13] = V  # VSC only: ignored by an SC-only policy
        # race 3: nothing
        draws = _draws(race, st)
        pol = ScPolicy(base, (5, 14), frozenset({"SC"}))
        got = realise(pol, draws, var)
        assert got.tolist() == [var[12], var[14], 0, 0]
        both = realise(ScPolicy(base, (5, 14), frozenset({"SC", "VSC"})), draws, var)
        assert both.tolist() == [var[12], var[14], var[12], 0]

    def test_window_bounds_and_no_reaction(self) -> None:
        race = _race()
        base = Strategy.parse("M-15-H")
        _, var = policy_variants(base, 30, min_stint=5, caps=race.caps, compounds=race.compounds)
        st = np.zeros((1, 30), dtype=np.int8)
        st[0, 12] = SC  # lap 13
        nxt = trigger_laps(st, {"SC"}, var)
        assert realise_from_triggers(nxt, (13, 13), var).tolist() == [var[13]]
        assert realise_from_triggers(nxt, (5, 12), var).tolist() == [0]
        assert realise_from_triggers(nxt, (14, 20), var).tolist() == [0]
        assert realise_from_triggers(nxt, None, var).tolist() == [0]

    def test_reaction_is_a_cheap_stop_in_the_engine(self) -> None:
        # The variant pits on the first SC lap, so the engine charges the SC share.
        race = _race(sc_mult=0.4)
        base = Strategy.parse("M-15-H")
        vset, var = policy_variants(base, 30, min_stint=5, caps=race.caps, compounds=race.compounds)
        st = np.zeros((1, 30), dtype=np.int8)
        st[0, 11:14] = SC  # laps 12-14
        times = simulate(race, vset, _draws(race, st))[:, 0]
        saving = times[0] - times[var[12]]
        # About 60 % of a 22 s stop saved, less the extra tyre wear of a
        # longer HARD stint and the shorter MEDIUM stint's offset change.
        assert 8.0 < saving < race.pit.median_s * 0.6
