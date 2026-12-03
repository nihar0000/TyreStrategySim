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
    evaluate_policies,
    kinds_label,
    moved,
    next_deployment,
    policy_variants,
    realise,
    realise_from_triggers,
    search_windows,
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
        assert p.label == "M-15-H + box on first SC/VSC, laps 8-14"
        assert ScPolicy(base, (9, 9), frozenset({"SC"})).label.endswith("SC, lap 9")
        assert ScPolicy(base, None, frozenset({"SC"})).label == "M-15-H, no reaction"
        assert p.rule == "box on first SC/VSC, laps 8-14"
        assert ScPolicy(base, None, frozenset({"SC"})).rule == "no reaction"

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

    def test_window_past_the_flag_never_reacts_without_a_trigger(self) -> None:
        # Even with a hand-built map that has a variant on the last lap, "no
        # trigger" (L + 1) must not count as a hit for a window ending past L.
        var = np.zeros(11, dtype=np.int64)
        var[10] = 3
        nxt = trigger_laps(np.zeros((2, 10), dtype=np.int8), {"SC"}, var)
        assert realise_from_triggers(nxt, (5, 11), var).tolist() == [0, 0]
        assert realise_from_triggers(nxt, (12, 15), var).tolist() == [0, 0]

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


class TestSearchWindows:
    def test_matches_brute_force(self) -> None:
        rng = np.random.default_rng(3)
        n_laps, n = 12, 200
        var = np.zeros(n_laps + 1, dtype=np.int64)
        legal = [3, 4, 5, 8, 9]
        for i, t in enumerate(legal, start=1):
            var[t] = i
        times = 100.0 + rng.normal(0, 1, size=(len(legal) + 1, n))
        times[1:] -= rng.uniform(-0.5, 2.0, size=(len(legal), 1))  # some variants faster
        st = np.where(rng.random((n, n_laps)) < 0.08, SC, G).astype(np.int8)
        nxt = trigger_laps(st, {"SC"}, var)
        got = search_windows(times, var, nxt)

        best, best_w = 0.0, None
        for a in legal:
            for b in [x for x in legal if x >= a]:
                idx = realise_from_triggers(nxt, (a, b), var)
                d = float((times[idx, np.arange(n)] - times[0]).mean())
                if d < best - 1e-12:
                    best, best_w = d, (a, b)
        assert got.window == best_w
        assert got.delta_s == pytest.approx(best)

    def test_no_window_when_reacting_never_helps(self) -> None:
        n_laps, n = 10, 50
        var = np.zeros(n_laps + 1, dtype=np.int64)
        var[4], var[5] = 1, 2
        times = np.full((3, n), 100.0)
        times[1:] += 1.0  # every reaction is slower
        st = np.full((n, n_laps), G, dtype=np.int8)
        st[:, 3] = SC
        got = search_windows(times, var, trigger_laps(st, {"SC"}, var))
        assert got.window is None
        assert got.delta_s == 0.0

    def test_no_legal_lap(self) -> None:
        var = np.zeros(11, dtype=np.int64)
        st = np.zeros((5, 10), dtype=np.int8)
        got = search_windows(np.ones((1, 5)), var, trigger_laps(st, {"SC"}, var))
        assert got.window is None


class TestEvaluatePolicies:
    BASES = ("M-15-H", "H-14-M")

    def _eval(self, race: object, bases: tuple[str, ...] = BASES, **kw: object) -> object:
        return evaluate_policies(
            race,
            [Strategy.parse(b) for b in bases],
            n_sims=kw.pop("n_sims", 2000),
            seed=kw.pop("seed", 7),
            min_stint=5,
            kinds_options=kw.pop("kinds_options", [{"SC"}, {"SC", "VSC"}]),
            **kw,
        )

    def test_cheap_safety_car_stops_pay(self) -> None:
        # Frequent Safety Cars and a stop under SC at 40 % of a 22 s stop.
        race = _race(sc_rate=0.04, vsc_rate=0.03, sc_mult=0.4, vsc_mult=0.6)
        res = self._eval(race)
        for row in res.rows:
            assert row.policy.reacts
            assert row.saving_mean > 0.5
            assert row.trigger_rate > 0.2
            assert row.saving_when_triggered > 2.0
            assert row.policy_mean == pytest.approx(row.fixed_mean - row.saving_mean)

    def test_no_safety_cars_means_no_reaction(self) -> None:
        race = _race(sc_rate=0.0, vsc_rate=0.0, p_lap1=0.0)
        for row in self._eval(race).rows:
            assert not row.policy.reacts
            assert row.saving_mean == 0.0
            assert row.trigger_rate == 0.0
            assert row.saving_when_triggered is None
            assert row.policy_mean == row.fixed_mean

    def test_full_price_stops_give_little(self) -> None:
        # With no discount under SC, reacting only moves the stop earlier.
        race = _race(sc_rate=0.04, vsc_rate=0.03, sc_mult=1.0, vsc_mult=1.0)
        for row in self._eval(race).rows:
            assert row.saving_mean < 0.3

    def test_rows_dont_depend_on_other_base_plans(self) -> None:
        race = _race(sc_rate=0.04, vsc_rate=0.03)
        alone = self._eval(race, ("M-15-H",)).rows[0]
        both = [r for r in self._eval(race).rows if r.policy.base.label == "M-15-H"][0]
        assert alone == both

    def test_reproducible_and_scored_on_other_draws(self) -> None:
        race = _race(sc_rate=0.04, vsc_rate=0.03)
        a, b = self._eval(race), self._eval(race)
        assert a == b
        assert a.scoring_seed == a.seed + 1

    def test_baseline_flag_duplicates_and_json(self) -> None:
        race = _race(sc_rate=0.04, vsc_rate=0.03)
        res = self._eval(race, ("M-15-H", "M-15-H", "H-14-M"), baseline=Strategy.parse("H-14-M"))
        assert len(res.rows) == 2
        assert {r.policy.base.label: r.is_baseline for r in res.rows} == {
            "M-15-H": False,
            "H-14-M": True,
        }
        import json

        d = json.loads(res.to_json())
        assert d["version"] == "policy-2"
        assert d["trigger_options"] == ["SC", "SC/VSC"]
        assert [p["plan"] for p in d["policies"]] == [r.policy.base.label for r in res.rows]

    @pytest.mark.parametrize(
        ("bases", "kw"),
        [((), {}), (("M-15-H",), {"n_sims": 1}), (("M-15-H",), {"kinds_options": []})],
    )
    def test_bad_input(self, bases: tuple[str, ...], kw: dict[str, object]) -> None:
        with pytest.raises(PolicyError):
            self._eval(_race(), bases, **kw)


class TestReport:
    def test_text_and_markdown(self) -> None:
        from tyresim.eval.policy_report import policy_markdown, policy_text

        race = _race(sc_rate=0.04, vsc_rate=0.03)
        res = evaluate_policies(
            race,
            [Strategy.parse("M-15-H"), Strategy.parse("H-14-M")],
            n_sims=500,
            seed=1,
            min_stint=5,
            kinds_options=[{"SC"}],
            baseline=Strategy.parse("H-14-M"),
        )
        text = policy_text(res, race)
        assert "30 laps, 500 simulated races, median car" in text
        assert "independent draws (seed 2)" in text
        assert "H-14-M (baseline)" in text
        assert "likely optimistic" in text
        assert any(line.startswith("Fastest") for line in text.splitlines())  # terminal verdict
        text.encode("ascii")  # prints on any console
        md = policy_markdown(res, race)
        assert md.startswith("# Safety Car reactions: 2024 R1")
        table = [line for line in md.splitlines() if line.startswith("|")]
        assert len(table) == 2 + len(res.rows)
        assert all(line.count("|") == table[0].count("|") for line in table)

    def test_no_reaction_row(self) -> None:
        from tyresim.eval.policy_report import policy_text

        race = _race()
        res = evaluate_policies(
            race,
            [Strategy.parse("M-15-H")],
            n_sims=50,
            seed=1,
            min_stint=5,
            kinds_options=[{"SC"}],
        )
        assert "no reaction" in policy_text(res, race)


class TestBasePlans:
    def test_best_rows_plus_baseline_once(self) -> None:
        from tyresim.sim.optimise import optimise
        from tyresim.sim.policy import base_plans

        race = _race(sc_rate=0.02, baseline=Strategy.parse("M-12-H"))
        opt = optimise(
            race,
            n_sims=200,
            seed=1,
            max_stops=2,
            min_stint=5,
            n_top=20,
            per_family=2,
            window_tolerance_s=1.0,
            table_rows=10,
        )
        bases, baseline = base_plans(opt, 2)
        assert bases[:2] == [r.strategy for r in opt.rows[:2]]
        assert baseline == Strategy.parse("M-12-H")
        assert bases.count(baseline) == 1
        assert len(bases) == (2 if baseline in bases[:2] else 3)


class TestSummaryLine:
    """Every branch of the verdict, on hand-set numbers, word for word."""

    @staticmethod
    def _rows() -> tuple[object, object, object]:
        from dataclasses import replace

        race = _race(sc_rate=0.04, vsc_rate=0.03)
        res = evaluate_policies(
            race,
            [Strategy.parse("M-15-H"), Strategy.parse("H-14-M")],
            n_sims=500,
            seed=1,
            min_stint=5,
            kinds_options=[{"SC"}],
        )
        a, b = (r for r in res.rows)
        base = {"saving_se": 0.1, "vs_best_fixed_se": 0.1}
        a = replace(a, **base)
        b = replace(b, **base)
        return res, a, b

    def test_fastest_plan_keeps_its_confirmed_rule(self) -> None:
        from dataclasses import replace

        from tyresim.eval.policy_report import summary_line

        res, a, b = self._rows()
        a = replace(
            a,
            fixed_mean=5000.0,
            policy_mean=4997.0,
            saving_mean=3.0,
            confirmed=True,
            vs_best_fixed_s=-3.0,
        )
        b = replace(b, fixed_mean=5001.0, policy_mean=5001.0, confirmed=None, vs_best_fixed_s=1.0)
        line = summary_line(replace(res, rows=(a, b)))
        assert line == (
            f"Fastest plan: {a.policy.base.label}; its rule ({a.policy.rule}) saves "
            "3.00 +/- 0.10 s on average."
        )

    def test_another_plan_with_a_rule_is_clearly_faster(self) -> None:
        from dataclasses import replace

        from tyresim.eval.policy_report import summary_line

        res, a, b = self._rows()
        a = replace(a, fixed_mean=5001.0, policy_mean=4998.0, confirmed=True, vs_best_fixed_s=-2.0)
        b = replace(b, fixed_mean=5000.0, policy_mean=5000.0, confirmed=None, vs_best_fixed_s=0.0)
        line = summary_line(replace(res, rows=(a, b)))
        assert line == (
            f"Fastest fixed plan: {b.policy.base.label}. With a reaction rule, "
            f"{a.policy.label} is faster by 2.00 +/- 0.10 s."
        )

    def test_rules_inside_the_noise_are_never_wins(self) -> None:
        from dataclasses import replace

        from tyresim.eval.policy_report import summary_line

        res, a, b = self._rows()
        # a's rule beats the fastest fixed plan by 0.15 s: less than 2 SE (0.2 s).
        a = replace(
            a, fixed_mean=5001.0, policy_mean=4999.85, confirmed=True, vs_best_fixed_s=-0.15
        )
        b = replace(
            b,
            fixed_mean=5000.0,
            policy_mean=5000.05,
            saving_mean=-0.05,
            confirmed=False,
            vs_best_fixed_s=0.05,
        )
        line = summary_line(replace(res, rows=(a, b)))
        assert line.startswith(
            f"Fastest fixed plan: {b.policy.base.label}; no reaction rule is clearly faster"
        )
        assert "is not confirmed: saves -0.05 +/- 0.10 s" in line

    def test_fastest_plan_without_a_rule_says_why(self) -> None:
        from dataclasses import replace

        from tyresim.eval.policy_report import summary_line
        from tyresim.sim.policy import ScPolicy

        res, a, b = self._rows()
        a = replace(
            a,
            policy=ScPolicy(a.policy.base, None, frozenset({"SC"})),
            fixed_mean=5000.0,
            policy_mean=5000.0,
            confirmed=None,
            no_reaction_reason="no earlier stop keeps the stints legal",
            vs_best_fixed_s=0.0,
        )
        b = replace(b, fixed_mean=5002.0, policy_mean=5002.0, confirmed=None, vs_best_fixed_s=2.0)
        line = summary_line(replace(res, rows=(a, b)))
        assert line == (
            f"Fastest fixed plan: {a.policy.base.label}; no reaction rule is clearly faster "
            "(no reaction: no earlier stop keeps the stints legal)."
        )
        assert summary_line(replace(res, rows=())) == "No plans evaluated."


class TestChoicesAndReasons:
    def test_vsc_only_race_picks_the_vsc_trigger(self) -> None:
        race = _race(sc_rate=0.0, p_lap1=0.0, vsc_rate=0.05, vsc_mult=0.3)
        res = evaluate_policies(
            race,
            [Strategy.parse("M-15-H")],
            n_sims=2000,
            seed=3,
            min_stint=5,
            kinds_options=[{"SC"}, {"SC", "VSC"}],
        )
        (row,) = res.rows
        assert row.policy.reacts
        assert row.policy.kinds == frozenset({"SC", "VSC"})

    def test_cheap_sc_and_full_price_vsc_picks_sc_only(self) -> None:
        # Reacting to a VSC buys nothing (full-price stop) and uses up the one
        # reaction: the SC-only trigger must win.
        race = _race(sc_rate=0.03, vsc_rate=0.08, sc_mult=0.3, vsc_mult=1.0)
        res = evaluate_policies(
            race,
            [Strategy.parse("M-15-H")],
            n_sims=3000,
            seed=5,
            min_stint=5,
            kinds_options=[{"SC", "VSC"}, {"SC"}],
        )
        (row,) = res.rows
        assert row.policy.kinds == frozenset({"SC"})

    def test_deterministic_race_window_stops_where_the_plan_already_gets_the_sc(self) -> None:
        # No noise, an SC stop at 40 % and every Safety Car 4 laps long. M-15-H
        # may react on laps 5..14, but an SC that starts on lap 12-14 is still
        # out on lap 15, when the fixed plan stops anyway: it already gets the
        # cheap stop, and reacting only lengthens the hard stint. So the best
        # window ends on lap 15 - 4 = 11.
        race = _race(sc_rate=0.04, vsc_rate=0.0, sc_mult=0.4, sc_durations=(4,))
        res = evaluate_policies(
            race,
            [Strategy.parse("M-15-H")],
            n_sims=2000,
            seed=9,
            min_stint=5,
            kinds_options=[{"SC"}],
        )
        (row,) = res.rows
        assert row.policy.window is not None
        assert row.policy.window[0] >= 5
        assert row.policy.window[1] == 11
        assert row.confirmed is True
        assert row.saving_se > 0

    def test_rows_are_sorted_by_policy_mean(self) -> None:
        race = _race(sc_rate=0.04, vsc_rate=0.03)
        res = evaluate_policies(
            race,
            [Strategy.parse(x) for x in ("H-14-M", "M-15-H", "M-10-H")],
            n_sims=1000,
            seed=2,
            min_stint=5,
            kinds_options=[{"SC"}],
        )
        means = [r.policy_mean for r in res.rows]
        assert means == sorted(means)
        fastest_fixed = min(r.fixed_mean for r in res.rows)
        for r in res.rows:
            assert r.vs_best_fixed_s == pytest.approx(r.policy_mean - fastest_fixed)

    def test_min_gain_drops_noise_level_rules(self) -> None:
        race = _race(sc_rate=0.04, vsc_rate=0.03, sc_mult=0.95, vsc_mult=0.95)
        kw = {"n_sims": 1000, "seed": 4, "min_stint": 5, "kinds_options": [{"SC"}, {"SC", "VSC"}]}
        loose = evaluate_policies(race, [Strategy.parse("M-15-H")], min_gain_s=0.0, **kw).rows[0]
        strict = evaluate_policies(race, [Strategy.parse("M-15-H")], min_gain_s=5.0, **kw).rows[0]
        assert not strict.policy.reacts
        assert strict.no_reaction_reason == "no window saved at least 5 s on average"
        if loose.policy.reacts:
            assert -5.0 < loose.selection_delta_s < 0.0

    def test_no_reaction_reasons(self) -> None:
        from tyresim.sim.policy import no_reaction_reason

        caps = {H: 20, M: 25}
        kw = {"min_stint": 5, "caps": caps, "min_gain_s": 0.1}
        broken = no_reaction_reason(
            Strategy.parse("M-3-H"), 30, n_variants=1, any_trigger=True, **kw
        )
        assert broken.startswith("the plan itself breaks the stint rules (MEDIUM stint of 3")
        stuck = no_reaction_reason(
            Strategy.parse("M-10-H"), 30, n_variants=1, any_trigger=True, **kw
        )  # HARD already at its cap of 20
        assert stuck == "no earlier stop keeps the stints legal (HARD stint of 21 laps (> cap 20))"
        quiet = no_reaction_reason(
            Strategy.parse("M-15-H"), 30, n_variants=5, any_trigger=False, **kw
        )
        assert quiet.startswith("no Safety Car fell where this plan could react")
        assert (
            no_reaction_reason(Strategy.parse("M-15-H"), 30, n_variants=5, any_trigger=True, **kw)
            == "no window saved at least 0.1 s on average"
        )

    def test_reasons_reach_the_rows(self) -> None:
        race = _race(sc_rate=0.0, vsc_rate=0.0, p_lap1=0.0)
        res = evaluate_policies(
            race,
            [Strategy.parse("M-15-H")],
            n_sims=200,
            seed=1,
            min_stint=5,
            kinds_options=[{"SC"}],
        )
        assert res.rows[0].no_reaction_reason.startswith("no Safety Car fell")

    def test_bad_thresholds(self) -> None:
        with pytest.raises(PolicyError):
            evaluate_policies(
                _race(),
                [Strategy.parse("M-15-H")],
                n_sims=50,
                seed=1,
                min_stint=5,
                kinds_options=[{"SC"}],
                min_gain_s=-1.0,
            )
        with pytest.raises(PolicyError):
            evaluate_policies(
                _race(),
                [Strategy.parse("M-15-H")],
                n_sims=50,
                seed=1,
                min_stint=5,
                kinds_options=[{"SC"}],
                confirm_z=0.0,
            )

    def test_a_bigger_pit_loss_makes_reacting_worth_more(self) -> None:
        # The app's pit-loss override must reach the policy evaluation: with
        # dearer stops, the Safety Car discount (and the saving) grows.
        from tyresim.app_data import with_overrides

        race = _race(sc_rate=0.04, vsc_rate=0.0, sc_mult=0.4)
        kw = {"n_sims": 1000, "seed": 6, "min_stint": 5, "kinds_options": [{"SC"}]}
        cheap = evaluate_policies(
            with_overrides(race, pit_loss_s=12.0), [Strategy.parse("M-15-H")], **kw
        )
        dear = evaluate_policies(
            with_overrides(race, pit_loss_s=35.0), [Strategy.parse("M-15-H")], **kw
        )
        assert dear.rows[0].saving_when_triggered > cheap.rows[0].saving_when_triggered + 5.0
