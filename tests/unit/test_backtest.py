"""Strategy backtest: real plans, regret on common draws, windows, agreement, season runs."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest
import structlog

from tests.strategy_helpers import make_facts, make_race_model
from tyresim.config import Settings
from tyresim.eval.backtest import (
    BacktestError,
    Regret,
    backtest_json,
    backtest_race,
    in_window,
    real_plan,
    summarise,
)
from tyresim.features.race_facts import RealStint, RealStrategy, ScEvent
from tyresim.sim.optimise import PitWindow
from tyresim.sim.strategy import Strategy

H, M, S = "HARD", "MEDIUM", "SOFT"
LOG = structlog.get_logger("test")
CFG = Settings(n_sims=200, backtest_top_n=3)


def _real(
    driver: int,
    seq: tuple[str | None, ...],
    pits: tuple[int, ...],
    *,
    n_laps: int = 57,
    position: int | None = 1,
    finisher: bool = True,
    used: bool = False,
) -> RealStrategy:
    bounds = [0, *pits, n_laps]
    stints = tuple(
        RealStint(c, bounds[i] + 1, bounds[i + 1], 3 if used and i == 0 else 0)
        for i, c in enumerate(seq)
    )
    return RealStrategy(
        driver, stints, n_laps if finisher else 20, finisher, (True,) * len(pits), position
    )


class TestRealPlan:
    race = make_race_model()

    def test_scorable_plan(self) -> None:
        p = real_plan(_real(1, (M, H), (20,)), self.race)
        assert p.strategy == Strategy((M, H), (20,))
        assert (p.family, p.n_stops, p.reason) == ("M-H", 1, "")

    @pytest.mark.parametrize(
        ("strategy", "reason"),
        [
            (_real(1, (M, H), (20,), finisher=False), "completed 20 of 57"),
            (_real(1, ("INTERMEDIATE", H), (20,)), "wet or unknown"),
            (_real(1, (None, H), (20,)), "wet or unknown"),
            (_real(1, (H,), ()), "one dry compound"),
            (_real(1, (M, H, M, H, M), (10, 20, 30, 40)), "4 stops"),
            (_real(1, (M, H), (57,)), "stop on lap 57"),
        ],
    )
    def test_unscorable_plans_say_why(self, strategy: RealStrategy, reason: str) -> None:
        p = real_plan(strategy, self.race)
        assert p.strategy is None
        assert reason in p.reason

    def test_unmodelled_compound(self) -> None:
        race = replace(self.race, lap=replace(self.race.lap, compounds=(H, M)))
        assert "SOFT" in real_plan(_real(1, (S, H), (15,)), race).reason

    def test_used_set_is_scored_but_marked(self) -> None:
        p = real_plan(_real(1, (S, H), (15,), used=True), self.race)
        assert p.strategy is not None and p.used_sets


class TestInWindow:
    windows = (PitWindow("M-H", 1, 18, 24),)

    def test_inside_and_outside(self) -> None:
        assert in_window(Strategy((M, H), (18,)), self.windows) is True
        assert in_window(Strategy((M, H), (24,)), self.windows) is True
        assert in_window(Strategy((M, H), (25,)), self.windows) is False

    def test_other_stop_count_is_not_judged(self) -> None:
        assert in_window(Strategy((M, H, M), (18, 40)), self.windows) is None

    def test_two_stops_each_in_its_own_window(self) -> None:
        w = (PitWindow("M-H-M", 1, 15, 20), PitWindow("M-H-M", 2, 35, 40))
        assert in_window(Strategy((M, H, M), (16, 38)), w) is True
        assert in_window(Strategy((M, H, M), (16, 41)), w) is False


def test_regret_of_paired_differences() -> None:
    r = Regret.of(np.array([1.0, 2.0, 3.0, 4.0, 5.0]))
    assert r.mean == 3.0
    assert (r.p10, r.p90) == pytest.approx((1.4, 4.6))


# One scorable plan, for tests that only need the recommendation (it doesn't
# depend on the top finishers; a race with nothing to score is skipped).
PROBE = (_real(99, ("MEDIUM", "HARD"), (25,), position=1),)


class TestBacktestRace:
    def _facts(self, strategies: tuple[RealStrategy, ...], events=()) -> object:  # type: ignore[no-untyped-def]
        f = make_facts(n_laps=57, strategies=strategies, events=events)
        return replace(f, has_results=True)

    def test_race_with_no_scorable_plan_is_skipped_not_counted(self) -> None:
        race = make_race_model()
        wet = (_real(1, ("WET", H), (5,), position=1),)
        with pytest.raises(BacktestError, match="no top-finisher plan can be scored"):
            backtest_race(race, self._facts(wet), CFG, n_sims=200, seed=1)
        with pytest.raises(BacktestError, match="no classified cars"):
            backtest_race(race, self._facts(()), CFG, n_sims=200, seed=1)

    def test_race_model_and_facts_must_be_the_same_race(self) -> None:
        race = replace(make_race_model(), round=2)
        with pytest.raises(BacktestError, match="race facts are"):
            backtest_race(race, self._facts(PROBE), CFG, n_sims=200, seed=1)

    def test_red_flag_is_flagged_and_replayed_as_a_safety_car(self) -> None:
        race = make_race_model()
        out = backtest_race(
            race, self._facts(PROBE, events=(("RED", 30, 32),)), CFG, n_sims=200, seed=1
        )
        assert "red_flag: free tyre change not modelled" in out.flags
        assert out.sc_events == (("RED", 30, 32),)

    def test_results_notes_reach_the_race_flags(self) -> None:
        race = make_race_model()
        facts = replace(
            self._facts(PROBE), notes=("results_missing_cars: [44] have no official result",)
        )
        out = backtest_race(race, facts, CFG, n_sims=200, seed=1)
        assert "results_missing_cars: [44] have no official result" in out.flags

    def test_recommendation_has_zero_regret_against_itself(self) -> None:
        race = make_race_model()
        first = backtest_race(race, self._facts(PROBE), CFG, n_sims=200, seed=1)
        rec = first.recommended
        again = self._facts((_real(1, rec.compounds, rec.pit_laps, position=1),))
        out = backtest_race(race, again, CFG, n_sims=200, seed=1)
        assert out.recommended == rec
        (scored,) = out.scored
        for mode in ("model", "replay"):
            assert scored.regret[mode].mean == 0.0
            assert scored.regret[mode].p10 == scored.regret[mode].p90 == 0.0
        assert scored.window_hit is True

    def test_a_much_slower_plan_has_positive_regret(self) -> None:
        race = make_race_model()
        # Three stops on the hard: far slower than the optimum in this race.
        slow = _real(7, (H, M, H, M), (10, 20, 30), position=2)
        out = backtest_race(race, self._facts((slow,)), CFG, n_sims=200, seed=1)
        assert out.scored[0].regret["model"].mean > 10.0
        assert out.median_regret("model") == out.scored[0].regret["model"].mean
        assert out.stop_agreement is False

    def test_unscorable_finishers_are_kept_with_reasons(self) -> None:
        race = make_race_model()
        top = (_real(1, (M, H), (25,), position=1), _real(2, ("WET", H), (5,), position=2))
        out = backtest_race(race, self._facts(top), CFG, n_sims=200, seed=1)
        assert len(out.scored) == 1
        assert out.unscored[0].driver == 2 and "wet" in out.unscored[0].reason
        assert "top_finishers_short:2/3" in out.flags

    def test_replay_gives_the_real_safety_car_cheap_stop(self) -> None:
        # A real Safety Car on laps 20-23: a car that stopped on lap 21 gets a
        # cheap stop in replay but not under the (zero-risk) hazard model.
        race = make_race_model(sc_rate=0.0, p_lap1=0.0)
        race = replace(race, sc_events=(ScEvent("SC", 20, 23),))
        plan = _real(1, (M, H), (21,), position=1)
        out = backtest_race(
            race, self._facts((plan,), events=(("SC", 20, 23),)), CFG, n_sims=200, seed=1
        )
        r = out.scored[0].regret
        assert r["replay"].mean < r["model"].mean

    def test_no_classification_refused(self) -> None:
        with pytest.raises(BacktestError, match="classification"):
            backtest_race(make_race_model(), make_facts(n_laps=57), CFG, n_sims=200, seed=1)

    def test_deterministic(self) -> None:
        race = make_race_model(sc_rate=0.02, vsc_rate=0.02)
        facts = self._facts((_real(1, (M, H), (25,)), _real(2, (S, M), (15,), position=2)))
        a = backtest_race(race, facts, CFG, n_sims=200, seed=3).to_dict()
        b = backtest_race(race, facts, CFG, n_sims=200, seed=3).to_dict()
        assert backtest_json(a) == backtest_json(b)


def test_summary_counts_from_race_rows() -> None:
    race = make_race_model()
    facts = replace(
        make_facts(n_laps=57, strategies=(_real(1, (H, M, H, M), (10, 20, 30)),)), has_results=True
    )
    out = backtest_race(race, facts, CFG, n_sims=200, seed=1)
    summary = summarise([out, out], tolerance_s=5.0)
    assert summary["n_races"] == 2
    assert summary["regret_model"]["races"] == 2
    assert summary["regret_model"]["within_tolerance"]["hits"] == 0
    assert summary["stop_agreement"] == {"hits": 0, "judged": 2, "rate": 0.0}
    assert summary["window_hit_drivers"]["judged"] == 0


def test_summary_aggregates_median_mean_and_boundary() -> None:
    # Per-race medians -1, 2, 5 and 10 s: season median 3.5, mean 4.0, and
    # 3 of 4 within 5 s (5.0 sits on the boundary and counts).
    from tyresim.eval.backtest import ScoredPlan

    race = make_race_model()
    base = backtest_race(race, _with_results(PROBE), CFG, n_sims=200, seed=1)
    plan = base.scored[0].plan

    def with_regret(m: float) -> object:
        r = Regret(m, m, m)
        return replace(base, scored=(ScoredPlan(plan, {"model": r, "replay": r}, None),))

    rows = [with_regret(m) for m in (-1.0, 2.0, 5.0, 10.0)]
    s = summarise(rows, tolerance_s=5.0)  # type: ignore[arg-type]
    assert s["n_races"] == 4
    assert s["regret_model"]["races"] == 4
    assert s["regret_model"]["median_s"] == 3.5
    assert s["regret_model"]["mean_s"] == 4.0
    assert s["regret_model"]["within_tolerance"] == {"hits": 3, "judged": 4, "rate": 0.75}


def test_misspelt_variant_switch_is_caught(monkeypatch) -> None:  # type: ignore[no-untyped-def]
    # QA: Settings ignores unknown keys, so a typo would make both variants identical.
    from types import MappingProxyType

    from tyresim.eval import backtest as bt

    with pytest.raises(TypeError):
        bt.VARIANTS["fix_on"]["sim_pool_offsets"] = False  # type: ignore[index]
    monkeypatch.setattr(
        bt, "VARIANTS", MappingProxyType({"fix_on": MappingProxyType({"sim_pool_offset": True})})
    )
    with pytest.raises(RuntimeError, match="sim_pool_offset"):
        bt._check_variant_keys()


def test_regret_refuses_non_finite_or_empty_draws() -> None:
    with pytest.raises(BacktestError, match="finite"):
        Regret.of(np.array([1.0, np.nan]))
    with pytest.raises(BacktestError, match="at least one"):
        Regret.of(np.array([]))


# ---------------------------------------------------------------------------
# QA additions: CRN pairing with the optimiser, replay-only differences,
# season orchestration and the CLI's write rules.
# ---------------------------------------------------------------------------


def _with_results(strategies: tuple[RealStrategy, ...], events=(), **kw):  # type: ignore[no-untyped-def]
    return replace(
        make_facts(n_laps=57, strategies=strategies, events=events, **kw), has_results=True
    )


class TestPairing:
    def test_regret_is_scored_on_draws_independent_of_the_choice(self) -> None:
        # The recommendation was chosen on the optimiser's draws (seed); regret
        # is scored on seed + SCORING_SEED_OFFSET, so it equals a fresh paired
        # simulation on those draws, not the optimiser's own mean gap (no
        # winner's curse).
        from tyresim.eval.backtest import SCORING_SEED_OFFSET
        from tyresim.sim.engine import draw_race, simulate
        from tyresim.sim.strategy import StrategySet

        race = make_race_model(sc_rate=0.02, vsc_rate=0.02, pit_sigma=1.0)
        first = backtest_race(race, _with_results(PROBE), CFG, n_sims=300, seed=5)
        rec, other = first.recommended, first.optimise.rows[1].strategy
        out = backtest_race(
            race,
            _with_results((_real(1, other.compounds, other.pit_laps),)),
            CFG,
            n_sims=300,
            seed=5,
        )
        pset = StrategySet.from_strategies([rec, other], race.compounds, race.n_laps)
        t = simulate(race, pset, draw_race(race, 300, 5 + SCORING_SEED_OFFSET, "model"))
        assert out.scored[0].regret["model"].mean == pytest.approx(float((t[1] - t[0]).mean()))

    def test_only_the_timeline_differs_between_modes(self) -> None:
        # No hazard and no real events: model and replay are the same races, so
        # every regret must be identical (CRN across SC scoring modes).
        race = make_race_model(sc_rate=0.0, p_lap1=0.0, pit_sigma=1.5, p_slow=0.2)
        facts = _with_results((_real(1, (M, H), (25,)), _real(2, (S, M, H), (12, 35), position=2)))
        out = backtest_race(race, facts, CFG, n_sims=300, seed=2)
        assert len(out.scored) == 2
        for p in out.scored:
            assert p.regret["model"] == p.regret["replay"]

    def test_json_is_nan_free_and_round_trips(self) -> None:
        import json

        race = make_race_model(sc_rate=0.03, vsc_rate=0.03)
        facts = _with_results(
            (_real(1, (M, H), (25,)), _real(2, ("WET", H), (5,), position=2)),
            events=(("SC", 20, 23),),
        )
        text = backtest_json(backtest_race(race, facts, CFG, n_sims=200, seed=1).to_dict())
        data = json.loads(text)
        assert data["sc_events"] == [["SC", 20, 23]]
        assert data["top"][0]["regret"]["model"]["mean_s"] is not None
        assert data["unscored"][0]["reason"]


class TestSeason:
    """backtest_season: the both-variants rule, skip reasons and --rounds."""

    def _setup(self, tmp_path, monkeypatch, facts_by_round, fail=frozenset()):  # type: ignore[no-untyped-def]
        from tyresim.eval import backtest as bt
        from tyresim.sim.race import RaceModelError

        cfg = CFG.with_overrides(artifacts_dir=tmp_path / "artifacts")
        race_dir = cfg.artifacts_dir / "race" / "2024"
        race_dir.mkdir(parents=True)
        for rnd in facts_by_round:
            (race_dir / f"r{rnd:02d}.joblib").write_bytes(b"")
        calls: list[tuple[int, bool, bool]] = []

        def fake_load_artifact(path, kind, cls):  # type: ignore[no-untyped-def]
            return facts_by_round[int(path.stem[1:])], None

        def fake_load_race_model(season, circuit, vcfg):  # type: ignore[no-untyped-def]
            rnd = int(circuit)
            calls.append((rnd, vcfg.sim_pool_offsets, vcfg.sim_offset_order_guard))
            if (rnd, vcfg.sim_pool_offsets) in fail:
                raise RaceModelError(f"R{rnd} broken in this variant")
            return make_race_model(round_num=rnd)

        monkeypatch.setattr(bt, "load_artifact", fake_load_artifact)
        monkeypatch.setattr(bt, "load_race_model", fake_load_race_model)
        return cfg, calls

    @staticmethod
    def _facts(rnd: int, *, dry: bool = True, results: bool = True):  # type: ignore[no-untyped-def]
        f = make_facts(round_num=rnd, n_laps=57, strategies=(_real(1, (M, H), (25,)),), dry=dry)
        return replace(f, has_results=results)

    def test_race_kept_only_if_both_variants_ran(self, tmp_path, monkeypatch) -> None:  # type: ignore[no-untyped-def]
        from tyresim.eval.backtest import backtest_season

        facts = {
            1: self._facts(1),
            2: self._facts(2, dry=False),
            3: self._facts(3),
            4: self._facts(4, results=False),
        }
        # Round 3 builds with the fix on but not with it off.
        cfg, calls = self._setup(tmp_path, monkeypatch, facts, fail={(3, False)})
        out = backtest_season(2024, cfg, LOG, n_sims=50, seed=1)
        assert [r.round for r in out.races["fix_on"]] == [1]
        assert [r.round for r in out.races["fix_off"]] == [1]
        assert "wet" in out.skipped[2]
        assert out.skipped[3] == "fix_off: RaceModelError: R3 broken in this variant"
        assert "classification" in out.skipped[4]
        # Each variant really runs with its own switches.
        assert (1, True, True) in calls and (1, False, False) in calls
        payload = out.to_dict(cfg)
        assert payload["variants"]["fix_on"]["summary"]["n_races"] == 1
        assert payload["variants"]["fix_off"]["summary"]["n_races"] == 1

    def test_requested_rounds_without_facts_are_reported(self, tmp_path, monkeypatch) -> None:  # type: ignore[no-untyped-def]
        from tyresim.eval.backtest import backtest_season

        cfg, calls = self._setup(tmp_path, monkeypatch, {1: self._facts(1), 2: self._facts(2)})
        out = backtest_season(2024, cfg, LOG, rounds=[2, 9], n_sims=50, seed=1)
        assert [r.round for r in out.races["fix_on"]] == [2]
        assert out.skipped == {9: "no race facts for this round"}
        assert {c[0] for c in calls} == {2}

    def test_a_cause_shared_by_both_variants_says_so(self, tmp_path, monkeypatch) -> None:  # type: ignore[no-untyped-def]
        from tyresim.eval import backtest as bt
        from tyresim.sim.race import RaceModelError

        cfg, _ = self._setup(tmp_path, monkeypatch, {1: self._facts(1)})

        def no_pit(season, circuit, vcfg):  # type: ignore[no-untyped-def]
            raise RaceModelError("R1 has no pit-loss model")

        monkeypatch.setattr(bt, "load_race_model", no_pit)
        out = bt.backtest_season(2024, cfg, LOG, n_sims=50, seed=1)
        assert out.skipped[1] == "both variants: RaceModelError: R1 has no pit-loss model"

    def test_outdated_race_facts_say_to_refit_not_to_ingest(self, tmp_path, monkeypatch) -> None:  # type: ignore[no-untyped-def]
        from tyresim.eval.backtest import backtest_season

        old = replace(self._facts(1), version="race-facts-2")
        cfg, calls = self._setup(tmp_path, monkeypatch, {1: old, 2: self._facts(2)})
        out = backtest_season(2024, cfg, LOG, n_sims=50, seed=1)
        assert "race-facts-2" in out.skipped[1] and "--models race,pit" in out.skipped[1]
        assert [r.round for r in out.races["fix_off"]] == [2]

    def test_mismatched_fix_switches_fail_before_any_race(self, tmp_path, monkeypatch) -> None:  # type: ignore[no-untyped-def]
        from tyresim.eval.backtest import backtest_season

        cfg, calls = self._setup(tmp_path, monkeypatch, {1: self._facts(1)})
        mixed = cfg.with_overrides(sim_pool_offsets=True, sim_offset_order_guard=False)
        with pytest.raises(BacktestError, match="both on or both off"):
            backtest_season(2024, mixed, LOG, n_sims=50, seed=1)
        assert calls == []

    def test_no_race_facts_is_an_error(self, tmp_path) -> None:  # type: ignore[no-untyped-def]
        from tyresim.eval.backtest import backtest_season

        cfg = CFG.with_overrides(artifacts_dir=tmp_path / "artifacts")
        with pytest.raises(BacktestError, match="no race facts for 2024"):
            backtest_season(2024, cfg, LOG)


class TestBacktestCli:
    @staticmethod
    def _season(races: bool):  # type: ignore[no-untyped-def]
        from tyresim.eval.backtest import SeasonBacktest

        facts = _with_results((_real(1, (M, H), (25,)),))
        rows = (backtest_race(make_race_model(), facts, CFG, n_sims=50, seed=1),) if races else ()
        return SeasonBacktest(2024, 1, 50, {"fix_on": rows, "fix_off": rows}, {3: "wet race"})

    def _run(self, monkeypatch, argv, races=True):  # type: ignore[no-untyped-def]
        from typer.testing import CliRunner

        from tyresim.cli import app

        season = self._season(races)
        monkeypatch.setattr("tyresim.eval.backtest.backtest_season", lambda *a, **k: season)
        return CliRunner().invoke(app, ["backtest", "--season", "2024", *argv])

    def test_default_settings_write_the_json(self, tmp_path, monkeypatch) -> None:  # type: ignore[no-untyped-def]
        result = self._run(monkeypatch, [])
        assert result.exit_code == 0, result.output
        assert (tmp_path / "reports" / "backtest" / "2024" / "backtest.json").exists()
        assert "SKIPPED" in result.output

    def test_overrides_are_not_written_without_out(self, tmp_path, monkeypatch) -> None:  # type: ignore[no-untyped-def]
        result = self._run(monkeypatch, ["--seed", "7"])
        assert result.exit_code == 0, result.output
        assert "Not written" in result.output
        assert not (tmp_path / "reports").exists()

    def test_overrides_with_out_are_written(self, tmp_path, monkeypatch) -> None:  # type: ignore[no-untyped-def]
        result = self._run(monkeypatch, ["--rounds", "1", "--out", str(tmp_path / "x")])
        assert result.exit_code == 0, result.output
        assert (tmp_path / "x" / "backtest.json").exists()

    def test_empty_result_exits_1_and_writes_nothing(self, tmp_path, monkeypatch) -> None:  # type: ignore[no-untyped-def]
        result = self._run(monkeypatch, [], races=False)
        assert result.exit_code == 1
        assert not (tmp_path / "reports").exists()


class TestQaFixes:
    def test_agreement_needs_a_clear_majority(self) -> None:
        from tyresim.eval.backtest import agreement, share_of

        assert agreement(1, [1, 1, 2]) is True
        assert agreement(2, [1, 1, 2]) is False
        assert agreement(1, [1, 1, 2, 2]) is None  # tie: no clear majority
        assert agreement(1, []) is None
        assert share_of(1, [1, 1, 2, 2]) == 0.5

    def test_timing_is_judged_against_the_drivers_own_sequence(self) -> None:
        # A driver on another table sequence, stopping on that sequence's best
        # lap, is on time even though the recommendation is a different plan.
        race = make_race_model(pit_sigma=1.0)
        first = backtest_race(race, _with_results(PROBE), CFG, n_sims=200, seed=1)
        other = next(
            r.strategy for r in first.optimise.rows if r.strategy.family != first.recommended.family
        )
        out = backtest_race(
            race,
            _with_results((_real(1, other.compounds, other.pit_laps),)),
            CFG,
            n_sims=200,
            seed=1,
        )
        assert out.scored[0].window_hit is True

    def test_unconfirmed_stops_are_not_judged_for_timing(self) -> None:
        race = make_race_model()
        plan = replace(_real(1, (M, H), (25,)), confirmed=(False,))
        out = backtest_race(race, _with_results((plan,)), CFG, n_sims=200, seed=1)
        assert out.scored[0].window_hit is None
        assert out.counts()["n_unconfirmed"] == 1

    def test_biased_plans_are_counted_per_race_and_in_the_summary(self) -> None:
        race = make_race_model(caps={H: 57, M: 57, S: 20})
        top = (
            _real(1, (S, H), (15,), used=True),
            _real(2, (S, H), (30,), position=2),  # 30-lap soft stint > cap 20
            replace(_real(3, (M, H), (25,), position=3), laps_completed=56),  # lapped
        )
        out = backtest_race(race, _with_results(top), CFG, n_sims=200, seed=1)
        assert out.counts() == {
            "n_used_sets": 1,
            "n_unconfirmed": 0,
            "n_partial_distance": 1,
            "n_outside_search": 1,
        }
        row = out.to_dict()
        assert row["n_outside_search"] == 1
        assert any("cap 20" in p for t in row["top"] for p in t["problems"])
        assert summarise([out], 5.0)["biased_plans"]["n_used_sets"] == 1


class TestQaRound2:
    """Re-verification: baseline window by family, tie counters."""

    def test_baseline_is_judged_against_its_own_sequence_window(self) -> None:
        race = make_race_model(pit_sigma=1.0)
        first = backtest_race(race, _with_results(PROBE), CFG, n_sims=200, seed=1)
        other = next(
            r.strategy for r in first.optimise.rows if r.strategy.family != first.recommended.family
        )
        out = backtest_race(
            replace(race, baseline=other), _with_results(PROBE), CFG, n_sims=200, seed=1
        )
        assert out.baseline == other
        assert out.baseline_in_window is True
        # Against the recommendation's window it would not even be judged or would miss.
        assert in_window(other, out.windows) is not True

    def test_tied_races_are_counted_not_judged(self) -> None:
        race = make_race_model()
        first = backtest_race(race, _with_results(PROBE), CFG, n_sims=200, seed=1)
        rec = first.recommended
        one_stop = _real(1, rec.compounds, rec.pit_laps)
        two_stop = _real(2, (H, M, H), (15, 35), position=2)
        if rec.n_stops == 2:
            two_stop = _real(2, (M, H), (25,), position=2)
        out = backtest_race(race, _with_results((one_stop, two_stop)), CFG, n_sims=200, seed=1)
        assert out.stop_agreement is None and out.sequence_agreement is None
        summary = summarise([out], 5.0)
        assert summary["stop_ties"] == 1 and summary["sequence_ties"] == 1
        assert summary["stop_agreement"]["judged"] == 0
        row = out.to_dict()
        assert row["stop_share"] == 0.5 and row["sequence_share"] == 0.5
