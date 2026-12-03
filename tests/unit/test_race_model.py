"""Race model: lap parameters per car, pooled slopes, pit parameters, loading artifacts."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from tests.strategy_helpers import make_facts, make_fit
from tyresim.config import Settings
from tyresim.features.race_facts import Baseline
from tyresim.models.pit_loss import GREEN, PitLossModel, StopCounts, StopSample
from tyresim.models.pooling import PooledCompound, RaceSlope
from tyresim.models.registry import ArtifactMeta, load_meta, save_artifact
from tyresim.models.season import (
    KIND_RACE,
    KIND_SEASON,
    SEASON_DEG_VERSION,
    SeasonDeg,
    race_artifact_path,
    season_artifact_path,
)
from tyresim.models.season_strategy import (
    KIND_PIT_LOSS,
    KIND_RACE_FACTS,
    combined_hash,
    pit_loss_path,
    race_facts_path,
)
from tyresim.sim.race import (
    RaceModelError,
    build_race_model,
    find_round,
    lap_model,
    load_race_model,
    pit_params,
)
from tyresim.sim.strategy import Strategy

H, M, S = "HARD", "MEDIUM", "SOFT"


def _pit(
    round_num: int = 1, n_green: int = 8, green: float = 22.0, season: int = 2024
) -> PitLossModel:
    samples = tuple(StopSample(i, 20, GREEN, green + 0.1 * i, M, H, 21.0) for i in range(n_green))
    return PitLossModel(
        season, round_num, "Synthetic Grand Prix", samples, StopCounts(), min_green_stops=5
    )


class TestLapModel:
    def test_median_car_and_shapes(self) -> None:
        fit = make_fit(
            compounds=(H, M, S),
            drivers=(1, 2, 3, 4, 5, 6),
            intercept=90.0,
            driver_effects={2: 0.5, 3: -0.3, 4: 1.0, 5: 0.2, 6: 0.0},
            warmups={M: 0.5},
            cliffs={S: (10.0, 0.05)},
            n_draws=4,
        )
        lap, source = lap_model(fit)
        assert lap.n_draws == 4
        assert lap.base == pytest.approx([90.0 + 0.1] * 4)  # median of 0, .5, -.3, 1, .2, 0
        assert (lap.offset[:, 0] == 0).all()  # HARD is the reference compound
        assert (lap.warmup[:, [0, 2]] == 0).all() and (lap.warmup[:, 1] == 0.5).all()
        assert lap.cliff_age[0] == np.inf and lap.cliff_age[2] == 10.0
        assert lap.sigma == fit.sigma_pooled
        assert "no season artifact" in source

    def test_a_chosen_car(self) -> None:
        fit = make_fit(drivers=(1, 4, 16), driver_effects={4: 0.8, 16: -0.2})
        lap, _ = lap_model(fit, driver=4)
        assert lap.base == pytest.approx(90.0 + 0.8)
        assert lap_model(fit, driver=1)[0].base == pytest.approx(90.0)
        with pytest.raises(RaceModelError, match="car 99"):
            lap_model(fit, driver=99)

    def test_mean_model(self) -> None:
        lap, _ = lap_model(make_fit(draw_sd=0.01, n_draws=50))
        mean = lap.mean()
        assert mean.n_draws == 1
        assert mean.beta[0] == pytest.approx(lap.beta.mean(axis=0))


class TestPooling:
    def _season(self, pooled: bool) -> SeasonDeg:
        slope = RaceSlope(1, M, beta=0.06, se=0.01, weight=0.5, pooled=0.05, pooled_se=0.007)
        pc = PooledCompound(2024, 3, season_mean=0.04, tau2=0.0001, pooled=pooled, races=(slope,))
        return SeasonDeg(2024, (1,), -0.05, {3: pc})

    def test_slope_draws_move_to_the_pooled_value(self) -> None:
        fit = make_fit(
            compounds=(H, M), betas={M: 0.06}, draw_sd=0.01, n_draws=200, c_numbers={H: 2, M: 3}
        )
        raw, _ = lap_model(fit)
        pooled, source = lap_model(fit, season_deg=self._season(True))
        assert pooled.beta[:, 1].mean() == pytest.approx(0.05)
        assert pooled.beta[:, 1].std() == pytest.approx(raw.beta[:, 1].std() * 0.7, rel=1e-6)
        assert np.array_equal(pooled.beta[:, 0], raw.beta[:, 0])  # no C2 entry: unchanged
        assert "MEDIUM (w=0.50)" in source

    def test_unpooled_c_number_is_left_alone(self) -> None:
        fit = make_fit(compounds=(H, M), c_numbers={H: 2, M: 3}, draw_sd=0.01)
        raw, _ = lap_model(fit)
        same, source = lap_model(fit, season_deg=self._season(False))
        assert np.array_equal(same.beta, raw.beta)
        assert "nothing to pool" in source


class TestPitParams:
    def test_core_from_the_race_tail_from_the_others(self) -> None:
        target = _pit(1, green=22.0)
        others = [_pit(r, green=20.0) for r in (2, 3)]
        p = pit_params(target, [target, *others], Settings(pit_tail_min_slow_stops=50))
        assert p.median_s == pytest.approx(target.green_median)
        assert p.median_se_s == pytest.approx(target.green_median_se)
        assert p.sigma_s == pytest.approx(target.green_sigma)
        assert p.sources["core"] == "this race (8 green stops)"
        assert p.sources["tail"].startswith("config")
        assert p.multiplier["SC"] == Settings().sc_pit_loss_multiplier

    def test_target_race_never_shapes_its_own_tail_or_multipliers(self) -> None:
        """The target has many slow stops and cheap SC / VSC stops; removing it
        from the season list must change nothing but provenance-free numbers."""
        slow = tuple(StopSample(100 + i, 30, GREEN, 22.0 + 9.0 + i, M, H, None) for i in range(8))
        cheap = tuple(
            StopSample(200 + i, 40, k, 3.0, M, H, None) for i in range(8) for k in ("SC", "VSC")
        )
        base = _pit(1, n_green=10, green=22.0)
        target = replace(base, samples=base.samples + slow + cheap)
        others = [
            replace(
                _pit(r, n_green=12, green=20.0),
                samples=_pit(r, n_green=12, green=20.0).samples
                + (StopSample(300, 10, GREEN, 26.0, M, H, None),)
                + tuple(
                    StopSample(400 + i, 12, k, 10.0, M, H, None)
                    for i in range(3)
                    for k in ("SC", "VSC")
                ),
            )
            for r in (2, 3)
        ]
        cfg = Settings(
            sc_pit_loss_from_data=True, pit_tail_min_slow_stops=1, pit_neutral_min_stops=2
        )
        with_target = pit_params(target, [target, *others], cfg)
        without = pit_params(target, others, cfg)
        assert with_target == without
        assert with_target.multiplier["SC"] == pytest.approx(
            10.0 / 20.6
        )  # others only: median of 20.0..21.1 and 26.0


def _build(**overrides: object) -> object:
    fit = overrides.pop("fit", make_fit(compounds=(H, M)))
    facts = overrides.pop(
        "facts",
        make_facts(
            baseline=Baseline((M, H), (25,), 10, 18),
            stint_caps={H: 45, M: 38, S: 22},
        ),
    )
    kw = {
        "fit": fit,
        "facts": facts,
        "history": [facts],
        "pit_model": _pit(),
        "season_pit": [_pit()],
        "season_deg": None,
        "cfg": Settings(),
    } | overrides
    return build_race_model(**kw)


class TestBuild:
    def test_replay_events_come_from_the_race_facts(self) -> None:
        # Without this plumbing, replay scoring would silently simulate an
        # all-green race and equal the no-Safety-Car regret.
        from tyresim.models.safety_car import GREEN_STATE, SC_STATE, VSC_STATE
        from tyresim.sim.engine import draw_race

        facts = make_facts(
            events=(("SC", 20, 23), ("VSC", 30, 31)),
            baseline=Baseline((M, H), (25,), 10, 18),
            stint_caps={H: 45, M: 38, S: 22},
        )
        race = _build(facts=facts)
        assert race.sc_events == facts.sc_events
        state = draw_race(race, 8, 3, "replay").state
        assert (state[:, 19:23] == SC_STATE).all()
        assert (state[:, 29:31] == VSC_STATE).all()
        assert (state[:, :19] == GREEN_STATE).all() and (state[:, 31:] == GREEN_STATE).all()

    def test_pieces(self) -> None:
        race = _build()
        assert race.compounds == (H, M)
        assert race.caps == {H: 45, M: 38}  # the soft isn't modelled here
        assert race.baseline == Strategy((M, H), (25,))
        assert race.n_laps == 50 and race.driver is None

    def test_thin_compounds_are_listed(self) -> None:
        fit = replace(
            make_fit(compounds=(H, M)),
            thin_compounds=(S,),
            n_laps={H: 100, M: 100, S: 12},
            n_stints={H: 10, M: 10, S: 2},
        )
        race = _build(fit=fit)
        assert race.excluded_compounds == {S: "only 12 clean laps from 2 stints"}

    def test_caps_never_exceed_the_hard_cap(self) -> None:
        facts = make_facts(stint_caps={H: 80, M: 30})
        race = _build(facts=facts, cfg=Settings(stint_max_laps_cap=60))
        assert race.caps[H] == 60

    def test_baseline_on_an_unmodelled_compound(self) -> None:
        facts = make_facts(baseline=Baseline((S, H), (15,), 8, 18))
        race = _build(facts=facts)
        assert race.baseline is None and "SOFT" in race.baseline_note

    def test_no_baseline(self) -> None:
        race = _build(facts=make_facts(baseline=None))
        assert race.baseline is None and "no finisher" in race.baseline_note

    def test_baseline_stop_at_the_flag(self) -> None:
        race = _build(facts=make_facts(baseline=Baseline((M, H), (50,), 1, 1)))
        assert race.baseline is None and "flag" in race.baseline_note

    def test_median_out_of_range_refused(self) -> None:
        with pytest.raises(RaceModelError, match="outside"):
            _build(pit_model=_pit(green=55.0))

    def test_pit_model_built_with_other_settings_refused(self) -> None:
        with pytest.raises(RaceModelError, match="other settings"):
            _build(cfg=Settings(slow_stop_threshold_s=4.0))
        with pytest.raises(RaceModelError, match="other settings"):
            _build(pit_model=replace(_pit(), version="pit-1"))

    def test_too_few_green_stops_refused(self) -> None:
        with pytest.raises(RaceModelError, match="green-flag stops"):
            _build(pit_model=_pit(n_green=3))


# ---------------------------------------------------------------------------
# Loading from saved artifacts
# ---------------------------------------------------------------------------


def _meta(
    kind: str, round_num: int, name: str, data_hash: str = "d" * 16, model_version: str = "test"
) -> ArtifactMeta:
    return ArtifactMeta(
        kind,
        model_version,
        2024,
        round_num,
        name,
        (round_num,),
        data_hash,
        "n" * 16,
        "abc12345",
        "c" * 16,
        42,
    )


def _save_race(art: Path, round_num: int, name: str, *, deg: bool = True, pit: bool = True) -> None:
    facts = make_facts(2024, round_num, race_name=name, baseline=Baseline((M, H), (25,), 10, 18))
    save_artifact(
        facts, _meta(KIND_RACE_FACTS, round_num, name), race_facts_path(art, 2024, round_num)
    )
    if deg:
        fit = make_fit(compounds=(H, M), round_num=round_num, race_name=name)
        save_artifact(
            fit, _meta(KIND_RACE, round_num, name), race_artifact_path(art, 2024, round_num)
        )
    if pit:
        # As fit does: the pit model's data hash names the degradation model it used.
        deg_path = race_artifact_path(art, 2024, round_num)
        linked = (
            combined_hash(
                "d" * 16,
                load_meta(deg_path).payload_sha256,
                load_meta(race_facts_path(art, 2024, round_num)).payload_sha256,
            )
            if deg_path.exists()
            else "x" * 16
        )
        save_artifact(
            _pit(round_num),
            _meta(KIND_PIT_LOSS, round_num, name, data_hash=linked),
            pit_loss_path(art, 2024, round_num),
        )


class TestLoad:
    @pytest.fixture()
    def art(self, tmp_path: Path) -> Path:
        art = tmp_path / "artifacts"
        _save_race(art, 1, "Bahrain Grand Prix")
        _save_race(art, 2, "Saudi Arabian Grand Prix", pit=False)
        _save_race(art, 3, "Australian Grand Prix", deg=False)
        return art

    def test_loads_a_race(self, art: Path) -> None:
        race = load_race_model(2024, "bahrain", Settings(artifacts_dir=art))
        assert (race.round, race.race_name) == (1, "Bahrain Grand Prix")
        assert set(race.provenance) == {"deg", "pit", "race_facts", "deg_git_sha"}
        assert race.provenance["deg_git_sha"] == "abc12345"
        assert "no season artifact" in race.beta_source

    def test_season_artifact_is_used_when_present(self, art: Path) -> None:
        season = SeasonDeg(2024, (1,), -0.05, {})
        meta = _meta(KIND_SEASON, 0, "season", model_version=SEASON_DEG_VERSION)
        save_artifact(season, meta, season_artifact_path(art, 2024))
        race = load_race_model(2024, "1", Settings(artifacts_dir=art))
        assert race.beta_source == "race only (nothing to pool)"
        assert race.offset_source.startswith("gaps: race only")

    def test_pooling_without_a_season_artifact_is_refused(self, art: Path) -> None:
        # "Fix on" must not quietly run unpooled and still be labelled pooled.
        cfg = Settings(artifacts_dir=art, sim_pool_offsets=True)
        with pytest.raises(RaceModelError, match="no season degradation artifact"):
            load_race_model(2024, "1", cfg)

    def test_backtest_publishes_the_season_gaps(self, art: Path) -> None:
        # QA: what the report's season-gap table (and ADR 0010's numbers) come from.
        from tyresim.eval.backtest import season_gaps
        from tyresim.models.pooling import PooledGap

        cfg = Settings(artifacts_dir=art)
        assert season_gaps(cfg, 2024) == ()  # no season artifact: nothing to publish
        gaps = {
            (3, 4): PooledGap(2024, (3, 4), 0.108, 0.0, True, ()),  # pooled, inverted
            (1, 2): PooledGap(2024, (1, 2), 0.2, 0.01, False, ()),  # unpooled: never "inverted"
            (2, 3): PooledGap(2024, (2, 3), -0.14, 0.012, True, ()),
        }
        season = SeasonDeg(2024, (1,), -0.05, {}, gaps)
        meta = _meta(KIND_SEASON, 0, "season", model_version=SEASON_DEG_VERSION)
        save_artifact(season, meta, season_artifact_path(art, 2024))
        out = season_gaps(cfg, 2024)
        assert [g["c_pair"] for g in out] == [[1, 2], [2, 3], [3, 4]]
        by_pair = {tuple(g["c_pair"]): g for g in out}
        assert by_pair[(1, 2)]["inverted"] is False and by_pair[(1, 2)]["tau2"] is None
        assert by_pair[(3, 4)]["inverted"] is True and by_pair[(3, 4)]["season_mean_s"] == 0.108
        assert by_pair[(2, 3)]["inverted"] is False and by_pair[(2, 3)]["pooled"] is True

    def test_outdated_season_artifact_is_not_published_as_no_gaps(self, art: Path) -> None:
        from tyresim.eval.backtest import BacktestError, season_gaps

        meta = _meta(KIND_SEASON, 0, "season", model_version="deg-1")
        save_artifact(SeasonDeg(2024, (1,), -0.05, {}), meta, season_artifact_path(art, 2024))
        with pytest.raises(BacktestError, match="--models deg"):
            season_gaps(Settings(artifacts_dir=art), 2024)

    def test_old_season_artifact_is_refused(self, art: Path) -> None:
        # A deg-season-1 artifact has no pooled gaps: refit rather than run without the fix.
        season = SeasonDeg(2024, (1,), -0.05, {})
        meta = _meta(KIND_SEASON, 0, "season", model_version="deg-1")
        save_artifact(season, meta, season_artifact_path(art, 2024))
        with pytest.raises(RaceModelError, match="--models deg"):
            load_race_model(2024, "1", Settings(artifacts_dir=art))

    def test_stale_pit_loss_is_refused(self, art: Path) -> None:
        # A degradation refit (new payload) without `fit --models pit`.
        refit = make_fit(compounds=(H, M), intercept=91.0, race_name="Bahrain Grand Prix")
        save_artifact(
            refit, _meta(KIND_RACE, 1, "Bahrain Grand Prix"), race_artifact_path(art, 2024, 1)
        )
        with pytest.raises(RaceModelError, match="stale"):
            load_race_model(2024, "bahrain", Settings(artifacts_dir=art))

    def test_missing_pieces_are_explained(self, art: Path) -> None:
        cfg = Settings(artifacts_dir=art)
        with pytest.raises(RaceModelError, match="no pit-loss model"):
            load_race_model(2024, "saudi", cfg)
        with pytest.raises(RaceModelError, match="no degradation model"):
            load_race_model(2024, "australia", cfg)

    @pytest.mark.parametrize(
        ("query", "message"), [("grand prix", "several"), ("monaco", "no race"), ("  ", "empty")]
    )
    def test_circuit_must_name_one_race(self, art: Path, query: str, message: str) -> None:
        with pytest.raises(RaceModelError, match=message):
            find_round(art, 2024, query)

    def test_season_without_race_facts(self, tmp_path: Path) -> None:
        with pytest.raises(RaceModelError, match="no race facts for 2025"):
            find_round(tmp_path, 2025, "bahrain")
