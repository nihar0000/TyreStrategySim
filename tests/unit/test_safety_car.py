"""Safety Car / VSC model: hazard estimation (leave-one-out, venue risk) and timelines."""

from __future__ import annotations

import numpy as np
import pytest

from tests.strategy_helpers import make_facts
from tyresim.config import Settings
from tyresim.features.race_facts import ScEvent
from tyresim.models.safety_car import (
    GREEN_STATE,
    SC_STATE,
    VSC_STATE,
    ScHazard,
    _active,
    estimate_hazard,
    replay_timeline,
    sample_timeline,
)


def _hazard(
    history: list, season: int = 2024, round_num: int = 99, venue: str | None = "x", **cfg: object
) -> ScHazard:
    return estimate_hazard(
        history, season=season, round_num=round_num, venue=venue, cfg=Settings(**cfg)
    )


class TestRates:
    def test_season_rate_is_deployments_over_exposure(self) -> None:
        history = [
            make_facts(2024, 1, venue="a", n_laps=51, events=[("SC", 10, 13), ("VSC", 30, 30)]),
            make_facts(2024, 2, venue="b", n_laps=51, events=[("VSC", 5, 6)]),
            make_facts(2024, 3, venue="c", n_laps=51),
        ]
        h = _hazard(history, venue=None)
        exposure = (50 - 4 - 1) + (50 - 2) + 50
        assert h.season_rate["SC"] == pytest.approx(1 / exposure)
        assert h.season_rate["VSC"] == pytest.approx(2 / exposure)
        assert h.rate == h.season_rate  # unknown venue: RR = 1

    def test_lap1_deployments_are_the_lap1_bump_not_the_rate(self) -> None:
        history = [
            make_facts(2024, 1, venue="a", events=[("SC", 1, 3)]),
            make_facts(2024, 2, venue="b"),
            make_facts(2025, 1, venue="c", events=[("SC", 1, 2)]),
            make_facts(2025, 2, venue="d"),
        ]
        h = _hazard(history, venue=None)
        assert h.season_rate["SC"] == 0.0
        assert h.p_lap1 == pytest.approx(2 / 4)  # pooled over every season

    def test_red_flags_count_as_safety_cars(self) -> None:
        history = [make_facts(2024, 1, venue="a", events=[("RED", 20, 22)])]
        h = _hazard(history, venue=None)
        assert h.season_rate["SC"] > 0 and h.season_rate["VSC"] == 0
        assert h.durations["SC"] == (3,)

    def test_target_and_wet_races_are_left_out(self) -> None:
        history = [
            make_facts(2024, 1, venue="a", events=[("SC", 10, 12)]),  # the target
            make_facts(2024, 2, venue="b", events=[("SC", 10, 12)], dry=False),  # wet
            make_facts(2024, 3, venue="c"),
        ]
        h = _hazard(history, round_num=1, venue=None)
        assert h.season_rate["SC"] == 0.0

    def test_the_target_race_changes_no_part_of_its_own_hazard(self) -> None:
        """Leave-one-out end to end: the target's Safety Cars (a lap-1 bump, an
        unusual duration, its venue record, its neutralised lap times) must not
        move any number of its own hazard."""
        others = [
            make_facts(2026, 1, venue="street", events=[("SC", 12, 15)], sc_ratios=[1.4] * 12),
            make_facts(2026, 2, venue="b", events=[("VSC", 20, 21)], vsc_ratios=[1.2] * 12),
            make_facts(2025, 9, venue="street", events=[("SC", 30, 33), ("VSC", 40, 41)]),
            make_facts(2025, 3, venue="c", events=[("SC", 1, 3)]),
        ]
        target = make_facts(
            2026,
            9,
            venue="street",
            events=[("SC", 1, 2), ("SC", 18, 37), ("VSC", 44, 44), ("RED", 46, 47)],
            sc_ratios=[1.9] * 30,
            vsc_ratios=[1.05] * 30,
        )
        kw = {"season": 2026, "round_num": 9, "venue": "street", "cfg": Settings()}
        with_target = estimate_hazard([*others, target], **kw)
        without = estimate_hazard(others, **kw)
        assert with_target == without

    def test_rates_are_per_season(self) -> None:
        history = [
            make_facts(2024, 1, venue="a", events=[("VSC", 10, 11)]),
            make_facts(2026, 1, venue="b", events=[("VSC", 10, 11), ("VSC", 30, 31)]),
        ]
        assert (
            _hazard(history, season=2024, venue=None).season_rate["VSC"]
            < _hazard(history, season=2026, venue=None).season_rate["VSC"]
        )

    def test_a_season_without_other_races_borrows_all_seasons(self) -> None:
        history = [make_facts(2024, 1, venue="a", events=[("SC", 10, 12)])]
        h = _hazard(history, season=2026, venue=None)
        assert h.season_rate["SC"] > 0
        assert "pooled" in h.sources["rate:SC"]

    def test_no_history_at_all(self) -> None:
        h = _hazard([], venue=None)
        assert h.rate == {"SC": 0.0, "VSC": 0.0}
        assert h.p_lap1 == 0.0
        assert "sc_no_history" in {f.code for f in h.flags}

    def test_a_kind_never_observed_cannot_be_simulated(self) -> None:
        history = [make_facts(2024, 1, venue="a", events=[("SC", 10, 12)])]
        h = _hazard(history, venue=None)
        assert h.rate["VSC"] == 0.0
        assert "sc_no_durations:VSC" in {f.code for f in h.flags}


class TestVenueRisk:
    def test_relative_risk_formula(self) -> None:
        # Season rate from 3 races; the venue's own record from another season.
        season = [make_facts(2026, r, venue=f"v{r}", n_laps=51) for r in (1, 2, 3)]
        season[0] = make_facts(2026, 1, venue="v1", n_laps=51, events=[("SC", 10, 10)])
        other = make_facts(
            2025, 7, venue="street", n_laps=51, events=[("SC", 5, 5), ("SC", 30, 30)]
        )
        others_2025 = [make_facts(2025, r, venue=f"w{r}", n_laps=51) for r in (1, 2)]
        h = _hazard(
            [*season, other, *others_2025],
            season=2026,
            round_num=9,
            venue="street",
            sc_venue_prior_events=2.0,
        )
        rate_2025 = 2 / (48 + 50 + 50)  # SC and VSC rates of 2025 (VSC = 0)
        expected = rate_2025 * 48
        assert h.venue_observed == 2
        assert h.venue_expected == pytest.approx(expected)
        assert h.venue_rr == pytest.approx((2.0 + 2) / (2.0 + expected))
        assert h.rate["SC"] == pytest.approx(h.season_rate["SC"] * h.venue_rr)
        assert h.venue_races == 1

    def test_new_venue_keeps_the_season_rate(self) -> None:
        history = [make_facts(2026, 1, venue="a", events=[("SC", 10, 12)])]
        h = _hazard(history, season=2026, venue="sepang")
        assert h.venue_rr == 1.0 and h.venue_races == 0

    def test_a_long_quiet_history_lowers_the_risk(self) -> None:
        quiet = [make_facts(s, 1, venue="calm", n_laps=61) for s in (2023, 2024, 2025)]
        busy = [
            make_facts(s, 2, venue="other", n_laps=61, events=[("SC", 10, 12), ("VSC", 40, 41)])
            for s in (2023, 2024, 2025, 2026)
        ]
        h = _hazard([*quiet, *busy], season=2026, venue="calm")
        assert h.venue_observed == 0 and h.venue_rr < 1.0

    def test_unknown_venue_is_flagged(self) -> None:
        h = _hazard([make_facts(2024, 1)], venue=None)
        assert h.venue_rr == 1.0
        assert "sc_venue_unknown" in {f.code for f in h.flags}


class TestLapFactor:
    def test_season_median_of_neutralised_lap_ratios(self) -> None:
        history = [
            make_facts(2024, 1, venue="a", sc_ratios=[1.4] * 6, vsc_ratios=[1.2] * 10),
            make_facts(2024, 2, venue="b", sc_ratios=[1.6] * 5),
        ]
        h = _hazard(history, venue=None, sc_lap_factor_min_laps=10)
        assert h.lap_factor["SC"] == pytest.approx(1.4)
        assert h.lap_factor["VSC"] == pytest.approx(1.2)
        assert h.sources["lap_factor:SC"] == "data (11 laps)"

    def test_falls_back_to_config(self) -> None:
        history = [make_facts(2024, 1, venue="a", sc_ratios=[1.4] * 3)]
        h = _hazard(history, venue=None, sc_lap_time_factor_fallback=1.5)
        assert h.lap_factor["SC"] == 1.5
        assert h.sources["lap_factor:SC"].startswith("config")

    def test_implausible_factor_is_flagged(self) -> None:
        history = [make_facts(2024, 1, venue="a", vsc_ratios=[1.02] * 20)]
        h = _hazard(history, venue=None)
        assert "sc_lap_factor_out_of_range:VSC" in {f.code for f in h.flags}


def _flat_hazard(
    rate_sc: float = 0.0, rate_vsc: float = 0.0, p1: float = 0.0, sc=(1,), vsc=(1,)
) -> ScHazard:
    return ScHazard(
        season=2024,
        round=1,
        venue=None,
        rate={"SC": rate_sc, "VSC": rate_vsc},
        season_rate={"SC": rate_sc, "VSC": rate_vsc},
        venue_rr=1.0,
        venue_observed=0,
        venue_expected=0.0,
        venue_races=0,
        p_lap1=p1,
        durations={"SC": tuple(sc), "VSC": tuple(vsc)},
        lap_factor={"SC": 1.4, "VSC": 1.2},
        sources={},
    )


class TestTimeline:
    def test_off_is_all_green(self) -> None:
        tl = sample_timeline(_flat_hazard(0.5, 0.5, 1.0), 50, 100, np.random.default_rng(0), "off")
        assert tl.shape == (100, 50) and not tl.any()

    def test_start_frequency_matches_the_hazard(self) -> None:
        h = _flat_hazard(rate_sc=0.02, p1=0.1)  # 1-lap periods: active lap = start
        tl = sample_timeline(h, 60, 40_000, np.random.default_rng(1))
        assert tl[:, 0].mean() / SC_STATE == pytest.approx(0.1, abs=0.01)
        assert (tl[:, 1:] == SC_STATE).mean() == pytest.approx(0.02, abs=0.002)

    def test_coverage_from_starts_and_lengths(self) -> None:
        # Starts at lap index 2 (3 laps), 10 (2 laps) and 11 (5 laps: it
        # starts inside the previous one and extends it), 18 (4 laps: cut
        # short by the chequered flag after index 19).
        starts = np.zeros((1, 20), dtype=bool)
        starts[0, [2, 10, 11, 18]] = True
        lengths = np.full((1, 20), 99, dtype=np.int64)
        lengths[0, [2, 10, 11, 18]] = [3, 2, 5, 4]
        covered = np.flatnonzero(_active(starts, lengths)[0])
        assert covered.tolist() == [2, 3, 4, 10, 11, 12, 13, 14, 15, 18, 19]

    def test_periods_last_their_sampled_length(self) -> None:
        h = _flat_hazard(rate_vsc=0.002, vsc=(3,))
        tl = sample_timeline(h, 80, 5_000, np.random.default_rng(2))
        lengths = []
        for row in tl:
            active = np.flatnonzero(row == VSC_STATE)
            if active.size:
                runs = np.split(active, np.flatnonzero(np.diff(active) > 1) + 1)
                lengths += [len(r) for r in runs if r[-1] < 79]  # not cut by the flag
        assert np.mean(np.array(lengths) == 3) > 0.98  # the rest: two periods overlapping

    def test_sc_overrides_vsc(self) -> None:
        h = _flat_hazard(rate_vsc=1.0, p1=1.0, sc=(2,), vsc=(1,))
        tl = sample_timeline(h, 10, 5, np.random.default_rng(3))
        assert (tl[:, :2] == SC_STATE).all()
        assert (tl[:, 2:] == VSC_STATE).all()

    def test_forced_mode_has_exactly_one_safety_car(self) -> None:
        h = _flat_hazard(sc=(3,))
        tl = sample_timeline(h, 50, 2_000, np.random.default_rng(4), "forced")
        assert not (tl == VSC_STATE).any()
        starts = np.diff((tl == SC_STATE).astype(int), axis=1, prepend=0) == 1
        assert (starts.sum(axis=1) == 1).all()
        first = starts.argmax(axis=1)
        assert first.min() >= 1 and first.max() <= 48  # lap 2 .. lap n-1

    def test_same_seed_same_timeline(self) -> None:
        h = _flat_hazard(0.03, 0.03, 0.1, sc=(2, 4), vsc=(1, 2))
        a = sample_timeline(h, 57, 100, np.random.default_rng(5))
        b = sample_timeline(h, 57, 100, np.random.default_rng(5))
        assert np.array_equal(a, b)
        assert set(np.unique(a)) <= {GREEN_STATE, VSC_STATE, SC_STATE}

    def test_unknown_mode_rejected(self) -> None:
        with pytest.raises(ValueError, match="mode"):
            sample_timeline(_flat_hazard(), 10, 1, np.random.default_rng(0), "sometimes")


def test_expected_events() -> None:
    h = _flat_hazard(rate_sc=0.01, rate_vsc=0.02, p1=0.1)
    assert h.expected_events(51) == pytest.approx(0.1 + 0.03 * 50)


class TestReplay:
    def test_real_periods_in_every_simulated_race(self) -> None:
        events = (ScEvent("VSC", 3, 4), ScEvent("SC", 10, 12))
        tl = replay_timeline(events, 20, 5)
        assert tl.shape == (5, 20)
        assert np.all(tl == tl[0])
        assert tl[0, 2:4].tolist() == [VSC_STATE, VSC_STATE]  # laps 3-4
        assert tl[0, 9:12].tolist() == [SC_STATE] * 3  # laps 10-12
        assert int((tl[0] != GREEN_STATE).sum()) == 5

    def test_red_flag_counts_as_safety_car_and_sc_overrides_vsc(self) -> None:
        tl = replay_timeline(
            (ScEvent("SC", 5, 6), ScEvent("VSC", 4, 7), ScEvent("RED", 15, 16)), 20, 1
        )
        assert tl[0, 3:7].tolist() == [VSC_STATE, SC_STATE, SC_STATE, VSC_STATE]
        assert tl[0, 14:16].tolist() == [SC_STATE, SC_STATE]

    def test_clipped_to_the_race(self) -> None:
        tl = replay_timeline((ScEvent("SC", 18, 25), ScEvent("VSC", 0, 1)), 20, 1)
        assert tl[0, 17:].tolist() == [SC_STATE] * 3
        assert tl[0, 0] == VSC_STATE

    def test_no_events_is_all_green(self) -> None:
        assert not replay_timeline((), 30, 4).any()

    def test_mode_replay_ignores_the_rng(self) -> None:
        rng = np.random.default_rng(0)
        before = rng.bit_generator.state
        tl = sample_timeline(_flat_hazard(), 20, 3, rng, "replay", (ScEvent("SC", 2, 3),))
        assert rng.bit_generator.state == before
        assert tl[:, 1:3].tolist() == [[SC_STATE, SC_STATE]] * 3
