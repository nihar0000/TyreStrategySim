"""Race facts: real strategies, baseline, stint caps, Safety Car events."""

from __future__ import annotations

from dataclasses import replace

import pandas as pd
import pytest
import structlog

from tests.conftest import FIXTURE_DIR
from tests.synthetic import RaceSpec, build, lap_end, lap_start, rc
from tyresim.config import Settings
from tyresim.data.clean import NEUTRAL_SC, Neutralisation, RoundData, apply_cleaning_rules
from tyresim.features.race_facts import (
    RaceFactsError,
    RealStint,
    RealStrategy,
    ScEvent,
    baseline_strategy,
    build_race_facts,
    classified_positions,
    exposure_laps,
    neutral_lap_ratios,
    real_strategies,
    sc_events,
    stint_caps,
    tyre_stops,
    with_positions,
)

LOG = structlog.get_logger("test")


def _stints(rows: list[tuple[int, int, str | None, int, int, int | None]]) -> pd.DataFrame:
    df = pd.DataFrame(
        rows,
        columns=["driver_number", "stint", "compound", "lap_start", "lap_end", "tyre_age_at_start"],
    )
    return df.astype({"tyre_age_at_start": "Int64"})


def _laps(last_lap: dict[int, int], out_laps: dict[int, list[int]] | None = None) -> pd.DataFrame:
    """Every lap of every driver, with OpenF1-style pit out-lap markers."""
    out_laps = out_laps or {}
    return pd.DataFrame(
        [
            {"driver_number": d, "lap_number": n, "is_pit_out_lap": n in out_laps.get(d, [])}
            for d, last in last_lap.items()
            for n in range(1, last + 1)
        ]
    )


def _strategy(
    driver: int, seq: tuple[str, ...], pits: tuple[int, ...], finisher: bool = True
) -> RealStrategy:
    bounds = [0, *pits, 50]
    stints = tuple(RealStint(c, bounds[i] + 1, bounds[i + 1], 0) for i, c in enumerate(seq))
    return RealStrategy(driver, stints, 50 if finisher else 20, finisher)


class TestRealStrategies:
    def test_stints_in_order_with_used_sets_and_unknowns(self) -> None:
        stints = _stints(
            [
                (4, 2, "SOFT", 38, 50, 6),  # used set from qualifying
                (4, 1, "MEDIUM", 1, 37, 0),
                (7, 1, None, 1, 50, None),  # unknown compound, unknown age
            ]
        )
        out = real_strategies(_laps({4: 50, 7: 50}), stints, n_laps=50, finisher_fraction=0.9)
        by = {s.driver_number: s for s in out}
        assert by[4].compounds == ("MEDIUM", "SOFT")
        assert by[4].pit_laps == (37,)
        assert by[4].stints[1].tyre_life == 6 + 13
        assert by[7].compounds == (None,)
        assert by[7].stints[0].tyre_age_at_start == 0
        assert not by[7].all_dry

    def test_zero_lap_stint_is_skipped(self) -> None:
        # 2024 Monaco: tyres changed under the lap-1 red flag before a lap was done.
        stints = _stints([(1, 1, "MEDIUM", 1, 0, 0), (1, 2, "HARD", 1, 78, 0)])
        (s,) = real_strategies(_laps({1: 78}), stints, n_laps=78, finisher_fraction=0.9)
        assert s.compounds == ("HARD",)

    def test_finisher_threshold(self) -> None:
        stints = _stints([(1, 1, "HARD", 1, 45, 0), (2, 1, "HARD", 1, 44, 0)])
        out = real_strategies(_laps({1: 45, 2: 44}), stints, n_laps=50, finisher_fraction=0.9)
        assert {s.driver_number: s.finisher for s in out} == {1: True, 2: False}

    def test_boundary_snaps_to_the_out_lap_marker(self) -> None:
        # 2024 Australia: the stint table starts the new stint on the in-lap
        # (lap 5) while the out-lap marker is on lap 6.
        stints = _stints([(3, 1, "SOFT", 1, 4, 0), (3, 2, "HARD", 5, 57, 0)])
        laps = _laps({3: 57}, {3: [6]})
        (s,) = real_strategies(laps, stints, n_laps=57, finisher_fraction=0.9, snap_laps=2)
        assert s.pit_laps == (5,)
        assert s.confirmed == (True,)
        assert (s.stints[0].lap_end, s.stints[1].lap_start) == (5, 6)

    def test_boundary_far_from_any_marker_is_unconfirmed(self) -> None:
        # 2025 Miami: the stint table is ~6 laps off; nothing is moved that far.
        stints = _stints([(1, 1, "MEDIUM", 1, 32, 0), (1, 2, "HARD", 33, 57, 0)])
        laps = _laps({1: 57}, {1: [27]})
        (s,) = real_strategies(laps, stints, n_laps=57, finisher_fraction=0.9, snap_laps=2)
        assert s.pit_laps == (32,)
        assert s.confirmed == (False,)

    def test_snap_zero_trusts_the_stint_table(self) -> None:
        stints = _stints([(3, 1, "SOFT", 1, 4, 0), (3, 2, "HARD", 5, 57, 0)])
        laps = _laps({3: 57}, {3: [6]})
        (s,) = real_strategies(laps, stints, n_laps=57, finisher_fraction=0.9, snap_laps=0)
        assert s.pit_laps == (4,)
        assert s.confirmed == (False,)

    def test_one_set_split_into_one_lap_stints_is_merged(self) -> None:
        # 2025 Canada / 2024 Qatar: cars sent through the pit lane under the
        # Safety Car became 1-lap stints on the same set (age carried on).
        stints = _stints(
            [
                (1, 1, "MEDIUM", 1, 35, 0),
                (1, 2, "HARD", 36, 36, 0),
                (1, 3, "HARD", 37, 37, 1),
                (1, 4, "HARD", 38, 57, 2),
            ]
        )
        laps = _laps({1: 57}, {1: [36, 37, 38]})
        (s,) = real_strategies(laps, stints, n_laps=57, finisher_fraction=0.9, snap_laps=2)
        assert s.compounds == ("MEDIUM", "HARD")
        assert s.pit_laps == (35,)
        assert s.confirmed == (True,)
        assert s.stints[1] == RealStint("HARD", 36, 57, 0)

    def test_a_fresh_set_of_the_same_compound_is_a_real_stop(self) -> None:
        stints = _stints([(1, 1, "HARD", 1, 30, 0), (1, 2, "HARD", 31, 57, 0)])
        laps = _laps({1: 57}, {1: [31]})
        (s,) = real_strategies(laps, stints, n_laps=57, finisher_fraction=0.9, snap_laps=2)
        assert s.compounds == ("HARD", "HARD")
        assert s.pit_laps == (30,)


class TestTyreStops:
    def test_one_stop_per_stint_boundary(self) -> None:
        strategies = (
            RealStrategy(
                1,
                (
                    RealStint("SOFT", 1, 12, 2),
                    RealStint("HARD", 13, 33, 0),
                    RealStint("HARD", 34, 57, 0),
                ),
                57,
                True,
                (True, False),
            ),
            RealStrategy(2, (RealStint("HARD", 1, 57, 0),), 57, True),
        )
        stops = tyre_stops(strategies)
        assert [
            (s.driver_number, s.in_lap, s.old_index, s.new_index, s.confirmed) for s in stops
        ] == [
            (1, 12, 1, 2, True),
            (1, 33, 2, 3, False),
        ]
        assert stops[0].old.compound == "SOFT" and stops[0].new.compound == "HARD"

    def test_missing_confirmations_mean_unconfirmed(self) -> None:
        legacy = RealStrategy(
            1, (RealStint("SOFT", 1, 12, 0), RealStint("HARD", 13, 57, 0)), 57, True
        )
        (stop,) = tyre_stops((legacy,))
        assert not stop.confirmed


class TestBaseline:
    def test_most_common_sequence_with_median_pit_laps(self) -> None:
        strategies = (
            _strategy(1, ("MEDIUM", "HARD"), (20,)),
            _strategy(2, ("MEDIUM", "HARD"), (23,)),
            _strategy(3, ("MEDIUM", "HARD"), (25,)),
            _strategy(4, ("SOFT", "HARD", "HARD"), (10, 30)),
        )
        b = baseline_strategy(strategies)
        assert b is not None
        assert b.compounds == ("MEDIUM", "HARD")
        assert b.pit_laps == (23,)
        assert (b.n_drivers, b.n_finishers) == (3, 4)

    def test_median_rounds_half_up(self) -> None:
        strategies = (
            _strategy(1, ("MEDIUM", "HARD"), (20,)),
            _strategy(2, ("MEDIUM", "HARD"), (21,)),
        )
        b = baseline_strategy(strategies)
        assert b is not None and b.pit_laps == (21,)  # median 20.5 -> 21

    def test_tie_goes_to_fewer_stops_then_alphabetical(self) -> None:
        strategies = (
            _strategy(1, ("SOFT", "HARD", "HARD"), (10, 30)),
            _strategy(2, ("MEDIUM", "HARD"), (20,)),
            _strategy(3, ("SOFT", "HARD", "HARD"), (12, 32)),
            _strategy(4, ("HARD", "MEDIUM"), (30,)),
            _strategy(5, ("MEDIUM", "HARD"), (22,)),
            _strategy(6, ("HARD", "MEDIUM"), (28,)),
        )
        b = baseline_strategy(strategies)
        assert b is not None and b.compounds == ("HARD", "MEDIUM")

    def test_only_finishers_with_legal_dry_plans_count(self) -> None:
        strategies = (
            _strategy(1, ("MEDIUM", "HARD"), (20,), finisher=False),
            _strategy(2, ("HARD", "HARD"), (25,)),  # breaks the two-compound rule
            _strategy(3, ("INTER", "HARD"), (10,)),  # wet
            _strategy(4, ("SOFT", "MEDIUM"), (15,)),
        )
        b = baseline_strategy(strategies)
        assert b is not None
        assert b.compounds == ("SOFT", "MEDIUM")
        assert b.n_finishers == 1

    def test_no_candidate_gives_none(self) -> None:
        assert baseline_strategy((_strategy(1, ("HARD", "HARD"), (25,)),)) is None

    def test_rounded_stops_never_coincide(self) -> None:
        strategies = (
            _strategy(1, ("SOFT", "MEDIUM", "HARD"), (20, 20)),
            _strategy(2, ("SOFT", "MEDIUM", "HARD"), (21, 21)),
        )
        b = baseline_strategy(strategies)
        assert b is not None and b.pit_laps == (21, 22)


class TestStintCaps:
    def test_cap_is_margin_times_quantile_floored_and_capped(self) -> None:
        cfg = Settings(stint_length_quantile=1.0, stint_length_margin=1.1, stint_max_laps_cap=40)
        strategies = (
            RealStrategy(
                1, (RealStint("MEDIUM", 1, 20, 0), RealStint("HARD", 21, 50, 0)), 50, True
            ),
            RealStrategy(
                2, (RealStint("MEDIUM", 1, 18, 2), RealStint("HARD", 19, 50, 0)), 50, True
            ),
            RealStrategy(3, (RealStint("INTER", 1, 50, 0),), 50, True),  # wet: ignored
        )
        caps, quantiles = stint_caps(strategies, cfg)
        # MEDIUM lives 20 and 20 (18 laps + 2 used) -> floor(1.1 * 20) = 22.
        # HARD lives 30 and 32 -> floor(1.1 * 32) = 35.
        assert dict(caps) == {"HARD": 35, "MEDIUM": 22}
        assert dict(quantiles) == {"HARD": 32.0, "MEDIUM": 20.0}
        tight = cfg.with_overrides(stint_max_laps_cap=30)
        assert dict(stint_caps(strategies, tight)[0])["HARD"] == 30


class TestScEvents:
    def test_lap_numbers_from_race_control(self) -> None:
        t = pd.Timestamp("2024-01-01T12:00:00Z")
        periods = [Neutralisation(NEUTRAL_SC, t, t, 7, 9)]
        assert sc_events(pd.DataFrame(), periods, n_laps=50) == (ScEvent("SC", 7, 9),)

    def test_missing_lap_numbers_read_off_lap_start_times(self) -> None:
        spec = RaceSpec()
        laps = build(spec).laps
        start = lap_start(spec, 1, 12) + pd.Timedelta(3, unit="s")
        end = lap_end(spec, 1, 14) - pd.Timedelta(3, unit="s")
        periods = [Neutralisation(NEUTRAL_SC, start, end, None, None)]
        (event,) = sc_events(laps, periods, n_laps=spec.n_laps)
        assert (event.start_lap, event.end_lap) == (12, 14)
        assert event.laps == 3

    def test_lap_numbers_clamped_to_the_race(self) -> None:
        t = pd.Timestamp("2024-01-01T12:00:00Z")
        periods = [Neutralisation(NEUTRAL_SC, t, t, 0, 99)]
        assert sc_events(pd.DataFrame(), periods, n_laps=50) == (ScEvent("SC", 1, 50),)

    def test_exposure_counts_green_laps_from_lap_2(self) -> None:
        assert exposure_laps((), n_laps=50) == 49
        events = (ScEvent("SC", 1, 3), ScEvent("VSC", 20, 21))
        assert exposure_laps(events, n_laps=50) == 49 - 2 - 2  # laps 2-3 and 20-21

    def test_neutral_lap_ratios_cover_racing_laps_under_vsc_only(self) -> None:
        spec = RaceSpec()
        start = lap_start(spec, 1, 20) + pd.Timedelta(1, unit="s")
        end = lap_end(spec, 1, 21) - pd.Timedelta(1, unit="s")
        spec = replace(
            spec,
            extra_s={(d, n): 30.0 for d in range(1, 5) for n in (20, 21)},
            race_control=[
                rc(start, "SafetyCar", "VSC DEPLOYED", lap=20),
                rc(end, "Flag", "TRACK CLEAR", "CLEAR", "Track", lap=21),
            ],
        )
        clean, _ = apply_cleaning_rules(build(spec), Settings(), LOG)
        from tyresim.data.clean import neutralisations

        periods = neutralisations(clean, build(spec).race_control, restart_link_laps=6)
        ratios = neutral_lap_ratios(clean, periods, end_pad_s=0.0)
        assert ratios["SC"] == ()
        slow = [r for r in ratios["VSC"] if r > 1.3]
        assert len(slow) == 8  # 4 cars x laps 20-21, each +30 s on a ~90 s lap
        assert max(ratios["VSC"]) == pytest.approx((90.0 + 30.0) / 90.0, abs=0.05)
        # Laps that only touch the window's edge count too (trailing cars'
        # lap 19 or 22): the simulator applies the factor to every lap of the
        # leader-lap span, edges included, so the median is measured the same way.
        assert len(ratios["VSC"]) > len(slow)
        assert min(ratios["VSC"]) > 0.95


class TestBuild:
    @pytest.fixture(scope="class")
    def saudi(self) -> object:
        data = RoundData.load(FIXTURE_DIR, 2024, 2)
        clean, _ = apply_cleaning_rules(data, Settings(), LOG)
        results = pd.read_parquet(FIXTURE_DIR / "raw" / "2024" / "r02" / "results.parquet")
        return build_race_facts(
            clean, data.stints, data.race_control, venue="jeddah", cfg=Settings(), results=results
        )

    def test_saudi_2024(self, saudi: object) -> None:
        f = saudi
        assert f.race_name == "Saudi Arabian Grand Prix"
        assert (f.season, f.round, f.venue, f.n_laps) == (2024, 2, "jeddah", 50)
        assert f.dry and not f.excluded
        assert f.sc_events == (ScEvent("SC", 7, 9),)
        assert f.exposure_laps == 49 - 3
        # Most of the field pitted under the lap-7 Safety Car: MEDIUM -> HARD.
        assert f.baseline is not None
        assert f.baseline.compounds == ("MEDIUM", "HARD")
        assert f.baseline.pit_laps == (7,)
        assert f.stint_cap("HARD") is not None and f.stint_cap("HARD") >= 40
        assert f.stint_cap("INTER") is None
        assert len(f.sc_lap_ratios) > 0 and min(f.sc_lap_ratios) > 1.0
        assert f.notes == ()
        assert f.has_results

    def test_results_for_another_round_are_refused(self) -> None:
        # Joining the wrong round's classification would put wrong positions
        # on the strategies and change who counts as the top 10.
        data = RoundData.load(FIXTURE_DIR, 2024, 2)
        clean, _ = apply_cleaning_rules(data, Settings(), LOG)
        wrong = pd.read_parquet(FIXTURE_DIR / "raw" / "2024" / "r01" / "results.parquet")
        with pytest.raises(RaceFactsError, match="results are for"):
            build_race_facts(
                clean, data.stints, data.race_control, venue="jeddah", cfg=Settings(), results=wrong
            )

    def test_saudi_2024_top_ten(self, saudi: object) -> None:
        f = saudi
        top = f.top_finishers(10)
        assert [s.position for s in top] == list(range(1, 11))
        # Real result: Verstappen (car 1) won the 2024 Saudi Arabian GP.
        assert top[0].driver_number == 1
        assert all(s.finisher for s in top)

    def test_missing_venue_is_noted(self) -> None:
        data = RoundData.load(FIXTURE_DIR, 2024, 1)
        clean, _ = apply_cleaning_rules(data, Settings(), LOG)
        facts = build_race_facts(clean, data.stints, data.race_control, venue=None, cfg=Settings())
        assert facts.venue is None
        assert any(n.startswith("venue_unknown") for n in facts.notes)
        assert facts.sc_events == ()
        assert facts.exposure_laps == facts.n_laps - 1

    def test_missing_results_are_noted_not_invented(self) -> None:
        data = RoundData.load(FIXTURE_DIR, 2024, 1)
        clean, _ = apply_cleaning_rules(data, Settings(), LOG)
        facts = build_race_facts(
            clean, data.stints, data.race_control, venue="sakhir", cfg=Settings()
        )
        assert not facts.has_results
        assert any(n.startswith("no_results") for n in facts.notes)
        assert all(s.position is None for s in facts.strategies)
        assert facts.top_finishers(10) == ()

    def test_empty_laps_rejected(self) -> None:
        data = RoundData.load(FIXTURE_DIR, 2024, 1)
        with pytest.raises(RaceFactsError):
            build_race_facts(
                data.laps.iloc[0:0], data.stints, data.race_control, venue=None, cfg=Settings()
            )


def _results(rows: list[tuple[int, int, str]]) -> pd.DataFrame:
    return pd.DataFrame(rows, columns=["driver_number", "position", "position_text"])


class TestPositions:
    def test_only_classified_cars_get_a_position(self) -> None:
        res = _results([(1, 1, "1"), (2, 2, "2"), (3, 19, "R"), (4, 20, "D")])
        assert classified_positions(res) == {1: 1, 2: 2}

    def test_positions_join_on_car_number(self) -> None:
        strategies = (_strategy(44, ("M", "H"), (20,)), _strategy(1, ("M", "H"), (22,)))
        out, notes = with_positions(strategies, _results([(1, 1, "1"), (44, 2, "2")]))
        assert {s.driver_number: s.position for s in out} == {44: 2, 1: 1}
        assert notes == []

    def test_retired_car_keeps_no_position(self) -> None:
        strategies = (_strategy(3, ("M", "H"), (20,), finisher=False),)
        out, notes = with_positions(strategies, _results([(3, 18, "R")]))
        assert out[0].position is None
        assert notes == []

    def test_car_missing_from_results_is_noted(self) -> None:
        strategies = (_strategy(1, ("M", "H"), (20,)), _strategy(99, ("M", "H"), (20,)))
        out, notes = with_positions(strategies, _results([(1, 1, "1")]))
        assert out[1].position is None
        assert notes == ["results_missing_cars: [99] have no official result"]
