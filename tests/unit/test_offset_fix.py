"""The soft-bias fix (ADR 0010): pooled fresh-tyre gaps and the physical-order guard."""

from __future__ import annotations

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from hypothesis.extra.numpy import arrays

from tests.strategy_helpers import make_fit
from tests.unit.test_race_model import _build
from tyresim.config import Settings
from tyresim.models.pooling import (
    RaceGap,
    adjacent_pairs,
    offset_draws,
    order_guard,
    pool_gaps,
    shrink_gap_draws,
)
from tyresim.models.season import SeasonDeg
from tyresim.sim.race import adjust_offsets

H, M, S = "HARD", "MEDIUM", "SOFT"
# The fix is off by default (rejected by the backtest); these tests switch it on.
ON = Settings(sim_pool_offsets=True, sim_offset_order_guard=True)
C = {H: 2, M: 3, S: 4}


def _fit(round_num: int, offsets: dict[str, float], draw_sd: float = 0.02, season: int = 2024):  # type: ignore[no-untyped-def]
    return make_fit(
        compounds=(H, M, S),
        offsets=offsets,
        round_num=round_num,
        draw_sd=draw_sd,
        n_draws=400,
        seed=round_num,
        c_numbers=C,
        season=season,
    )


# ---------------------------------------------------------------------------
# order_guard
# ---------------------------------------------------------------------------


class TestOrderGuard:
    def test_ordered_draws_are_untouched(self) -> None:
        offsets = np.array([[0.0, -0.3, -0.6], [0.0, -0.1, -0.1]])
        out, moved = order_guard(offsets)
        np.testing.assert_array_equal(out, offsets)
        assert moved.tolist() == [0.0, 0.0, 0.0]

    def test_violating_neighbours_are_averaged_then_reanchored(self) -> None:
        # Fresh MEDIUM 0.34 s slower than HARD, SOFT -0.27 (2025 Bahrain's fit).
        out, moved = order_guard(np.array([[0.0, 0.34, -0.27]]))
        # HARD stays the reference: MEDIUM is capped at HARD's pace, SOFT keeps -0.27.
        np.testing.assert_allclose(out, [[0.0, 0.0, -0.27]])
        assert moved.tolist() == [0.0, 1.0, 0.0]

    def test_softest_slower_than_everything(self) -> None:
        out, _ = order_guard(np.array([[0.0, -0.3, 0.41]]))
        # MEDIUM and SOFT pool to 0.055, which is still above HARD (0), so all
        # three pool to (0 - 0.3 + 0.41) / 3; re-anchored, every gap is 0.
        np.testing.assert_allclose(out, [[0.0, 0.0, 0.0]], atol=1e-12)

    def test_share_counts_only_changed_draws(self) -> None:
        offsets = np.array([[0.0, -0.2], [0.0, 0.1], [0.0, -0.1], [0.0, 0.3]])
        out, moved = order_guard(offsets)
        assert moved.tolist() == [0.0, 0.5]
        assert out[:, 1].tolist() == [-0.2, 0.0, -0.1, 0.0]

    def test_idempotent(self) -> None:
        rng = np.random.default_rng(1)
        offsets = np.column_stack([np.zeros(200), rng.normal(0, 0.3, (200, 2))])
        once, _ = order_guard(offsets)
        twice, moved = order_guard(once)
        np.testing.assert_array_equal(once, twice)
        assert moved.tolist() == [0.0, 0.0, 0.0]


@settings(max_examples=200, deadline=None)
@given(
    arrays(
        np.float64,
        st.tuples(st.integers(1, 20), st.integers(2, 3)),
        elements=st.floats(-2, 2, allow_nan=False),
    )
)
def test_guard_output_is_always_ordered_and_anchored(raw: np.ndarray) -> None:
    raw = raw - raw[:, :1]  # the reference compound is 0, as in a fit
    out, moved = order_guard(raw)
    assert np.all(np.diff(out, axis=1) <= 1e-9)
    assert np.all(out[:, 0] == 0.0)
    assert np.all((moved >= 0) & (moved <= 1))
    # A draw that was already ordered is never changed.
    ordered = np.all(np.diff(raw, axis=1) <= 1e-12, axis=1)
    np.testing.assert_array_equal(out[ordered], raw[ordered])


# ---------------------------------------------------------------------------
# pool_gaps
# ---------------------------------------------------------------------------


class TestPoolGaps:
    def test_gaps_keyed_by_c_number_pair(self) -> None:
        fits = [_fit(r, {M: -0.3, S: -0.6}) for r in (1, 2, 3)]
        gaps = pool_gaps(fits, min_races=3, se_level=0.8)
        assert set(gaps) == {(2, 3), (3, 4)}
        assert gaps[(2, 3)].season_mean == pytest.approx(-0.3, abs=0.01)
        assert gaps[(3, 4)].season_mean == pytest.approx(-0.3, abs=0.01)
        race = gaps[(3, 4)].for_round(2)
        assert race is not None and (race.harder, race.softer) == (M, S)

    def test_noisy_inverted_race_moves_towards_the_season(self) -> None:
        fits = [
            _fit(1, {M: -0.30, S: -0.60}, draw_sd=0.01),
            _fit(2, {M: -0.32, S: -0.62}, draw_sd=0.01),
            _fit(3, {M: -0.28, S: -0.58}, draw_sd=0.01),
            _fit(4, {M: 0.34, S: -0.27}, draw_sd=0.5),  # noisy, inverted
        ]
        gap = pool_gaps(fits, min_races=3, se_level=0.8)[(2, 3)].for_round(4)
        assert gap is not None
        assert gap.gap == pytest.approx(0.34)
        assert gap.weight < 0.2
        assert gap.pooled < 0  # back in the physical order

    def test_too_few_races_are_not_pooled(self) -> None:
        gaps = pool_gaps([_fit(1, {M: 0.2, S: -0.1})], min_races=3, se_level=0.8)
        g = gaps[(2, 3)]
        assert not g.pooled
        assert g.races[0].pooled == pytest.approx(0.2)

    def test_refuses_to_mix_seasons(self) -> None:
        with pytest.raises(ValueError, match="never pool across seasons"):
            pool_gaps([_fit(1, {}), _fit(2, {}, season=2026)], min_races=2, se_level=0.8)

    def test_unknown_c_number_left_out(self) -> None:
        fit = make_fit(compounds=(H, M), offsets={M: -0.2}, draw_sd=0.02, c_numbers={H: 2, M: None})
        assert pool_gaps([fit], min_races=2, se_level=0.8) == {}

    def test_a_missing_middle_compound_pairs_the_outer_two(self) -> None:
        fit = make_fit(compounds=(H, S), offsets={S: -0.5}, draw_sd=0.02, c_numbers={H: 2, S: 4})
        assert adjacent_pairs(fit) == [(1, H, S)]
        assert set(pool_gaps([fit], min_races=2, se_level=0.8)) == {(2, 4)}


def test_shrink_gap_draws_centre_and_spread() -> None:
    draws = np.random.default_rng(0).normal(0.3, 0.2, 5000)
    gap = RaceGap(1, M, S, 0.3, 0.2, 0.1, -0.25, 0.05)
    out = shrink_gap_draws(draws, gap)
    assert out.mean() == pytest.approx(-0.25, abs=1e-9)
    assert out.std() == pytest.approx(draws.std() * 0.25)


# ---------------------------------------------------------------------------
# adjust_offsets / build_race_model
# ---------------------------------------------------------------------------


def _season(fits: list) -> SeasonDeg:  # type: ignore[type-arg]
    return SeasonDeg(2024, tuple(f.round for f in fits), -0.05, {}, dict(pool_gaps(fits, 3, 0.8)))


class TestAdjustOffsets:
    fits = [
        _fit(1, {M: -0.30, S: -0.60}, draw_sd=0.01),
        _fit(2, {M: -0.32, S: -0.62}, draw_sd=0.01),
        _fit(3, {M: -0.28, S: -0.58}, draw_sd=0.01),
        _fit(4, {M: 0.34, S: -0.27}, draw_sd=0.5),
    ]

    def test_both_off_is_the_raw_fit(self) -> None:
        fit = self.fits[3]
        raw = offset_draws(fit)
        adj = adjust_offsets(fit, raw, _season(self.fits), pool=False, guard=False)
        np.testing.assert_array_equal(adj.offset, raw)
        assert adj.source == "gaps: race only (pooling off); order guard off"
        assert adj.guard_share == {}

    def test_pooling_fixes_the_noisy_race(self) -> None:
        fit = self.fits[3]
        adj = adjust_offsets(fit, offset_draws(fit), _season(self.fits), pool=True, guard=False)
        assert adj.offset[:, 1].mean() < 0  # MEDIUM faster than HARD when fresh again
        assert "gaps pooled: MEDIUM vs HARD" in adj.source
        assert adj.offset[:, 0].tolist() == [0.0] * fit.draws.shape[0]

    def test_guard_alone_orders_every_draw(self) -> None:
        fit = self.fits[3]
        adj = adjust_offsets(fit, offset_draws(fit), None, pool=False, guard=True)
        assert np.all(np.diff(adj.offset, axis=1) <= 1e-9)
        assert adj.guard_share[M] > 0.5
        assert "order guard changed MEDIUM" in adj.source

    def test_pool_without_season_gaps_says_so(self) -> None:
        fit = self.fits[0]
        adj = adjust_offsets(fit, offset_draws(fit), None, pool=True, guard=False)
        assert adj.source.startswith("gaps: race only (no season gaps to pool with)")


class TestRaceModelIntegration:
    def test_inverted_race_is_flagged_and_reported(self) -> None:
        fit = make_fit(compounds=(H, M), offsets={M: 0.34}, c_numbers={H: 1, M: 2}, n_draws=50)
        race = _build(fit=fit, cfg=ON)
        assert "offset_order_guard:MEDIUM:1.00" in race.flags
        assert race.offset_guard[M] == 1.0
        assert np.all(race.lap.offset[:, 1] == 0.0)

    def test_switches_off_keep_the_raw_offsets(self) -> None:
        fit = make_fit(compounds=(H, M), offsets={M: 0.34}, c_numbers={H: 1, M: 2}, n_draws=50)
        cfg = Settings(sim_pool_offsets=False, sim_offset_order_guard=False)
        race = _build(fit=fit, cfg=cfg)
        assert not any(f.startswith("offset_order_guard") for f in race.flags)
        assert np.all(race.lap.offset[:, 1] == pytest.approx(0.34))

    def test_physical_race_is_not_flagged(self) -> None:
        fit = make_fit(compounds=(H, M), offsets={M: -0.3}, c_numbers={H: 1, M: 2}, n_draws=50)
        race = _build(fit=fit, cfg=ON)
        assert race.offset_guard == {H: 0.0, M: 0.0}
        assert "order guard: no change" in race.offset_source


# ---------------------------------------------------------------------------
# QA additions: invariants and edge cases of the soft-bias fix
# ---------------------------------------------------------------------------


@settings(max_examples=200, deadline=None)
@given(
    arrays(
        np.float64,
        st.tuples(st.integers(1, 10), st.integers(2, 3)),
        elements=st.floats(-2, 2, allow_nan=False),
    )
)
def test_guard_matches_isotonic_regression_oracle(raw: np.ndarray) -> None:
    # The guard must equal the least-squares projection onto
    # 0 >= o_1 >= o_2 (reference fixed): sklearn's bounded isotonic fit of the
    # non-reference offsets is the oracle.
    from sklearn.isotonic import IsotonicRegression

    raw = raw - raw[:, :1]
    out, _ = order_guard(raw)
    x = np.arange(raw.shape[1] - 1, dtype=np.float64)
    for row_in, row_out in zip(raw, out, strict=True):
        iso = IsotonicRegression(increasing=False, y_max=0.0).fit_transform(x, row_in[1:])
        np.testing.assert_allclose(row_out, [0.0, *iso], atol=1e-9)


def test_guard_never_moves_a_compound_that_was_in_order() -> None:
    # Only HARD/MEDIUM are out of order: SOFT keeps its -0.3 (QA 2026-11-27;
    # the unanchored version widened it to -0.4, favouring the soft).
    out, moved = order_guard(np.array([[0.0, 0.2, -0.3]]))
    np.testing.assert_allclose(out, [[0.0, 0.0, -0.3]])
    assert moved.tolist() == [0.0, 1.0, 0.0]


def test_single_compound_is_a_no_op() -> None:
    fit = make_fit(compounds=(H,), offsets={}, draw_sd=0.02, n_draws=30, c_numbers={H: 2})
    raw = offset_draws(fit)
    assert raw.shape == (30, 1)
    out, moved = order_guard(raw)
    np.testing.assert_array_equal(out, raw)
    assert moved.tolist() == [0.0]
    assert adjacent_pairs(fit) == []
    assert pool_gaps([fit], min_races=2, se_level=0.8) == {}


def test_nan_draws_pass_through_the_guard_and_are_refused_by_the_build() -> None:
    from dataclasses import replace

    from tyresim.sim.race import RaceModelError

    offsets = np.array([[0.0, np.nan, -0.2], [0.0, 0.3, -0.1]])
    out, moved = order_guard(offsets)
    assert np.isnan(out[0, 1])  # left for _require_finite to refuse
    np.testing.assert_allclose(out[1], [0.0, 0.0, -0.1])  # SOFT was in order: untouched
    assert moved.tolist() == [0.0, 0.5, 0.0]

    fit = make_fit(compounds=(H, M), offsets={M: -0.3}, c_numbers={H: 1, M: 2}, n_draws=10)
    draws = fit.draws.copy()
    draws[0, fit.spec.param_names.index(f"offset:{M}")] = np.nan
    with pytest.raises(RaceModelError):
        _build(fit=replace(fit, draws=draws))


def test_unpooled_middle_gap_keeps_its_raw_draws_cumulatively() -> None:
    # HARD->MEDIUM is pooled, MEDIUM->SOFT has no season value: SOFT must keep
    # its race gap to MEDIUM draw by draw, i.e. follow MEDIUM's move.
    fits = TestAdjustOffsets.fits
    season = _season(fits)
    gaps = {k: v for k, v in season.gaps.items() if k == (2, 3)}
    season_one = SeasonDeg(2024, season.rounds, -0.05, {}, gaps)
    fit = fits[3]
    raw = offset_draws(fit)
    out = adjust_offsets(fit, raw, season_one, pool=True, guard=False).offset
    np.testing.assert_allclose(out[:, 2] - out[:, 1], raw[:, 2] - raw[:, 1], atol=1e-12)
    np.testing.assert_allclose(
        out[:, 1], shrink_gap_draws(raw[:, 1] - raw[:, 0], gaps[(2, 3)].for_round(4)), atol=1e-12
    )
    # The reverse: MEDIUM->SOFT pooled, HARD->MEDIUM race only.
    gaps2 = {k: v for k, v in season.gaps.items() if k == (3, 4)}
    out2 = adjust_offsets(
        fit, raw, SeasonDeg(2024, season.rounds, -0.05, {}, gaps2), pool=True, guard=False
    ).offset
    np.testing.assert_allclose(out2[:, 1], raw[:, 1], atol=1e-12)
    np.testing.assert_allclose(
        out2[:, 2] - out2[:, 1],
        shrink_gap_draws(raw[:, 2] - raw[:, 1], gaps2[(3, 4)].for_round(4)),
        atol=1e-12,
    )


def test_unpooled_pair_is_not_applied() -> None:
    # A pair seen at fewer than min_races races (pooled=False) keeps the raw gap.
    fits = TestAdjustOffsets.fits[:2]
    season = SeasonDeg(2024, (1, 2), -0.05, {}, dict(pool_gaps(fits, 3, 0.8)))
    assert all(not g.pooled for g in season.gaps.values())
    raw = offset_draws(fits[0])
    adj = adjust_offsets(fits[0], raw, season, pool=True, guard=False)
    np.testing.assert_allclose(adj.offset, raw, atol=1e-12)
    assert adj.source.startswith("gaps: race only;")


def test_guarded_mean_model_is_ordered() -> None:
    # The deterministic screen uses LapModel.mean(): a mean of ordered draws
    # is ordered, so the screen never sees a softer compound slower when new.
    fit = _fit(9, {M: 0.2, S: 0.1}, draw_sd=0.4)
    race = _build(fit=fit, cfg=ON)
    mean_offset = race.lap.mean().offset[0]
    assert np.all(np.diff(mean_offset) <= 1e-12)
    assert mean_offset[0] == 0.0


def test_constant_offset_shift_never_changes_plan_ranking() -> None:
    # The re-anchoring claim: adding the same constant to every compound's
    # offset (per draw) shifts every plan's time equally, in the screen and in
    # every simulated race (SC laps carry no tyre term; green laps are common).
    from dataclasses import replace

    from tests.strategy_helpers import make_race_model
    from tyresim.sim.engine import draw_race, expected_times, simulate
    from tyresim.sim.strategy import generate

    race = make_race_model(n_laps=40, sc_rate=0.05, vsc_rate=0.05, pit_se=0.5, pit_sigma=0.5)
    plans = generate(40, race.compounds, max_stops=2, min_stint=5, caps=race.caps)
    shift = np.random.default_rng(3).normal(0, 0.4, (race.lap.n_draws, 1))
    shifted = replace(race, lap=replace(race.lap, offset=race.lap.offset + shift))

    e0, e1 = expected_times(race, plans), expected_times(shifted, plans)
    np.testing.assert_allclose(e1 - e0, (e1 - e0)[0], atol=1e-6)
    # Same order up to float ties (many plans tie exactly in the screen).
    shift_total = float((e1 - e0)[0])
    assert np.array_equal(
        np.argsort(np.round(e0, 6), kind="stable"),
        np.argsort(np.round(e1 - shift_total, 6), kind="stable"),
    )

    draws = draw_race(race, 500, seed=11)
    t0, t1 = simulate(race, plans, draws), simulate(shifted, plans, draws)
    diff = t1 - t0  # (plans, sims): identical across plans in every sim
    np.testing.assert_allclose(diff, np.broadcast_to(diff[:1], diff.shape), atol=1e-6)


class TestInvertedSeasonGap:
    """A pair whose season average is inverted is not pooled, and is flagged."""

    fits = [
        _fit(1, {M: 0.10, S: -0.40}, draw_sd=0.01),
        _fit(2, {M: 0.12, S: -0.38}, draw_sd=0.01),
        _fit(3, {M: -0.20, S: -0.70}, draw_sd=0.01),  # in order, but the average isn't
    ]

    def test_inverted_average_is_detected(self) -> None:
        gaps = pool_gaps(self.fits, 3, 0.8)
        assert gaps[(2, 3)].inverted
        assert not gaps[(3, 4)].inverted

    def test_race_keeps_its_own_gap_for_the_inverted_pair(self) -> None:
        fit = self.fits[2]
        raw = offset_draws(fit)
        adj = adjust_offsets(fit, raw, _season(self.fits), pool=True, guard=False)
        np.testing.assert_allclose(adj.offset[:, 1], raw[:, 1])  # MEDIUM vs HARD untouched
        assert adj.inverted_pairs == ("C2->C3",)
        assert "not pooled (season average inverted): C2->C3" in adj.source

    def test_flag_reaches_the_race_model(self) -> None:
        fits = [
            make_fit(
                compounds=(H, M),
                offsets={M: g},
                c_numbers={H: 1, M: 2},
                n_draws=50,
                draw_sd=0.01,
                round_num=r,
                seed=r,
            )
            for r, g in ((1, 0.2), (2, 0.25), (3, -0.1))
        ]
        season = SeasonDeg(2024, (1, 2, 3), -0.05, {}, dict(pool_gaps(fits, 3, 0.8)))
        race = _build(fit=fits[2], season_deg=season, cfg=ON)
        assert "season_gap_inverted:C1->C2" in race.flags


def test_guard_ignores_a_compound_left_out_of_the_search() -> None:
    # HARD has no stint cap: it is excluded, and its inverted gap to MEDIUM
    # must not move MEDIUM/SOFT (QA 2026-11-27).
    fit = make_fit(compounds=(H, M, S), offsets={M: 0.4, S: -0.2}, c_numbers=C, n_draws=20)
    raw = offset_draws(fit)
    adj = adjust_offsets(fit, raw, None, pool=False, guard=True, searched=(M, S))
    np.testing.assert_allclose(adj.offset, raw)  # M -> S is already in order
    assert H not in adj.guard_share


def test_guard_on_a_subset_anchors_on_the_hardest_searched_compound() -> None:
    # HARD is left out of the search; SOFT fitted slower than MEDIUM must be
    # pulled to MEDIUM (the hardest searched), with HARD and MEDIUM untouched.
    fit = make_fit(compounds=(H, M, S), offsets={M: 0.4, S: 0.6}, c_numbers=C, n_draws=20)
    raw = offset_draws(fit)
    adj = adjust_offsets(fit, raw, None, pool=False, guard=True, searched=(M, S))
    np.testing.assert_allclose(adj.offset[:, :2], raw[:, :2])
    np.testing.assert_allclose(adj.offset[:, 2], adj.offset[:, 1])
    assert adj.guard_share == {M: 0.0, S: 1.0}


def test_guard_with_no_searched_compound_says_so() -> None:
    fit = make_fit(compounds=(H, M), offsets={M: 0.4}, c_numbers={H: 1, M: 2}, n_draws=20)
    adj = adjust_offsets(fit, offset_draws(fit), None, pool=False, guard=True, searched=())
    assert "no searched compound" in adj.source


def test_zero_width_gap_interval_is_left_out_not_fatal() -> None:
    fits = [_fit(r, {M: -0.3, S: -0.6}, draw_sd=0.0) for r in (1, 2, 3)]
    assert pool_gaps(fits, min_races=3, se_level=0.8) == {}


def test_fix_is_off_by_default() -> None:
    # Owner decision 2026-11-27 after the backtest (ADR 0010).
    cfg = Settings()
    assert not cfg.sim_pool_offsets and not cfg.sim_offset_order_guard
    fit = make_fit(compounds=(H, M), offsets={M: 0.34}, c_numbers={H: 1, M: 2}, n_draws=20)
    race = _build(fit=fit)
    assert np.all(race.lap.offset[:, 1] == pytest.approx(0.34))
    assert race.offset_source == "gaps: race only (pooling off); order guard off"
