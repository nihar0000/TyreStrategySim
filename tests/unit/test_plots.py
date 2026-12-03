"""Strategy-page figures: they build, use the compound colours and show what they claim."""

from __future__ import annotations

import numpy as np

from tyresim.viz.plots import (
    BASELINE_COLOUR,
    COMPOUND_COLOURS,
    cumulative_gap_figure,
    distribution_figure,
    pit_window_figure,
    sc_sensitivity_figure,
)


def test_distribution_is_relative_to_the_best_median_and_marks_the_baseline() -> None:
    times = np.array([[100.0, 102.0, 104.0], [105.0, 107.0, 109.0]])
    fig = distribution_figure(times, ["M-20-H", "S-15-H"], baseline="S-15-H")
    assert [t.name for t in fig.data] == ["M-20-H", "S-15-H (baseline)"]
    np.testing.assert_allclose(fig.data[0].x, [-2.0, 0.0, 2.0])
    np.testing.assert_allclose(fig.data[1].x, [3.0, 5.0, 7.0])
    assert fig.data[1].marker.color == BASELINE_COLOUR


def test_paired_distribution_is_race_by_race_against_the_first_plan() -> None:
    times = np.array([[100.0, 200.0, 300.0], [101.0, 199.0, 303.0]])
    fig = distribution_figure(times, ["A", "B"], baseline=None, paired=True)
    np.testing.assert_allclose(fig.data[0].x, [0.0, 0.0, 0.0])
    np.testing.assert_allclose(fig.data[1].x, [1.0, -1.0, 3.0])
    assert "gap to A" in fig.layout.title.text


def test_cumulative_gap_has_one_line_per_plan() -> None:
    fig = cumulative_gap_figure({"A": np.zeros(5), "B": np.arange(5.0)}, reference="A")
    assert [t.name for t in fig.data] == ["A", "B"]
    assert list(fig.data[1].x) == [1, 2, 3, 4, 5]


def test_pit_window_figure_colours_stints_by_compound() -> None:
    plans = [
        ("M-20-H", [("MEDIUM", 20), ("HARD", 37)], [(1, 18, 23)]),
        ("S-15-H", [("SOFT", 15), ("HARD", 42)], [(1, 13, 16)]),
    ]
    fig = pit_window_figure(plans, n_laps=57)
    bars = [t for t in fig.data if t.type == "bar"]
    assert [b.marker.color for b in bars] == [
        COMPOUND_COLOURS["MEDIUM"],
        COMPOUND_COLOURS["HARD"],
        COMPOUND_COLOURS["SOFT"],
        COMPOUND_COLOURS["HARD"],
    ]
    assert [tuple(b.base) for b in bars] == [(0,), (20,), (0,), (15,)]
    windows = [t for t in fig.data if t.type == "scatter"]
    assert list(windows[0].x) == [17.5, 23.5]
    # Each legend entry appears once.
    assert sum(bool(t.showlegend) for t in fig.data) == 4


def test_sc_sensitivity_is_relative_to_each_column_best() -> None:
    fig = sc_sensitivity_figure([("A", 10.0, 20.0, 30.0), ("B", 12.0, 19.0, 35.0)])
    assert list(fig.data[0].y) == [0.0, 2.0]
    assert list(fig.data[1].y) == [1.0, 0.0]
    assert list(fig.data[2].y) == [0.0, 5.0]


def test_policy_gain_figure() -> None:
    from tyresim.viz.plots import policy_gain_figure

    fig = policy_gain_figure([("M-28-H", 0.9, 4.2, 0.21), ("S-20-H", 0.0, None, 0.0)])
    avg, when = fig.data
    assert list(avg.x) == ["M-28-H", "S-20-H"]
    assert list(avg.y) == [0.9, 0.0]
    assert list(when.y) == [4.2, 0.0]  # never reacted: drawn as 0, not missing
    assert list(when.text) == ["reacts in 21%", "reacts in 0%"]
