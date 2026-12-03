"""
Pit loss: how much race time a pit stop costs, per race (PROJECT_SPEC §7.2).

Plain-language why: a stop costs the drive through the pit lane at the
speed limit (instead of racing past it at full speed), plus the time
stationary while the tyres are changed, plus a slow out-lap on cold tyres.
Pit lanes differ (Spa costs ~19-21 s, Imola ~28 s),
so the cost is measured for each race from its own stops, never hardcoded.

How a stop is measured (ADR 0009):

  green stop:    loss = (in-lap + out-lap) - (model in-lap + model out-lap)

where the model laps are the race's degradation model's lap times for that
car on those two laps (its pace, the fuel load on that lap, the old tyre's
age and compound on the in-lap, the new set on the out-lap) as if no stop
happened. That is the spec's "reference clean lap, fuel-corrected" taken all
the way: it also corrects for the tyre age resetting and the compound
changing at the stop. It is exactly the quantity the simulator adds on top
of its own modelled laps, so measurement and simulation agree by design.

  stop under SC/VSC:  loss = (the car's laps from the in-lap to the end
                       of the neutralisation) - (the median laps of the
                       cars that didn't pit in it, on the same laps)

because under a neutralisation the choice is "pit now or stay out", and
everyone's laps are slow, so a green-pace reference would be meaningless.

Per race: the median and spread of green losses (the core). Per season,
computed when a simulation is set up and always leaving out the race being
simulated: the slow-stop tail (a mixture: P(slow stop) and an exponential
excess) and how much cheaper a stop is under SC and under VSC. Each season
number records whether it came from data or from the config fallback.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING

import numpy as np
import numpy.typing as npt

from tyresim.data.clean import (
    NEUTRAL_RED,
    NEUTRAL_SC,
    NEUTRAL_VSC,
    lap_neutral_kind,
)
from tyresim.features.race_facts import tyre_stops
from tyresim.models.degradation import PhysicsFlag, normal_lap_time

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    import pandas as pd

    from tyresim.config import Settings
    from tyresim.data.clean import Neutralisation
    from tyresim.features.race_facts import RaceFacts
    from tyresim.models.degradation import DegFit

FloatArray = npt.NDArray[np.float64]

# pit-2: implausible green stops dropped; ordinary-stop spread from non-slow stops.
PIT_LOSS_VERSION = "pit-2"
GREEN = "GREEN"

# For normally distributed data the interquartile range is 1.349 sigma, so
# IQR / 1.349 estimates sigma without letting slow stops inflate it.
IQR_TO_SIGMA = 1.349
# The sample median's standard error is sqrt(pi / 2) = 1.2533 times the mean's.
MEDIAN_SE_FACTOR = math.sqrt(math.pi / 2.0)


@dataclass(frozen=True)
class StopSample:
    """One measured pit stop."""

    driver_number: int
    in_lap: int
    kind: str  # GREEN, VSC or SC: the in-lap's status (GREEN only if both laps are green)
    loss_s: float
    in_compound: str
    out_compound: str
    lane_s: float | None  # OpenF1's pit-lane time (entry to exit), for the cross-check


@dataclass(frozen=True)
class StopCounts:
    """What happened to every tyre stop (each counted once, first reason wins)."""

    total: int = 0  # tyre-change stops in the real strategies
    unconfirmed: int = 0  # no out-lap marker at the stint boundary: the lap may be wrong
    lap1: int = 0  # stopped at the end of the standing-start lap
    red_flag: int = 0  # the car came in under a red flag: not a racing stop
    mixed_status: int = 0  # in-lap green but out-lap neutralised: neither kind of stop
    missing_time: int = 0  # in- or out-lap has no lap time
    not_in_model: int = 0  # green stop by a car or onto a compound the model didn't fit
    no_reference: int = 0  # too few cars stayed out to measure a stop under SC/VSC
    # green stop under pit_loss_min_s, or more than pit_sample_max_excess_s above
    # the race median: a garage visit, a repair, a mis-timed lap, not a strategy stop
    implausible: int = 0
    measured: int = 0


@dataclass(frozen=True)
class PitLossModel:
    """Pit loss at one race: every measured stop and the green-stop core."""

    season: int
    round: int
    race_name: str
    samples: tuple[StopSample, ...]
    counts: StopCounts
    min_green_stops: int
    # A green stop more than this above the median is a slow stop: it belongs to
    # the season's slow-stop tail, not to this race's ordinary-stop spread.
    slow_threshold_s: float = 3.0
    version: str = PIT_LOSS_VERSION
    flags: tuple[PhysicsFlag, ...] = field(default=())

    def losses(self, kind: str) -> FloatArray:
        out: FloatArray = np.array(
            [s.loss_s for s in self.samples if s.kind == kind], dtype=np.float64
        )
        return out

    @property
    def n_green(self) -> int:
        return int(self.losses(GREEN).size)

    @property
    def usable(self) -> bool:
        """Enough green stops for this race's own core distribution."""
        return self.n_green >= self.min_green_stops

    @property
    def green_median(self) -> float:
        g = self.losses(GREEN)
        return float(np.median(g)) if g.size else float("nan")

    @property
    def green_quartiles(self) -> tuple[float, float]:
        g = self.losses(GREEN)
        if not g.size:
            return float("nan"), float("nan")
        q1, q3 = np.quantile(g, [0.25, 0.75])
        return float(q1), float(q3)

    @property
    def green_sigma(self) -> float:
        """Robust spread of an *ordinary* stop: IQR / 1.349 of the non-slow stops.

        Slow stops (more than slow_threshold_s above the median) are drawn
        from the season's slow-stop tail in the simulator; counting them here
        as well would count them twice and, at a race with few stops, blow up
        the spread (2026 Australia: counting its slow stops would make sigma ~6 s
        instead of 2.8 s).
        """
        g = self.losses(GREEN)
        if not g.size:
            return float("nan")
        core = g[g <= np.median(g) + self.slow_threshold_s]
        q1, q3 = np.quantile(core if core.size >= 2 else g, [0.25, 0.75])
        return float(q3 - q1) / IQR_TO_SIGMA

    @property
    def green_median_se(self) -> float:
        """Standard error of the median green loss: sqrt(pi/2) sigma / sqrt(n).

        With 5 stops this is ~0.56 sigma. The simulator samples the race's
        median from it, so a race measured from few stops gets a wider,
        honest spread rather than false precision.
        """
        n = self.n_green
        return MEDIAN_SE_FACTOR * self.green_sigma / math.sqrt(n) if n else float("nan")

    @property
    def lane_median(self) -> float:
        """Median OpenF1 pit-lane time of the green stops (cross-check only)."""
        lanes = [s.lane_s for s in self.samples if s.kind == GREEN and s.lane_s is not None]
        return float(np.median(lanes)) if lanes else float("nan")


# ---------------------------------------------------------------------------
# Measuring one race
# ---------------------------------------------------------------------------


def _racing_laps(clean: pd.DataFrame) -> dict[int, dict[int, float]]:
    """Per lap number: {driver: lap time} for laps that aren't pit laps."""
    racing = clean[~clean["flag_inlap"] & ~clean["flag_outlap"] & clean["lap_time_s"].notna()]
    out: dict[int, dict[int, float]] = {}
    for d, n, t in zip(
        racing["driver_number"], racing["lap_number"], racing["lap_time_s"], strict=True
    ):
        out.setdefault(int(n), {})[int(d)] = float(t)
    return out


def _stay_out_reference(
    racing: dict[int, dict[int, float]], laps: range, pitted: set[int], min_cars: int
) -> float | None:
    """Sum over `laps` of the median lap of cars that didn't pit in that
    period, or None if any lap has fewer than `min_cars` such cars.

    Cars that pitted in the same neutralisation are left out of the
    reference on every lap: on the laps after their stop they are catching
    the train back up, which is exactly what is being measured.
    """
    total = 0.0
    for lap in laps:
        times = [t for d, t in racing.get(lap, {}).items() if d not in pitted]
        if len(times) < min_cars:
            return None
        total += float(np.median(times))
    return total


def _lane_times(pits: pd.DataFrame) -> dict[tuple[int, int], float]:
    """OpenF1 pit-lane time per (driver, in-lap); /pit is used only for this."""
    lane = pits["lane_duration_s"].fillna(pits["pit_duration_s"])
    keep = lane.notna()
    return {
        (int(d), int(n)): float(t)
        for d, n, t in zip(
            pits.loc[keep, "driver_number"], pits.loc[keep, "lap_number"], lane[keep], strict=True
        )
    }


def stop_kind(in_lap_status: str | None, out_lap_status: str | None) -> str | None:
    """GREEN, VSC or SC for a stop, or None if it is neither.

    A stop is cheap when the car enters the pits while the field is slowed,
    so the in-lap's status decides (an in-lap overlaps a window when the
    neutralisation began before the car reached the line in the pit lane).
    A green in-lap with a neutralised out-lap paid the full green cost but
    then rejoined a slowed field: it is neither a green nor a cheap stop
    (None). A red flag on either lap makes it not a racing stop (None).
    """
    if NEUTRAL_RED in (in_lap_status, out_lap_status):
        return None
    if in_lap_status in (NEUTRAL_SC, NEUTRAL_VSC):
        return in_lap_status
    return GREEN if out_lap_status is None else None


def _neutral_window_end(facts: RaceFacts, in_lap: int) -> int:
    """Last lap of the SC/VSC period the in-lap falls in (at least in_lap + 1)."""
    ends = [
        e.end_lap
        for e in facts.sc_events
        if e.kind != NEUTRAL_RED and e.start_lap <= in_lap <= e.end_lap
    ]
    return max([in_lap + 1, *ends])


def measure_stops(
    clean: pd.DataFrame,
    facts: RaceFacts,
    pits: pd.DataFrame,
    periods: Sequence[Neutralisation],
    fit: DegFit,
    cfg: Settings,
) -> tuple[tuple[StopSample, ...], StopCounts]:
    """Measure every tyre-change stop of one race. See the module docstring.

    Stops are the stint boundaries of the race's real strategies, already
    snapped to OpenF1's out-lap marker (the one source that is consistently
    right); a boundary no marker confirms is left out.

    Under a Safety Car the field bunches up behind it, so a car that pitted
    catches the train back on the following neutralised laps. A stop under
    SC/VSC is therefore measured from the in-lap to the end of the
    neutralisation, against the median of the cars that stayed out on the
    same laps. Single races give noisy values (few cars stay out, lapped
    cars' laps don't line up with the leader's); the simulator only uses
    the season's median ratio (neutral_multipliers).
    """
    kinds = lap_neutral_kind(clean, list(periods), end_pad_s=cfg.track_status_end_pad_s)
    keys = list(
        zip(clean["driver_number"].astype(int), clean["lap_number"].astype(int), strict=True)
    )
    lap_time = dict(zip(keys, clean["lap_time_s"].astype(float), strict=True))
    lap_kind = dict(zip(keys, kinds, strict=True))
    racing = _racing_laps(clean)
    lanes = _lane_times(pits)
    spec, params = fit.spec, fit.params
    stops = tyre_stops(facts.strategies)

    counts: dict[str, int] = {}
    samples: list[StopSample] = []

    def tally(reason: str) -> None:
        counts[reason] = counts.get(reason, 0) + 1

    for stop in stops:
        tally("total")
        driver, n = stop.driver_number, stop.in_lap
        if not stop.confirmed:
            tally("unconfirmed")
            continue
        if n <= 1:
            tally("lap1")
            continue
        s_in, s_out = lap_kind.get((driver, n)), lap_kind.get((driver, n + 1))
        kind = stop_kind(s_in, s_out)
        if kind is None:
            tally("red_flag" if NEUTRAL_RED in (s_in, s_out) else "mixed_status")
            continue
        t_in, t_out = lap_time.get((driver, n), math.nan), lap_time.get((driver, n + 1), math.nan)
        if math.isnan(t_in) or math.isnan(t_out):
            tally("missing_time")
            continue
        c_in, c_out = str(stop.old.compound), str(stop.new.compound)
        if kind == GREEN:
            if (
                driver not in spec.drivers
                or c_in not in spec.compounds
                or c_out not in spec.compounds
            ):
                tally("not_in_model")
                continue
            lis_in = n - stop.old.lap_start
            ref = normal_lap_time(
                spec,
                params,
                driver=driver,
                lap_number=n,
                compound=c_in,
                tyre_age=stop.old.tyre_age_at_start + lis_in,
                laps_in_stint=lis_in,
                stint=stop.old_index,
            ) + normal_lap_time(
                spec,
                params,
                driver=driver,
                lap_number=n + 1,
                compound=c_out,
                tyre_age=stop.new.tyre_age_at_start,
                laps_in_stint=0,
                stint=stop.new_index,
            )
            own = t_in + t_out
        else:
            window = range(n, _neutral_window_end(facts, n) + 1)
            pitted = {s.driver_number for s in stops if s.in_lap in window}
            stay_out = _stay_out_reference(racing, window, pitted, cfg.pit_field_ref_min_cars)
            own_laps = [lap_time.get((driver, lap), math.nan) for lap in window]
            if stay_out is None:
                tally("no_reference")
                continue
            if any(math.isnan(t) for t in own_laps):
                tally("missing_time")
                continue
            ref = stay_out
            own = sum(own_laps)
        samples.append(
            StopSample(
                driver_number=driver,
                in_lap=n,
                kind=kind,
                loss_s=round(own - ref, 6),
                in_compound=c_in,
                out_compound=c_out,
                lane_s=lanes.get((driver, n)),
            )
        )
        tally("measured")
    samples = _drop_implausible(samples, cfg, tally)
    counts["measured"] = len(samples)
    return tuple(samples), StopCounts(**counts)


def _drop_implausible(
    samples: list[StopSample], cfg: Settings, tally: Callable[[str], None]
) -> list[StopSample]:
    """Remove green stops no strategy would plan for.

    Below pit_loss_min_s is physically impossible (2026 Mexico City in-lap 3:
    6.5 s); more than pit_sample_max_excess_s above the race median is a
    garage visit or repair (2026 Australia: 1091 s). Penalty stops and
    wheel-gun problems (anything up to pit_sample_max_excess_s above the
    median) stay in, for the slow-stop tail.
    The median used here is the raw one, which a few such stops can't move.
    """
    green = [s.loss_s for s in samples if s.kind == GREEN]
    if not green:
        return samples
    ceiling = float(np.median(green)) + cfg.pit_sample_max_excess_s
    kept: list[StopSample] = []
    for s in samples:
        if s.kind == GREEN and not cfg.pit_loss_min_s <= s.loss_s <= ceiling:
            tally("implausible")
        else:
            kept.append(s)
    return kept


def fit_pit_loss(
    clean: pd.DataFrame,
    facts: RaceFacts,
    pits: pd.DataFrame,
    periods: Sequence[Neutralisation],
    fit: DegFit,
    cfg: Settings,
) -> PitLossModel:
    """Measure one race's stops and flag a core that looks physically wrong."""
    samples, counts = measure_stops(clean, facts, pits, periods, fit, cfg)
    model = PitLossModel(
        season=fit.season,
        round=fit.round,
        race_name=fit.race_name,
        samples=samples,
        counts=counts,
        min_green_stops=cfg.pit_min_green_stops,
        slow_threshold_s=cfg.slow_stop_threshold_s,
    )
    return replace(model, flags=pit_flags(model, cfg))


def pit_flags(model: PitLossModel, cfg: Settings) -> tuple[PhysicsFlag, ...]:
    """CLAUDE.md hard rule 10: pit loss outside 10-40 s, or too few stops."""
    flags: list[PhysicsFlag] = []
    if not model.usable:
        flags.append(
            PhysicsFlag(
                "pit_too_few_green_stops",
                f"only {model.n_green} measurable green stops (need {model.min_green_stops}); "
                "race can't be optimised",
            )
        )
    med = model.green_median
    if not math.isnan(med) and not cfg.pit_loss_min_s <= med <= cfg.pit_loss_max_s:
        flags.append(
            PhysicsFlag(
                "pit_loss_out_of_range",
                f"median green pit loss {med:.1f} s outside "
                f"[{cfg.pit_loss_min_s:g}, {cfg.pit_loss_max_s:g}] s",
            )
        )
    return tuple(flags)


# ---------------------------------------------------------------------------
# Season-level pieces (always leave out the race being simulated)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class SlowStopTail:
    """P(slow stop) and the slow stop's extra time beyond the threshold.

    A slow stop costs threshold + Exp(mean_excess_s) more than an ordinary
    one (a wheel-gun problem, an unsafe-release hold, a served penalty).
    """

    p_slow: float
    mean_excess_s: float
    threshold_s: float
    n_stops: int
    n_slow: int
    source: str


@dataclass(frozen=True)
class NeutralMultiplier:
    """Pit loss under a SC or VSC as a fraction of the race's green loss."""

    kind: str
    value: float
    n_stops: int
    source: str


def pit_model_problem(model: PitLossModel, cfg: Settings) -> str | None:
    """Why the current code and config can't use this model, or None.

    Checked against the *current* settings, not the ones stored at fit time:
    too few green stops, a median outside pit_loss_min_s..max_s, or a model
    built by another version or with another slow-stop threshold (the race
    core and the season tail must split stops the same way).
    """
    if model.version != PIT_LOSS_VERSION or model.slow_threshold_s != cfg.slow_stop_threshold_s:
        return (
            f"pit-loss model built with other settings (version {model.version}, slow-stop "
            f"threshold {model.slow_threshold_s:g} s); run `tyresim fit --models pit`"
        )
    if model.n_green < cfg.pit_min_green_stops:
        return (
            f"only {model.n_green} measurable green-flag stops (need {cfg.pit_min_green_stops}), "
            "so its pit loss isn't known; most stops were made under a Safety Car or red flag"
        )
    median = model.green_median
    if not cfg.pit_loss_min_s <= median <= cfg.pit_loss_max_s:
        return (
            f"median pit loss {median:.1f} s is outside "
            f"[{cfg.pit_loss_min_s:g}, {cfg.pit_loss_max_s:g}] s; check the stops before simulating"
        )
    return None


def _others(
    models: Sequence[PitLossModel], cfg: Settings, exclude: tuple[int, int] | None
) -> tuple[list[PitLossModel], int]:
    """Other races whose pit model the simulator itself would accept, and how
    many were left out (a refused model must not shape other races' numbers)."""
    rest = [m for m in models if (m.season, m.round) != exclude]
    good = [m for m in rest if pit_model_problem(m, cfg) is None]
    return good, len(rest) - len(good)


def slow_stop_tail(
    models: Sequence[PitLossModel], cfg: Settings, exclude: tuple[int, int] | None
) -> SlowStopTail:
    """The season's slow-stop mixture from green stops at the other races.

    A stop is slow when it is more than slow_stop_threshold_s above its own
    race's median. The excess beyond the threshold is treated as
    exponential; its mean is estimated from the median excess (median =
    mean x ln 2), which a single stop with a broken front wing can't drag.
    """
    others, skipped = _others(models, cfg, exclude)
    residuals = np.concatenate([m.losses(GREEN) - m.green_median for m in others] or [np.empty(0)])
    left_out = f"; {skipped} race(s) left out" if skipped else ""
    thr = cfg.slow_stop_threshold_s
    slow = residuals[residuals > thr]
    if slow.size >= cfg.pit_tail_min_slow_stops:
        return SlowStopTail(
            p_slow=float(slow.size / residuals.size),
            mean_excess_s=float(np.median(slow - thr) / math.log(2.0)),
            threshold_s=thr,
            n_stops=int(residuals.size),
            n_slow=int(slow.size),
            source=f"data (n={residuals.size} stops, {slow.size} slow{left_out})",
        )
    return SlowStopTail(
        p_slow=cfg.p_slow_stop,
        mean_excess_s=cfg.slow_stop_extra_s_mean,
        threshold_s=thr,
        n_stops=int(residuals.size),
        n_slow=int(slow.size),
        source=(
            f"config (only {slow.size} slow stops; need {cfg.pit_tail_min_slow_stops}{left_out})"
        ),
    )


def neutral_multipliers(
    models: Sequence[PitLossModel], cfg: Settings, exclude: tuple[int, int] | None
) -> dict[str, NeutralMultiplier]:
    """How much a stop under SC / VSC costs relative to a green stop.

    Each stop's loss is divided by its own race's green median (pit lanes
    differ, the ratio travels better); the season value is the median ratio
    over the other races. Too few stops of a kind: the config fallback.
    """
    others, _ = _others(models, cfg, exclude)
    fallback = {NEUTRAL_SC: cfg.sc_pit_loss_multiplier, NEUTRAL_VSC: cfg.vsc_pit_loss_multiplier}
    out: dict[str, NeutralMultiplier] = {}
    for kind in (NEUTRAL_SC, NEUTRAL_VSC):
        ratios = np.concatenate([m.losses(kind) / m.green_median for m in others] or [np.empty(0)])
        measured = f"measured median {np.median(ratios):.2f}" if ratios.size else "none measured"
        if kind == NEUTRAL_SC and not cfg.sc_pit_loss_from_data:
            # See sc_pit_loss_from_data in configs/default.yaml: lap times
            # can't follow the bunching behind a Safety Car.
            out[kind] = NeutralMultiplier(
                kind,
                fallback[kind],
                int(ratios.size),
                f"config (SC not estimated from lap times; {measured}, n={ratios.size})",
            )
        elif ratios.size >= cfg.pit_neutral_min_stops and 0.0 < np.median(ratios) <= 1.0:
            value = float(np.median(ratios))
            out[kind] = NeutralMultiplier(kind, value, int(ratios.size), f"data (n={ratios.size})")
        elif ratios.size >= cfg.pit_neutral_min_stops:
            # A stop under a neutralisation can't cost nothing or more than a
            # green stop: a median outside (0, 1] is a measurement problem.
            out[kind] = NeutralMultiplier(
                kind,
                fallback[kind],
                int(ratios.size),
                f"config ({measured} outside (0, 1], n={ratios.size})",
            )
        else:
            out[kind] = NeutralMultiplier(
                kind,
                fallback[kind],
                int(ratios.size),
                f"config (only {ratios.size} stops; need {cfg.pit_neutral_min_stops})",
            )
    return out
