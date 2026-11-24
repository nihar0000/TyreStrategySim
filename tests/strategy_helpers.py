"""Hand-built fitted models with known parameters, for pit-loss and simulator tests."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np

from tyresim.features.race_facts import (
    Baseline,
    RaceFacts,
    RealStrategy,
    ScEvent,
    exposure_laps,
)
from tyresim.models.degradation import CompoundForm, DegFit, DegSpec


def make_facts(
    season: int = 2024,
    round_num: int = 1,
    *,
    venue: str | None = "test_track",
    n_laps: int = 50,
    events: Sequence[tuple[str, int, int]] = (),  # (kind, start lap, end lap)
    dry: bool = True,
    sc_ratios: Sequence[float] = (),
    vsc_ratios: Sequence[float] = (),
    strategies: Sequence[RealStrategy] = (),
    baseline: Baseline | None = None,
    stint_caps: Mapping[str, int] | None = None,
    race_name: str = "Synthetic Grand Prix",
) -> RaceFacts:
    """Race facts with chosen Safety Car events (exposure computed from them)."""
    sc_events = tuple(ScEvent(k, a, b) for k, a, b in events)
    caps = stint_caps if stint_caps is not None else {"HARD": 40, "MEDIUM": 35, "SOFT": 25}
    return RaceFacts(
        season=season,
        round=round_num,
        race_name=race_name,
        venue=venue,
        n_laps=n_laps,
        dry=dry,
        excluded=not dry,
        strategies=tuple(strategies),
        baseline=baseline,
        stint_caps=tuple(sorted(caps.items())),
        tyre_life_quantiles=tuple(sorted((c, float(v)) for c, v in caps.items())),
        sc_events=sc_events,
        exposure_laps=exposure_laps(sc_events, n_laps),
        sc_lap_ratios=tuple(sc_ratios),
        vsc_lap_ratios=tuple(vsc_ratios),
    )


def make_fit(
    *,
    compounds: Sequence[str] = ("HARD", "SOFT"),
    drivers: Sequence[int] = (1, 2, 3, 4, 5, 6),
    intercept: float = 90.0,
    gamma: float = 0.0,
    offsets: Mapping[str, float] | None = None,
    betas: Mapping[str, float] | None = None,
    driver_effects: Mapping[int, float] | None = None,
    warmups: Mapping[str, float] | None = None,
    cliffs: Mapping[str, tuple[float, float]] | None = None,  # compound -> (a*, delta)
    n_draws: int = 20,
    draw_sd: float = 0.0,
    sigma: float = 0.3,
    seed: int = 0,
    season: int = 2024,
    round_num: int = 1,
    race_name: str = "Synthetic Grand Prix",
    c_numbers: Mapping[str, int | None] | None = None,
) -> DegFit:
    """A DegFit whose parameters are exactly the arguments.

    Draws are the point estimate plus N(0, draw_sd) noise on every parameter
    (draw_sd = 0: every bootstrap draw equals the fit).
    """
    offsets = dict(offsets or {})
    betas = {c: 0.05 for c in compounds} | dict(betas or {})
    driver_effects = dict(driver_effects or {})
    warmups = dict(warmups or {})
    cliffs = dict(cliffs or {})
    forms = {
        c: CompoundForm(warmup=c in warmups, cliff_age=cliffs[c][0] if c in cliffs else None)
        for c in compounds
    }
    spec = DegSpec(tuple(compounds), tuple(drivers), forms, warmup_laps=2)
    values: dict[str, float] = {"intercept": intercept, "gamma": gamma}
    for c in compounds[1:]:
        values[f"offset:{c}"] = offsets.get(c, 0.0)
    for c in compounds:
        values[f"beta:{c}"] = betas[c]
        if c in warmups:
            values[f"warmup:{c}"] = warmups[c]
        if c in cliffs:
            values[f"cliff:{c}"] = cliffs[c][1]
    for d in drivers[1:]:
        values[f"driver:{d}"] = driver_effects.get(d, 0.0)
    params = np.array([values[n] for n in spec.param_names], dtype=np.float64)
    rng = np.random.default_rng(seed)
    draws = params + rng.normal(0.0, draw_sd, size=(n_draws, params.size))
    return DegFit(
        season=season,
        round=round_num,
        race_name=race_name,
        spec=spec,
        params=params,
        draws=draws,
        c_numbers=dict(c_numbers) if c_numbers else {c: None for c in compounds},
        n_laps={c: 100 for c in compounds},
        n_stints={c: 10 for c in compounds},
        thin_compounds=(),
        sigma_by_driver={d: sigma for d in drivers},
        sigma_pooled=sigma,
        cv_mae=0.3,
        cv_mae_linear=0.3,
        selection=(),
        n_multi_stint_drivers=len(drivers),
        bootstrap_not_converged=0,
    )
