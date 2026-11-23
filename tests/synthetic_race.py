"""Synthetic races with known physics, for testing that the model recovers it.

Each driver runs a 1- or 2-stop race with pit laps spread across the field,
so tyre age resets at different race laps: exactly the variation that makes
the race-progress slope γ identifiable separately from tyre degradation.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

STRATEGIES: tuple[tuple[str, ...], ...] = (
    ("MEDIUM", "HARD"),
    ("SOFT", "HARD"),
    ("HARD", "MEDIUM"),
    ("SOFT", "MEDIUM", "HARD"),
    ("MEDIUM", "HARD", "SOFT"),
)


@dataclass(frozen=True)
class Truth:
    gamma: float = -0.06
    beta: dict[str, float] = field(
        default_factory=lambda: {"HARD": 0.05, "MEDIUM": 0.08, "SOFT": 0.12}
    )
    offset: dict[str, float] = field(
        default_factory=lambda: {"HARD": 0.0, "MEDIUM": -0.4, "SOFT": -0.8}
    )
    warmup: dict[str, float] = field(default_factory=dict)  # compound -> seconds
    warmup_laps: int = 2
    cliff: dict[str, tuple[float, float]] = field(default_factory=dict)  # c -> (a*, δ)
    noise_sd: float = 0.25
    outlier_share: float = 0.02
    outlier_s: float = 3.0
    base: float = 95.0


def make_race(
    truth: Truth | None = None,
    *,
    n_drivers: int = 20,
    n_laps: int = 57,
    seed: int = 0,
    strategies: tuple[tuple[str, ...], ...] = STRATEGIES,
    used_set_share: float = 0.0,
) -> pd.DataFrame:
    """Model-ready laps (features.stints.model_frame columns) for one race."""
    t = truth or Truth()
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(n_drivers):
        driver = i + 1
        strategy = strategies[i % len(strategies)]
        n_stints = len(strategy)
        # Spread stops: each driver gets its own pit laps.
        cuts = np.sort(rng.choice(np.arange(12, n_laps - 10), size=n_stints - 1, replace=False))
        starts = [1, *(int(c) + 1 for c in cuts)]
        ends = [*(int(c) for c in cuts), n_laps]
        driver_offset = rng.normal(0, 0.3)
        for s, (compound, a, b) in enumerate(zip(strategy, starts, ends, strict=True), start=1):
            age0 = int(rng.integers(1, 4)) if rng.random() < used_set_share else 0
            for lap in range(a + 1, b + 1):  # skip the out-lap / standing start
                lis = lap - a
                age = age0 + lis
                y = (
                    t.base
                    + driver_offset
                    + t.offset[compound]
                    + t.gamma * lap
                    + t.beta[compound] * age
                    + rng.normal(0, t.noise_sd)
                )
                # Warm-up only on sets fitted at a stop (first-stint tyres
                # have done the formation lap and lap 1), as in the model.
                if compound in t.warmup and lis <= t.warmup_laps and s > 1:
                    y += t.warmup[compound]
                if compound in t.cliff:
                    a_star, delta = t.cliff[compound]
                    y += delta * max(0.0, age - a_star) ** 2
                if rng.random() < t.outlier_share:
                    y += t.outlier_s
                rows.append(
                    {
                        "season": 2024,
                        "round": 1,
                        "race_name": "Synthetic GP",
                        "driver_number": driver,
                        "lap_number": lap,
                        "lap_time_s": y,
                        "stint": s,
                        "stint_id": f"{driver}-{s}",
                        "compound": compound,
                        "c_number": {"HARD": 2, "MEDIUM": 3, "SOFT": 4}[compound],
                        "laps_in_stint": lis,
                        "tyre_age": age,
                        "is_clean": True,
                        "model_ready": True,
                    }
                )
    return pd.DataFrame(rows)
