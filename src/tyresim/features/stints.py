"""
Model-ready lap features: stint identity, tyre age and the Pirelli C-number.

Why these features:
  - tyre_age (laps on the set) is the x-axis of a degradation curve. It is
    not just "laps since the stop": a set used in qualifying starts the race
    already some laps old, so age = tyre_age_at_start + laps_in_stint.
  - laps_in_stint drives the warm-up term: any set, new or used, fitted at a
    pit stop needs a lap or two to come up to temperature (the starting set
    is already warm by lap 2, after the formation lap and lap 1).
  - lap_number (race lap) carries fuel burn + track evolution. Inside one
    stint it rises in lock-step with tyre age, so the two can only be told
    apart across stints: at a pit stop tyre age resets but race lap doesn't.
  - stint_id is the resampling block for the bootstrap and the group for
    cross-validation, because laps within a stint are correlated.
  - c_number lets races be compared on the actual rubber (see nominations).
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import pandas as pd

from tyresim.data.schemas import DRY_COMPOUNDS, validate_feature_laps

if TYPE_CHECKING:
    from tyresim.data.nominations import Nominations

_STINT_COLUMNS = ["driver_number", "stint", "lap_start", "tyre_age_at_start"]
_OUTPUT_COLUMNS = [
    "season",
    "round",
    "race_name",
    "driver_number",
    "lap_number",
    "lap_time_s",
    "stint",
    "stint_id",
    "compound",
    "c_number",
    "laps_in_stint",
    "tyre_age",
    "is_clean",
    "model_ready",
]


class FeatureError(ValueError):
    """The clean laps and stints for a race can't be turned into features."""


def build_features(
    clean_laps: pd.DataFrame, stints: pd.DataFrame, nominations: Nominations
) -> pd.DataFrame:
    """Build the features table for one race.

    Every clean-layer lap is kept (with model_ready marking the ones the
    degradation model may use), so later phases can still see in/out laps.

    Raises FeatureError if the inputs don't describe exactly one race, a
    stint is listed twice, or a lap's stint started after the lap.
    Raises NominationsError if the nominations file names a different race
    for this round.
    """
    if clean_laps.empty:
        msg = "no clean-layer laps"
        raise FeatureError(msg)
    races = clean_laps[["season", "round", "race_name"]].drop_duplicates()
    if len(races) != 1:
        msg = f"laps must cover exactly one race, got {races.to_dict('records')}"
        raise FeatureError(msg)
    season = int(races["season"].iloc[0])
    round_num = int(races["round"].iloc[0])
    race_name = str(races["race_name"].iloc[0])

    stint_table = stints[_STINT_COLUMNS]
    if stint_table.duplicated(["driver_number", "stint"]).any():
        msg = f"{season} round {round_num}: a (driver, stint) appears twice in stints"
        raise FeatureError(msg)

    out = clean_laps.merge(stint_table, on=["driver_number", "stint"], how="left", validate="m:1")
    laps_in_stint = (out["lap_number"] - out["lap_start"]).astype("Int64")
    if (laps_in_stint < 0).any():
        bad = out.loc[(laps_in_stint < 0).fillna(False), ["driver_number", "lap_number"]]
        msg = f"laps before their stint's first lap: {bad.head(5).to_dict('records')}"
        raise FeatureError(msg)
    out["laps_in_stint"] = laps_in_stint
    out["tyre_age"] = (out["tyre_age_at_start"].astype("Int64") + laps_in_stint).astype("Int64")

    has_stint = out["stint"].notna()
    out["stint_id"] = None
    out.loc[has_stint, "stint_id"] = (
        out.loc[has_stint, "driver_number"].astype(str)
        + "-"
        + out.loc[has_stint, "stint"].astype(str)
    )

    nomination = nominations.for_race(season, round_num, race_name)
    if nomination is None:
        out["c_number"] = pd.Series(pd.NA, index=out.index, dtype="Int64")
    else:
        out["c_number"] = out["compound"].map(nomination.c_number).astype("Int64")

    dry = out["compound"].isin([c.value for c in DRY_COMPOUNDS])
    inputs = out[["lap_time_s", "stint", "laps_in_stint", "tyre_age", "compound"]]
    out["model_ready"] = out["is_clean"] & dry & inputs.notna().all(axis=1)

    out = out[_OUTPUT_COLUMNS].sort_values(["driver_number", "lap_number"], ignore_index=True)
    return validate_feature_laps(out)


def model_frame(features: pd.DataFrame) -> pd.DataFrame:
    """The rows the degradation model fits on, with plain numpy-friendly dtypes."""
    ready = features.loc[features["model_ready"]].copy()
    for col in ("stint", "laps_in_stint", "tyre_age"):
        ready[col] = ready[col].astype("int64")
    ready["stint_id"] = ready["stint_id"].astype(str)
    ready["compound"] = ready["compound"].astype(str)
    return ready.reset_index(drop=True)
