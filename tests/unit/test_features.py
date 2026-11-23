"""Feature building: tyre age, stint identity, C-number join, model-ready rows."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pandera.errors
import pytest
import structlog

from tyresim.config import Settings
from tyresim.data.clean import RoundData, apply_cleaning_rules
from tyresim.data.nominations import Nominations, NominationsError, RaceNomination
from tyresim.data.schemas import FLAG_COLUMNS
from tyresim.features.stints import FeatureError, build_features, model_frame

FIXTURE_DIR = Path(__file__).resolve().parents[1] / "fixtures"
NOMS = Nominations(
    {(2024, 1): RaceNomination(race_name="Test GP", HARD=1, MEDIUM=2, SOFT=3, source="https://a")}
)


def _clean_laps(rows: list[tuple[int, int, int | None, str | None, bool]]) -> pd.DataFrame:
    """rows: (driver, lap, stint, compound, is_clean)."""
    n = len(rows)
    df = pd.DataFrame(
        {
            "season": [2024] * n,
            "round": [1] * n,
            "race_name": ["Test GP"] * n,
            "driver_number": [r[0] for r in rows],
            "lap_number": [r[1] for r in rows],
            "lap_time_s": [90.0 + 0.1 * r[1] for r in rows],
            "stint": pd.array([r[2] for r in rows], dtype="Int64"),
            "compound": [r[3] for r in rows],
            "is_clean": [r[4] for r in rows],
        }
    )
    for flag in FLAG_COLUMNS:
        df[flag] = False
    return df


def _stints(rows: list[tuple[int, int, int, int]]) -> pd.DataFrame:
    """rows: (driver, stint, lap_start, tyre_age_at_start)."""
    return pd.DataFrame(
        {
            "driver_number": [r[0] for r in rows],
            "stint": [r[1] for r in rows],
            "lap_start": [r[2] for r in rows],
            "tyre_age_at_start": pd.array([r[3] for r in rows], dtype="Int64"),
        }
    )


class TestTyreAge:
    def test_new_and_used_sets(self) -> None:
        laps = _clean_laps(
            [
                (1, 2, 1, "SOFT", True),
                (1, 3, 1, "SOFT", True),
                (1, 11, 2, "HARD", True),
                (1, 12, 2, "HARD", True),
            ]
        )
        stints = _stints([(1, 1, 1, 0), (1, 2, 10, 3)])  # stint 2 on a 3-lap-old set
        f = build_features(laps, stints, NOMS)
        assert f["laps_in_stint"].tolist() == [1, 2, 1, 2]
        assert f["tyre_age"].tolist() == [1, 2, 4, 5]

    def test_stint_id_and_c_number(self) -> None:
        laps = _clean_laps([(44, 5, 1, "MEDIUM", True), (44, 20, 2, "HARD", True)])
        f = build_features(laps, _stints([(44, 1, 1, 0), (44, 2, 18, 0)]), NOMS)
        assert f["stint_id"].tolist() == ["44-1", "44-2"]
        assert f["c_number"].tolist() == [2, 1]

    def test_race_missing_from_nominations_gives_null_c_number(self) -> None:
        laps = _clean_laps([(1, 2, 1, "SOFT", True)])
        f = build_features(laps, _stints([(1, 1, 1, 0)]), Nominations({}))
        assert f["c_number"].isna().all()
        assert f["model_ready"].all()  # still fittable, just not poolable

    def test_wet_compound_has_no_c_number_and_isnt_model_ready(self) -> None:
        laps = _clean_laps([(1, 2, 1, "INTER", True)])
        f = build_features(laps, _stints([(1, 1, 1, 0)]), NOMS)
        assert f["c_number"].isna().all()
        assert not f["model_ready"].any()


class TestModelReady:
    def test_unclean_and_stintless_laps_kept_but_not_ready(self) -> None:
        laps = _clean_laps(
            [(1, 2, 1, "SOFT", True), (1, 3, 1, "SOFT", False), (1, 4, None, None, False)]
        )
        f = build_features(laps, _stints([(1, 1, 1, 0)]), NOMS)
        assert len(f) == 3
        assert f["model_ready"].tolist() == [True, False, False]
        assert f["stint_id"].isna().tolist() == [False, False, True]

    def test_model_frame_has_plain_dtypes(self) -> None:
        laps = _clean_laps([(1, 2, 1, "SOFT", True), (1, 3, 1, "SOFT", False)])
        m = model_frame(build_features(laps, _stints([(1, 1, 1, 0)]), NOMS))
        assert len(m) == 1
        assert m["tyre_age"].dtype == "int64"
        assert m["stint"].dtype == "int64"


class TestErrors:
    def test_empty(self) -> None:
        with pytest.raises(FeatureError, match="no clean"):
            build_features(_clean_laps([]), _stints([]), NOMS)

    def test_two_races(self) -> None:
        laps = _clean_laps([(1, 2, 1, "SOFT", True), (1, 3, 1, "SOFT", True)])
        laps.loc[1, "round"] = 2
        with pytest.raises(FeatureError, match="exactly one race"):
            build_features(laps, _stints([(1, 1, 1, 0)]), NOMS)

    def test_duplicate_stint(self) -> None:
        laps = _clean_laps([(1, 2, 1, "SOFT", True)])
        with pytest.raises(FeatureError, match="appears twice"):
            build_features(laps, _stints([(1, 1, 1, 0), (1, 1, 1, 0)]), NOMS)

    def test_lap_before_stint_start(self) -> None:
        laps = _clean_laps([(1, 2, 1, "SOFT", True)])
        with pytest.raises(FeatureError, match="before their stint"):
            build_features(laps, _stints([(1, 1, 5, 0)]), NOMS)

    def test_nomination_for_another_race(self) -> None:
        laps = _clean_laps([(1, 2, 1, "SOFT", True)])
        laps["race_name"] = "Other GP"
        with pytest.raises(NominationsError):
            build_features(laps, _stints([(1, 1, 1, 0)]), NOMS)

    def test_schema_rejects_negative_age(self) -> None:
        laps = _clean_laps([(1, 2, 1, "SOFT", True)])
        with pytest.raises(pandera.errors.SchemaErrors):
            build_features(laps, _stints([(1, 1, 1, -5)]), NOMS)


def test_real_fixture_round() -> None:
    """Bahrain 2024: every clean dry lap is model-ready and ages are sane."""
    data = RoundData.load(FIXTURE_DIR, 2024, 1)
    laps, _ = apply_cleaning_rules(data, Settings(), structlog.get_logger())
    noms = Nominations(
        {
            (2024, 1): RaceNomination(
                race_name="Bahrain Grand Prix", HARD=1, MEDIUM=2, SOFT=3, source="https://a"
            )
        }
    )
    f = build_features(laps, data.stints, noms)
    assert len(f) == len(laps)
    assert f["model_ready"].sum() == laps["is_clean"].sum()
    m = model_frame(f)
    assert m["laps_in_stint"].min() >= 1  # out-laps are never model-ready
    assert set(zip(m["compound"], m["c_number"], strict=True)) == {("HARD", 1), ("SOFT", 3)}
    assert m.groupby("driver_number")["stint"].nunique().ge(2).sum() >= 10
