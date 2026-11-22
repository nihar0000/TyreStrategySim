"""
Integration test: run the full clean pipeline on committed fixture parquets.

Marked 'integration' — not 'network'; runs in CI using committed files.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

FIXTURE_DIR = Path(__file__).parent.parent / "fixtures"


@pytest.mark.integration
def test_clean_pipeline_on_fixtures() -> None:
    """Apply cleaning rules to committed 2024 R1 fixture and assert schema."""
    import structlog

    from tyresim.config import Settings
    from tyresim.data.clean import apply_cleaning_rules
    from tyresim.data.io import read_parquet
    from tyresim.data.schemas import CleanLapsSchema

    laps_path = FIXTURE_DIR / "raw" / "2024" / "r01" / "laps.parquet"
    pits_path = FIXTURE_DIR / "raw" / "2024" / "r01" / "pitstops.parquet"
    comp_path = FIXTURE_DIR / "raw" / "2024" / "compounds.parquet"

    if not laps_path.exists():
        pytest.skip("Fixture files not found — run fixture generator first")

    laps = read_parquet(laps_path)
    pitstops = read_parquet(pits_path) if pits_path.exists() else pd.DataFrame()
    compounds = read_parquet(comp_path) if comp_path.exists() else pd.DataFrame()

    cfg = Settings(data_dir=FIXTURE_DIR)
    log = structlog.get_logger("test")

    result, report = apply_cleaning_rules(laps, pitstops, compounds, cfg, log)

    # Schema: all required columns present
    assert "is_clean" in result.columns
    for flag in [
        "flag_inlap",
        "flag_outlap",
        "flag_lap1",
        "flag_sc_heuristic",
        "flag_deleted",
        "flag_traffic",
        "flag_non_dry",
        "flag_outlier",
    ]:
        assert flag in result.columns, f"Missing flag column: {flag}"

    # Data integrity
    assert len(result) == len(laps), "No rows should be dropped"
    assert result["is_clean"].sum() > 0, "At least some laps should be clean"
    assert result["flag_lap1"].sum() >= 1, "At least one lap-1 should be flagged"

    # Report sanity
    assert report.total_laps == len(laps)
    assert 0.0 <= report.total_removed_pct <= 1.0
    assert report.removed_counts["flag_lap1"] >= 1

    # Pandera validation on the result (clean laps have driver_id as str, not int)
    # Only validate the columns that CleanLapsSchema requires
    CleanLapsSchema.validate(result)
