"""Shared pytest fixtures."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest

from tyresim.config import Settings

if TYPE_CHECKING:
    from pathlib import Path


@pytest.fixture()
def settings(tmp_path: Path) -> Settings:
    """A Settings instance with paths redirected to a temp directory.

    Use this fixture in any test that touches the filesystem so test runs
    never pollute the real data/ or artifacts/ directories.
    """
    return Settings(
        data_dir=tmp_path / "data",
        artifacts_dir=tmp_path / "artifacts",
        reports_dir=tmp_path / "reports",
    )
