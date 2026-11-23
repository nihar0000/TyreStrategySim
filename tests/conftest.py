"""Shared pytest fixtures."""

from __future__ import annotations

import socket
from pathlib import Path

import pytest
import structlog

from tyresim.config import CONFIG_FILE_ENV_VAR, Settings, get_settings

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG = REPO_ROOT / "configs" / "default.yaml"
FIXTURE_DIR = Path(__file__).resolve().parent / "fixtures"


@pytest.fixture(autouse=True)
def _hermetic_env(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Make every test independent of the caller's shell and working directory.

    - Points the config loader at the repo's configs/default.yaml by absolute
      path, so tests pass no matter which directory pytest is run from.
    - Removes any TYRESIM_* overrides the developer has exported.
    - Runs each test in an empty temp directory, so a developer's .env (read
      from the working directory) can't change settings, and relative default
      paths such as data/ never touch the real repo.
    - Clears the cached get_settings() so env changes don't leak between tests.
    """
    import os

    for key in list(os.environ):
        if key.startswith("TYRESIM_"):
            monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv(CONFIG_FILE_ENV_VAR, str(DEFAULT_CONFIG))
    monkeypatch.chdir(tmp_path)
    get_settings.cache_clear()
    # CLI tests call configure_logging(); start every test from structlog's defaults.
    structlog.reset_defaults()


@pytest.fixture(autouse=True)
def _no_network(monkeypatch: pytest.MonkeyPatch) -> None:
    """Fail loudly if any test tries to open a network connection.

    CI and the test suite must never call the F1 / OpenF1 / Jolpica APIs
    (CLAUDE.md hard rule 4). HTTP-client tests mock the session instead.
    """

    def _blocked(*_args: object, **_kwargs: object) -> None:
        msg = "Network access is disabled in tests; mock the HTTP session instead."
        raise RuntimeError(msg)

    monkeypatch.setattr(socket.socket, "connect", _blocked)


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
