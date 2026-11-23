"""Tests for tyresim.logging: how the output format is chosen."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
import structlog

from tyresim.config import LOG_JSON_ENV_VAR
from tyresim.logging import configure_logging


def _renderer() -> object:
    return structlog.get_config()["processors"][-1]


@pytest.fixture
def tty(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sys.stdout, "isatty", lambda: True)


class TestConfigureLogging:
    def test_tty_without_override_is_pretty(self, tty: None) -> None:
        configure_logging()
        assert isinstance(_renderer(), structlog.dev.ConsoleRenderer)

    def test_non_tty_is_json(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(sys.stdout, "isatty", lambda: False)
        configure_logging()
        assert isinstance(_renderer(), structlog.processors.JSONRenderer)

    @pytest.mark.parametrize("value", ["1", "true", "YES"])
    def test_env_var_forces_json_on_tty(
        self, tty: None, monkeypatch: pytest.MonkeyPatch, value: str
    ) -> None:
        monkeypatch.setenv(LOG_JSON_ENV_VAR, value)
        configure_logging()
        assert isinstance(_renderer(), structlog.processors.JSONRenderer)

    def test_dotenv_forces_json_on_tty(self, tty: None, tmp_path: Path) -> None:
        # Item 12: TYRESIM_LOG_JSON in .env used to be ignored.
        (tmp_path / ".env").write_text(f"{LOG_JSON_ENV_VAR}=1\n", encoding="utf-8")
        configure_logging()
        assert isinstance(_renderer(), structlog.processors.JSONRenderer)

    def test_real_env_var_beats_dotenv(
        self, tty: None, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        (tmp_path / ".env").write_text(f"{LOG_JSON_ENV_VAR}=1\n", encoding="utf-8")
        monkeypatch.setenv(LOG_JSON_ENV_VAR, "0")
        configure_logging()
        assert isinstance(_renderer(), structlog.dev.ConsoleRenderer)

    def test_explicit_dev_argument_wins(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv(LOG_JSON_ENV_VAR, "1")
        configure_logging(dev=True)
        assert isinstance(_renderer(), structlog.dev.ConsoleRenderer)
