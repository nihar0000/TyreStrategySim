"""
Typed configuration for the entire pipeline.

All thresholds and magic numbers live here — never in model or sim code.
Loaded once from configs/default.yaml, then overridable via TYRESIM_* env vars.

Why a single config object?
  Reproducibility: every run logs its config hash, so any output can be traced
  back to the exact parameter set that produced it. If a threshold ever changes
  the hash changes too — a silent diff would be caught.
"""

from __future__ import annotations

import hashlib
import json
from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml
from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, PydanticBaseSettingsSource, SettingsConfigDict

# ---------------------------------------------------------------------------
# Custom YAML settings source
# ---------------------------------------------------------------------------


class _YamlSettingsSource(PydanticBaseSettingsSource):
    """Load settings from a YAML file (lowest priority, below env vars)."""

    def __init__(
        self,
        settings_cls: type[BaseSettings],
        yaml_file: str | Path = "configs/default.yaml",
    ) -> None:
        super().__init__(settings_cls)
        path = Path(yaml_file)
        self._data: dict[str, Any] = {}
        if path.exists():
            with path.open() as fh:
                loaded = yaml.safe_load(fh)
                if isinstance(loaded, dict):
                    self._data = loaded

    def get_field_value(
        self,
        field: Any,  # pydantic FieldInfo
        field_name: str,
    ) -> tuple[Any, str, bool]:
        value = self._data.get(field_name)
        return value, field_name, self.field_is_complex(field)

    def __call__(self) -> dict[str, Any]:
        result: dict[str, Any] = {}
        for field_name, field_info in self.settings_cls.model_fields.items():
            value, key, _ = self.get_field_value(field_info, field_name)
            if value is not None:
                result[key] = value
        return result


# ---------------------------------------------------------------------------
# Settings model
# ---------------------------------------------------------------------------


class Settings(BaseSettings):
    """
    One typed object for every configurable value in the pipeline.

    Priority (highest → lowest):
      1. kwargs passed to Settings() directly (tests)
      2. Environment variables with TYRESIM_ prefix
      3. .env file
      4. configs/default.yaml
      5. Field defaults below
    """

    model_config = SettingsConfigDict(
        env_prefix="TYRESIM_",
        env_file=".env",
        env_file_encoding="utf-8",
        # Forbid unknown keys so a typo in YAML surfaces immediately
        extra="forbid",
    )

    # ── Paths ──────────────────────────────────────────────────────────────
    data_dir: Path = Path("data")
    artifacts_dir: Path = Path("artifacts")
    reports_dir: Path = Path("reports")

    # ── Data ingestion ──────────────────────────────────────────────────────
    seasons: list[int] = Field(default=[2023, 2024, 2025, 2026])

    # ── Lap-cleaning thresholds ─────────────────────────────────────────────
    traffic_gap_threshold_s: float = 1.5
    outlier_mad_k: float = 3.5
    max_lap_removal_fraction: float = 0.50

    # ── Degradation model ───────────────────────────────────────────────────
    n_bootstrap: int = 200
    # [min, max] plausible range for the race-progress slope γ.
    # γ < 0 means the car gets faster as fuel burns off — physically required.
    gamma_plausible_range: list[float] = Field(default=[-0.15, 0.0])

    # ── Simulator ───────────────────────────────────────────────────────────
    n_sims: int = 10_000
    n_top_strategies: int = 50
    max_stops: int = 3
    random_seed: int = 42

    # ── Pit loss ────────────────────────────────────────────────────────────
    pit_loss_min_s: float = 10.0
    pit_loss_max_s: float = 40.0
    p_slow_stop: float = 0.05
    slow_stop_extra_s_mean: float = 4.0

    # ── Safety Car / VSC ────────────────────────────────────────────────────
    sc_pit_loss_multiplier: float = 0.4
    sc_prior_alpha: float = 1.0
    sc_prior_beta: float = 4.0

    # ── Residual noise ──────────────────────────────────────────────────────
    residual_sigma_warn_s: float = 1.0

    # ── Jolpica F1 API ──────────────────────────────────────────────────────────
    jolpica_base_url: str = "https://api.jolpi.ca/ergast/f1"
    jolpica_request_delay_s: float = 0.3
    jolpica_max_retries: int = 3

    # ── OpenF1 API ──────────────────────────────────────────────────────────────
    openf1_base_url: str = "https://api.openf1.org/v1"
    openf1_request_delay_s: float = 0.1
    openf1_max_retries: int = 3

    # ── Safety Car heuristic ────────────────────────────────────────────────────
    sc_lap_time_pct_threshold: float = 0.20

    # ── FastF1 credentials (optional; needed only for the fastf1 extra) ─────
    # These are SecretStr so they never appear in logs or repr output.
    # Leave blank if using the Kaggle/Jolpica data path.
    f1tv_username: str = ""
    f1tv_password: str = ""

    # ── Validators ──────────────────────────────────────────────────────────

    @field_validator("gamma_plausible_range")
    @classmethod
    def _gamma_range_length(cls, v: list[float]) -> list[float]:
        if len(v) != 2:  # noqa: PLR2004
            msg = "gamma_plausible_range must have exactly 2 elements [min, max]"
            raise ValueError(msg)
        if v[0] >= v[1]:
            msg = "gamma_plausible_range[0] must be < gamma_plausible_range[1]"
            raise ValueError(msg)
        return v

    @field_validator("n_sims", "n_bootstrap", "n_top_strategies")
    @classmethod
    def _positive_int(cls, v: int) -> int:
        if v < 1:
            msg = "must be >= 1"
            raise ValueError(msg)
        return v

    # ── Customise settings sources ──────────────────────────────────────────

    @classmethod
    def settings_customise_sources(
        cls,
        settings_cls: type[BaseSettings],
        init_settings: PydanticBaseSettingsSource,
        env_settings: PydanticBaseSettingsSource,
        dotenv_settings: PydanticBaseSettingsSource,
        file_secret_settings: PydanticBaseSettingsSource,
    ) -> tuple[PydanticBaseSettingsSource, ...]:
        return (
            init_settings,
            env_settings,
            dotenv_settings,
            _YamlSettingsSource(settings_cls),
            file_secret_settings,
        )

    # ── Helpers ─────────────────────────────────────────────────────────────

    def config_hash(self) -> str:
        """SHA-256 of the serialised settings (excludes credentials).

        Logged at the start of every CLI run so any output can be traced back
        to the exact parameter set that produced it.
        """
        safe = self.model_dump(exclude={"f1tv_username", "f1tv_password"})
        blob = json.dumps(safe, sort_keys=True, default=str)
        return hashlib.sha256(blob.encode()).hexdigest()[:16]


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return the process-wide Settings instance (loaded once, cached).

    Tests that need different settings should call Settings(**overrides)
    directly rather than patching this cache.
    """
    return Settings()
