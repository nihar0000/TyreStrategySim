"""
Typed configuration for the entire pipeline.

All thresholds and tunable numbers live here (and in configs/default.yaml),
never in model or sim code.

Load order, highest priority first:
  1. kwargs passed to Settings() directly (tests)
  2. Environment variables with the TYRESIM_ prefix
  3. .env file
  4. The YAML file named by TYRESIM_CONFIG_FILE (default: configs/default.yaml,
     relative to the current working directory)
  5. Field defaults below

Why a single, frozen config object?
  Reproducibility: every run logs its config hash, so any output can be traced
  back to the exact parameter set that produced it. The object is immutable,
  so the logged hash can never drift away from the values actually used.

Why fail on unknown YAML keys and a missing YAML file?
  A typo such as `outlier_mad_K: 2.0` would otherwise be ignored silently and
  the run would use the default, with nothing in the logs to show it.
"""

from __future__ import annotations

import hashlib
import json
import os
from functools import lru_cache
from pathlib import Path
from typing import Any, Self

import yaml
from pydantic import Field, SecretStr, field_validator, model_validator
from pydantic_settings import BaseSettings, PydanticBaseSettingsSource, SettingsConfigDict

CONFIG_FILE_ENV_VAR = "TYRESIM_CONFIG_FILE"
LOG_JSON_ENV_VAR = "TYRESIM_LOG_JSON"
DEFAULT_CONFIG_FILE = Path("configs/default.yaml")
DOTENV_FILE = Path(".env")

# TYRESIM_ keys that are read before Settings exists (or outside it), so they
# are not Settings fields but are still valid in .env.
_BOOTSTRAP_ENV_VARS = frozenset({CONFIG_FILE_ENV_VAR, LOG_JSON_ENV_VAR})

# OpenF1 historical coverage starts with the 2023 season; earlier seasons have
# no stint (compound) data, so they cannot be cleaned or modelled.
MIN_SUPPORTED_SEASON = 2023

# Paths don't change results. The nominations file's *content* does, so its
# hash is recorded separately in every degradation artifact.
_HASH_EXCLUDED_FIELDS = frozenset(
    {
        "f1tv_username",
        "f1tv_password",
        "data_dir",
        "artifacts_dir",
        "reports_dir",
        "compound_nominations_file",
        "circuits_file",
    }
)


class ConfigFileError(RuntimeError):
    """Raised when the YAML config file is missing, malformed or has unknown keys."""


def bootstrap_env(key: str) -> str | None:
    """Read a key from the process environment, falling back to .env.

    Why: TYRESIM_CONFIG_FILE and TYRESIM_LOG_JSON are needed before Settings
    is built, so pydantic-settings' own .env loading can't supply them. Without
    this, putting them in .env (as .env.example suggests) was silently ignored.
    """
    if key in os.environ:
        # Set, even if empty, beats .env (same rule pydantic-settings uses for
        # ordinary settings), so `export TYRESIM_LOG_JSON=` can cancel .env.
        return os.environ[key] or None
    if DOTENV_FILE.is_file():
        from dotenv import dotenv_values

        return dotenv_values(DOTENV_FILE).get(key) or None
    return None


def _config_file_origin() -> str:
    """Where the YAML path came from, for error messages."""
    if CONFIG_FILE_ENV_VAR in os.environ:
        return f"environment variable {CONFIG_FILE_ENV_VAR}"
    if bootstrap_env(CONFIG_FILE_ENV_VAR):
        return f"{CONFIG_FILE_ENV_VAR} in {DOTENV_FILE}"
    return "the default path"


def resolve_config_file() -> Path:
    """Return the YAML config path: $TYRESIM_CONFIG_FILE (env or .env) or configs/default.yaml."""
    return Path(bootstrap_env(CONFIG_FILE_ENV_VAR) or DEFAULT_CONFIG_FILE)


# ---------------------------------------------------------------------------
# Custom YAML settings source
# ---------------------------------------------------------------------------


def _check_dotenv_keys(settings_cls: type[BaseSettings], env_file: Path) -> None:
    """Reject TYRESIM_* keys in .env that don't name a setting (likely typos).

    Other keys are allowed, so a .env shared with other tools still works.
    """
    if not env_file.is_file():
        return
    from dotenv import dotenv_values

    known = {f"TYRESIM_{name}".upper() for name in settings_cls.model_fields}
    known |= _BOOTSTRAP_ENV_VARS
    unknown = sorted(
        key
        for key in dotenv_values(env_file)
        if key.upper().startswith("TYRESIM_") and key.upper() not in known
    )
    if unknown:
        msg = f"Unknown TYRESIM_ key(s) in {env_file}: {unknown}. Check for typos."
        raise ConfigFileError(msg)


class _YamlSettingsSource(PydanticBaseSettingsSource):
    """Load settings from the YAML config file (below env vars in priority)."""

    def __init__(self, settings_cls: type[BaseSettings], yaml_file: Path) -> None:
        super().__init__(settings_cls)
        if not yaml_file.is_file():
            msg = (
                f"Config file not found: {yaml_file.resolve()} (from "
                f"{_config_file_origin()}). Run tyresim from the "
                f"project root or set {CONFIG_FILE_ENV_VAR} to the YAML file's path."
            )
            raise ConfigFileError(msg)
        with yaml_file.open(encoding="utf-8") as fh:
            loaded = yaml.safe_load(fh)
        if loaded is None:
            loaded = {}
        if not isinstance(loaded, dict):
            msg = f"Config file {yaml_file} must contain a YAML mapping at the top level."
            raise ConfigFileError(msg)
        unknown = sorted(set(loaded) - set(settings_cls.model_fields))
        if unknown:
            msg = f"Unknown key(s) in {yaml_file}: {unknown}. Check for typos."
            raise ConfigFileError(msg)
        self._data: dict[str, Any] = loaded

    def get_field_value(self, field: Any, field_name: str) -> tuple[Any, str, bool]:
        return self._data.get(field_name), field_name, self.field_is_complex(field)

    def __call__(self) -> dict[str, Any]:
        return {k: v for k, v in self._data.items() if v is not None}


# ---------------------------------------------------------------------------
# Settings model
# ---------------------------------------------------------------------------


class Settings(BaseSettings):
    """One typed, immutable object for every configurable value in the pipeline.

    Every numeric field carries its valid range, so an impossible value
    (a negative MAD multiplier, a removal fraction of 7) fails at load time
    instead of producing silently wrong results later.
    """

    model_config = SettingsConfigDict(
        env_prefix="TYRESIM_",
        env_file=DOTENV_FILE,
        env_file_encoding="utf-8",
        # "ignore" so unrelated keys in a shared .env file don't break every
        # command. YAML typos are still rejected by _YamlSettingsSource.
        extra="ignore",
        frozen=True,
        # inf/nan would slip past range checks (nan >= x is always False).
        allow_inf_nan=False,
    )

    # ── Paths ──────────────────────────────────────────────────────────────
    data_dir: Path = Path("data")
    artifacts_dir: Path = Path("artifacts")
    reports_dir: Path = Path("reports")
    compound_nominations_file: Path = Path("configs/compound_nominations.yaml")
    circuits_file: Path = Path("configs/circuits.yaml")

    # ── Data ingestion ──────────────────────────────────────────────────────
    seasons: tuple[int, ...] = (2023, 2024, 2025, 2026)

    # ── Lap cleaning (PROJECT_SPEC §5) ──────────────────────────────────────
    traffic_gap_threshold_s: float = Field(default=1.5, gt=0)
    outlier_mad_k: float = Field(default=3.5, gt=0)
    outlier_rolling_window_laps: int = Field(default=5, ge=3)
    outlier_min_laps: int = Field(default=5, ge=3)
    max_lap_removal_fraction: float = Field(default=0.50, gt=0, le=1)
    track_status_include_yellow: bool = True
    track_status_end_pad_s: float = Field(default=0.0, ge=0)
    track_status_laps_after: int = Field(default=1, ge=0)
    track_status_restart_link_laps: int = Field(default=6, ge=1)
    deleted_lap_time_tolerance_s: float = Field(default=0.0005, gt=0, lt=0.1)
    rain_min_samples: int = Field(default=3, ge=1)
    gap_data_warn_fraction: float = Field(default=0.01, gt=0, le=1)

    # ── Degradation model ───────────────────────────────────────────────────
    n_bootstrap: int = Field(default=200, ge=10)  # a std needs 2+; intervals need many
    # [min, max] plausible range for the race-progress slope γ (s per lap).
    # γ < 0 is expected (fuel burn + track evolution make the car faster);
    # a value outside this band triggers a sanity flag, not a rejection.
    gamma_plausible_range: tuple[float, float] = (-0.15, 0.0)
    deg_warmup_laps: int = Field(default=2, ge=0)
    deg_cv_folds: int = Field(default=5, ge=2)
    deg_min_cv_gain_s: float = Field(default=0.005, ge=0)
    deg_min_laps_per_compound: int = Field(default=30, ge=5)
    deg_min_stints_per_compound: int = Field(default=3, ge=1)
    deg_min_multi_stint_drivers: int = Field(default=3, ge=1)
    cliff_age_grid_size: int = Field(default=8, ge=1)
    cliff_min_laps: int = Field(default=20, ge=1)
    cliff_min_stints: int = Field(default=3, ge=1)
    cliff_age_quantile_lo: float = Field(default=0.3, ge=0, lt=1)
    cliff_age_quantile_hi: float = Field(default=0.9, gt=0, le=1)
    warmup_min_stints: int = Field(default=3, ge=1)
    bootstrap_max_attempts_factor: int = Field(default=5, ge=1)
    sigma_min_laps_per_driver: int = Field(default=10, ge=2)
    huber_epsilon: float = Field(default=1.35, gt=1)
    huber_alpha: float = Field(default=1e-4, ge=0)
    huber_max_iter: int = Field(default=1000, ge=100)
    pooling_min_races: int = Field(default=3, ge=2)
    deg_interval_level: float = Field(default=0.8, gt=0, lt=1)
    validation_anchor_laps: int = Field(default=3, ge=1)
    validation_min_eval_laps: int = Field(default=3, ge=2)
    validation_bootstrap: int = Field(default=50, ge=10)
    validation_min_compare_stints: int = Field(default=5, ge=1)
    gbm_max_iter: int = Field(default=200, ge=10)
    gbm_learning_rate: float = Field(default=0.05, gt=0, le=1)
    gbm_min_samples_leaf: int = Field(default=20, ge=1)

    # ── Simulator ───────────────────────────────────────────────────────────
    n_sims: int = Field(default=10_000, ge=1)
    n_top_strategies: int = Field(default=50, ge=1)
    # The two-compound rule forces at least one stop in a dry race; the spec's
    # strategy space is 1-, 2- and 3-stop plans.
    max_stops: int = Field(default=3, ge=1, le=3)
    random_seed: int = Field(default=42, ge=0)
    sim_min_stint_laps: int = Field(default=5, ge=1)
    stint_length_quantile: float = Field(default=0.95, gt=0, le=1)
    stint_length_margin: float = Field(default=1.1, ge=1)
    stint_max_laps_cap: int = Field(default=60, ge=2)
    stage1_max_per_family: int = Field(default=3, ge=1)
    pit_window_tolerance_s: float = Field(default=1.0, gt=0)
    optimise_table_rows: int = Field(default=10, ge=1)
    finisher_min_lap_fraction: float = Field(default=0.9, gt=0, le=1)
    stint_boundary_snap_laps: int = Field(default=2, ge=0)
    sim_pool_offsets: bool = False  # off by default: rejected by the backtest (ADR 0010)
    sim_offset_order_guard: bool = False
    sim_offset_guard_flag_share: float = Field(default=0.5, ge=0, le=1)
    sim_policy_base_plans: int = Field(default=5, ge=1)
    sim_policy_kinds: list[list[str]] = Field(
        default_factory=lambda: [["SC"], ["SC", "VSC"]], min_length=1
    )
    sim_policy_min_gain_s: float = Field(default=0.1, ge=0)
    sim_policy_confirm_z: float = Field(default=2.0, gt=0)
    backtest_top_n: int = Field(default=10, ge=1)
    backtest_regret_tolerance_s: float = Field(default=5.0, gt=0)

    # ── Pit loss ────────────────────────────────────────────────────────────
    pit_loss_min_s: float = Field(default=10.0, gt=0)
    pit_loss_max_s: float = Field(default=40.0, gt=0)
    pit_min_green_stops: int = Field(default=5, ge=2)
    sc_pit_loss_from_data: bool = False
    pit_neutral_min_stops: int = Field(default=5, ge=1)
    pit_field_ref_min_cars: int = Field(default=3, ge=1)
    pit_sample_max_excess_s: float = Field(default=20.0, gt=0)
    slow_stop_threshold_s: float = Field(default=3.0, gt=0)
    pit_tail_min_slow_stops: int = Field(default=5, ge=1)
    p_slow_stop: float = Field(default=0.05, ge=0, le=1)
    slow_stop_extra_s_mean: float = Field(default=4.0, gt=0)

    # ── Safety Car / VSC ────────────────────────────────────────────────────
    sc_pit_loss_multiplier: float = Field(default=0.4, gt=0, le=1)
    vsc_pit_loss_multiplier: float = Field(default=0.6, gt=0, le=1)
    sc_venue_prior_events: float = Field(default=2.0, gt=0)
    sc_lap_factor_min_laps: int = Field(default=10, ge=1)
    sc_lap_time_factor_fallback: float = Field(default=1.4, gt=1)
    vsc_lap_time_factor_fallback: float = Field(default=1.35, gt=1)
    sc_lap_factor_plausible_range: tuple[float, float] = (1.1, 2.0)

    # ── Residual noise ──────────────────────────────────────────────────────
    residual_sigma_warn_s: float = Field(default=1.0, gt=0)

    # ── HTTP (shared by all API clients) ────────────────────────────────────
    http_timeout_s: float = Field(default=30.0, gt=0)
    http_backoff_base_s: float = Field(default=2.0, ge=1)  # < 1 would shrink each retry
    http_max_backoff_s: float = Field(default=60.0, gt=0)

    # ── Jolpica F1 API ──────────────────────────────────────────────────────
    jolpica_base_url: str = "https://api.jolpi.ca/ergast/f1"
    jolpica_request_delay_s: float = Field(default=0.3, ge=0)
    jolpica_max_retries: int = Field(default=3, ge=1)
    jolpica_page_size: int = Field(default=100, ge=1)

    # ── OpenF1 API ──────────────────────────────────────────────────────────
    openf1_base_url: str = "https://api.openf1.org/v1"
    openf1_request_delay_s: float = Field(default=2.0, ge=0)
    openf1_max_retries: int = Field(default=4, ge=1)
    session_date_tolerance_days: int = Field(default=1, ge=0)

    # ── FastF1 credentials (optional; only for the unimplemented fastf1 extra) ─
    # SecretStr keeps them out of repr(), logs and tracebacks. The default
    # OpenF1 + Jolpica pipeline needs no credentials at all.
    f1tv_username: SecretStr = SecretStr("")
    f1tv_password: SecretStr = SecretStr("")

    # ── Validators ──────────────────────────────────────────────────────────

    @field_validator("seasons")
    @classmethod
    def _seasons_supported(cls, v: tuple[int, ...]) -> tuple[int, ...]:
        if not v:
            msg = "seasons must not be empty"
            raise ValueError(msg)
        if len(set(v)) != len(v):
            msg = f"seasons must be unique, got {v}"
            raise ValueError(msg)
        too_early = [s for s in v if s < MIN_SUPPORTED_SEASON]
        if too_early:
            msg = f"seasons before {MIN_SUPPORTED_SEASON} have no OpenF1 data: {too_early}"
            raise ValueError(msg)
        return v

    @field_validator("sim_policy_kinds")
    @classmethod
    def _policy_kinds(cls, v: list[list[str]]) -> list[list[str]]:
        # The neutralisation kinds of data.clean (NEUTRAL_SC, NEUTRAL_VSC); repeated
        # here because config must not import the data layer.
        allowed = ("SC", "VSC")
        seen: set[frozenset[str]] = set()
        for option in v:
            if not option or not set(option) <= set(allowed) or len(set(option)) != len(option):
                msg = (
                    f"sim_policy_kinds option {option!r} must be a non-empty subset of "
                    f"{list(allowed)} without repeats"
                )
                raise ValueError(msg)
            if frozenset(option) in seen:
                msg = f"sim_policy_kinds lists {option!r} twice"
                raise ValueError(msg)
            seen.add(frozenset(option))
        return v

    @field_validator("outlier_rolling_window_laps")
    @classmethod
    def _window_is_odd(cls, v: int) -> int:
        if v % 2 == 0:
            msg = "outlier_rolling_window_laps must be odd (laps on each side + the lap itself)"
            raise ValueError(msg)
        return v

    @field_validator("gamma_plausible_range", "sc_lap_factor_plausible_range")
    @classmethod
    def _range_ordered(cls, v: tuple[float, float]) -> tuple[float, float]:
        if v[0] >= v[1]:
            msg = f"range must be [low, high] with low < high, got {list(v)}"
            raise ValueError(msg)
        return v

    @model_validator(mode="after")
    def _cross_field_checks(self) -> Self:
        if self.pit_loss_min_s >= self.pit_loss_max_s:
            msg = "pit_loss_min_s must be < pit_loss_max_s"
            raise ValueError(msg)
        if self.outlier_min_laps < self.outlier_rolling_window_laps:
            msg = "outlier_min_laps must be >= outlier_rolling_window_laps"
            raise ValueError(msg)
        if self.cliff_age_quantile_lo >= self.cliff_age_quantile_hi:
            msg = "cliff_age_quantile_lo must be < cliff_age_quantile_hi"
            raise ValueError(msg)
        if self.stint_max_laps_cap < self.sim_min_stint_laps:
            msg = "stint_max_laps_cap must be >= sim_min_stint_laps"
            raise ValueError(msg)
        return self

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
        _check_dotenv_keys(settings_cls, DOTENV_FILE)
        return (
            init_settings,
            env_settings,
            dotenv_settings,
            _YamlSettingsSource(settings_cls, resolve_config_file()),
            file_secret_settings,
        )

    # ── Helpers ─────────────────────────────────────────────────────────────

    def with_overrides(self, **overrides: Any) -> Settings:
        """A validated copy with some values changed.

        Use this instead of model_copy(update=...), which skips every range
        check and could produce a frozen but invalid configuration. Env vars
        and the YAML file are not re-read.
        """
        return type(self).model_validate({**self.model_dump(), **overrides})

    def config_hash(self) -> str:
        """SHA-256 (first 16 hex chars) of the settings that can change results.

        Logged at the start of every CLI run and stored in every manifest, so
        any output can be traced back to the exact parameter set that produced it.
        Credentials and filesystem paths are excluded: they never change a
        result, and including paths would give the same configuration a
        different hash on every machine.
        """
        safe = self.model_dump(mode="json", exclude=set(_HASH_EXCLUDED_FIELDS))
        blob = json.dumps(safe, sort_keys=True, default=str)
        return hashlib.sha256(blob.encode()).hexdigest()[:16]


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return the process-wide Settings instance (loaded once, cached).

    Tests that need different settings should call Settings(**overrides)
    directly rather than patching this cache.
    """
    return Settings()
