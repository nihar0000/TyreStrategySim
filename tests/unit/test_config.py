"""Unit tests for the Settings config object."""

from __future__ import annotations

from pathlib import Path

import pytest
from pydantic import ValidationError

from tyresim.config import CONFIG_FILE_ENV_VAR, ConfigFileError, Settings, bootstrap_env


class TestSettingsDefaults:
    def test_loads_without_error(self) -> None:
        s = Settings()
        assert s.n_sims > 0

    def test_default_n_sims(self) -> None:
        assert Settings().n_sims == 10_000

    def test_default_random_seed(self) -> None:
        assert Settings().random_seed == 42

    def test_default_seasons_is_tuple(self) -> None:
        s = Settings()
        assert isinstance(s.seasons, tuple)
        assert 2026 in s.seasons

    def test_paths_are_path_objects(self) -> None:
        s = Settings()
        assert isinstance(s.data_dir, Path)
        assert isinstance(s.artifacts_dir, Path)
        assert isinstance(s.reports_dir, Path)

    def test_credentials_not_in_repr(self) -> None:
        s = Settings(f1tv_username="secret_user", f1tv_password="secret_pass")
        text = repr(s) + str(s)
        assert "secret_user" not in text
        assert "secret_pass" not in text
        assert s.f1tv_password.get_secret_value() == "secret_pass"


class TestFrozen:
    def test_settings_cannot_be_mutated(self) -> None:
        s = Settings()
        with pytest.raises(ValidationError):
            s.n_sims = -10  # type: ignore[misc]

    def test_with_overrides_returns_validated_copy(self) -> None:
        s = Settings().with_overrides(n_sims=5)
        assert s.n_sims == 5
        assert Settings().n_sims == 10_000

    def test_with_overrides_rejects_invalid_values(self) -> None:
        # model_copy(update=...) would accept these silently.
        with pytest.raises(ValidationError):
            Settings().with_overrides(n_sims=-5)
        with pytest.raises(ValidationError, match="pit_loss_min_s"):
            Settings().with_overrides(pit_loss_min_s=99.0)


class TestEnvVarOverride:
    def test_env_var_overrides_n_sims(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("TYRESIM_N_SIMS", "5")
        assert Settings().n_sims == 5

    def test_env_var_overrides_random_seed(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("TYRESIM_RANDOM_SEED", "99")
        assert Settings().random_seed == 99

    def test_env_var_overrides_data_dir(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        monkeypatch.setenv("TYRESIM_DATA_DIR", str(tmp_path))
        assert Settings().data_dir == tmp_path

    def test_env_var_beats_yaml(self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
        cfg = tmp_path / "c.yaml"
        cfg.write_text("n_sims: 7\n", encoding="utf-8")
        monkeypatch.setenv(CONFIG_FILE_ENV_VAR, str(cfg))
        monkeypatch.setenv("TYRESIM_N_SIMS", "9")
        assert Settings().n_sims == 9


class TestDotEnv:
    def test_unrelated_dotenv_keys_are_ignored(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        (tmp_path / ".env").write_text("KAGGLE_USERNAME=x\nTYRESIM_N_SIMS=7\n", encoding="utf-8")
        monkeypatch.chdir(tmp_path)
        assert Settings().n_sims == 7

    def test_typo_in_tyresim_dotenv_key_raises(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        (tmp_path / ".env").write_text("TYRESIM_OUTLER_MAD_K=2\n", encoding="utf-8")
        monkeypatch.chdir(tmp_path)
        with pytest.raises(ConfigFileError, match="TYRESIM_OUTLER_MAD_K"):
            Settings()

    def test_config_file_can_come_from_dotenv(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        cfg = tmp_path / "c.yaml"
        cfg.write_text("outlier_mad_k: 4.25\n", encoding="utf-8")
        (tmp_path / ".env").write_text(f"{CONFIG_FILE_ENV_VAR}={cfg}\n", encoding="utf-8")
        monkeypatch.delenv(CONFIG_FILE_ENV_VAR)
        monkeypatch.chdir(tmp_path)
        assert Settings().outlier_mad_k == 4.25

    def test_real_env_var_beats_dotenv_for_config_file(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        (tmp_path / ".env").write_text(f"{CONFIG_FILE_ENV_VAR}=missing.yaml\n", encoding="utf-8")
        monkeypatch.chdir(tmp_path)  # env var (autouse fixture) points at default.yaml
        Settings()  # would raise ConfigFileError if missing.yaml were used

    def test_log_json_is_accepted_in_dotenv(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        (tmp_path / ".env").write_text("TYRESIM_LOG_JSON=1\n", encoding="utf-8")
        monkeypatch.chdir(tmp_path)
        Settings()  # must not raise as an unknown key
        assert bootstrap_env("TYRESIM_LOG_JSON") == "1"

    def test_bootstrap_env_without_dotenv_returns_none(self) -> None:
        assert bootstrap_env("TYRESIM_LOG_JSON") is None

    def test_bootstrap_env_empty_dotenv_value_is_none(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        monkeypatch.delenv(CONFIG_FILE_ENV_VAR)
        (tmp_path / ".env").write_text("TYRESIM_LOG_JSON=\nTYRESIM_CONFIG_FILE\n", encoding="utf-8")
        assert bootstrap_env("TYRESIM_LOG_JSON") is None
        assert bootstrap_env("TYRESIM_CONFIG_FILE") is None  # key without '='

    def test_bootstrap_env_ignores_env_directory(self, tmp_path: Path) -> None:
        (tmp_path / ".env").mkdir()
        assert bootstrap_env("TYRESIM_LOG_JSON") is None

    def test_relative_config_file_in_dotenv_resolves_from_cwd(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        # The documented use: a relative path in .env, run from the project root.
        (tmp_path / "configs").mkdir()
        (tmp_path / "configs" / "alt.yaml").write_text("outlier_mad_k: 4.5\n", encoding="utf-8")
        (tmp_path / ".env").write_text(
            f"{CONFIG_FILE_ENV_VAR}=configs/alt.yaml\n", encoding="utf-8"
        )
        monkeypatch.delenv(CONFIG_FILE_ENV_VAR)
        assert Settings().outlier_mad_k == 4.5

    def test_missing_config_file_named_in_dotenv_raises(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        (tmp_path / ".env").write_text(f"{CONFIG_FILE_ENV_VAR}=nope.yaml\n", encoding="utf-8")
        monkeypatch.delenv(CONFIG_FILE_ENV_VAR)
        with pytest.raises(ConfigFileError, match="nope.yaml"):
            Settings()

    def test_developer_dotenv_in_repo_is_not_read_by_tests(self) -> None:
        # The autouse fixture runs every test in an empty directory.
        assert not Path(".env").exists()


class TestYamlSource:
    def test_yaml_value_is_used(self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
        cfg = tmp_path / "c.yaml"
        cfg.write_text("outlier_mad_k: 4.25\n", encoding="utf-8")
        monkeypatch.setenv(CONFIG_FILE_ENV_VAR, str(cfg))
        assert Settings().outlier_mad_k == 4.25

    def test_unknown_yaml_key_raises(self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
        cfg = tmp_path / "c.yaml"
        cfg.write_text("outlier_mad_K: 9.0\n", encoding="utf-8")
        monkeypatch.setenv(CONFIG_FILE_ENV_VAR, str(cfg))
        with pytest.raises(ConfigFileError, match="outlier_mad_K"):
            Settings()

    def test_missing_yaml_file_raises(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        monkeypatch.setenv(CONFIG_FILE_ENV_VAR, str(tmp_path / "nope.yaml"))
        with pytest.raises(ConfigFileError, match="not found"):
            Settings()

    def test_non_mapping_yaml_raises(self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
        cfg = tmp_path / "c.yaml"
        cfg.write_text("- just\n- a list\n", encoding="utf-8")
        monkeypatch.setenv(CONFIG_FILE_ENV_VAR, str(cfg))
        with pytest.raises(ConfigFileError, match="mapping"):
            Settings()

    def test_empty_yaml_uses_defaults(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        cfg = tmp_path / "c.yaml"
        cfg.write_text("", encoding="utf-8")
        monkeypatch.setenv(CONFIG_FILE_ENV_VAR, str(cfg))
        assert Settings().outlier_mad_k == 3.5

    def test_non_ascii_yaml_reads_as_utf8(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        cfg = tmp_path / "c.yaml"
        cfg.write_text("# γ – race progress\nn_sims: 3\n", encoding="utf-8")
        monkeypatch.setenv(CONFIG_FILE_ENV_VAR, str(cfg))
        assert Settings().n_sims == 3

    def test_shipped_default_yaml_loads(self) -> None:
        # The autouse fixture points TYRESIM_CONFIG_FILE at configs/default.yaml.
        s = Settings()
        assert s.traffic_gap_threshold_s == 1.5


class TestValidators:
    def test_gamma_range_requires_two_elements(self) -> None:
        with pytest.raises(ValidationError):
            Settings(gamma_plausible_range=(-0.1,))  # type: ignore[arg-type]

    def test_gamma_range_requires_min_less_than_max(self) -> None:
        with pytest.raises(ValidationError):
            Settings(gamma_plausible_range=(0.0, -0.1))

    @pytest.mark.parametrize(
        ("field", "value"),
        [
            ("n_sims", 0),
            ("n_bootstrap", 0),
            ("n_top_strategies", 0),
            ("outlier_mad_k", -1.0),
            ("outlier_mad_k", 0.0),
            ("traffic_gap_threshold_s", 0.0),
            ("max_lap_removal_fraction", 0.0),
            ("max_lap_removal_fraction", 7.0),
            ("p_slow_stop", 2.0),
            ("sc_pit_loss_multiplier", 1.5),
            ("sc_venue_prior_events", 0.0),
            ("vsc_pit_loss_multiplier", 0.0),
            ("sc_lap_time_factor_fallback", 1.0),
            ("stint_length_margin", 0.9),
            ("stint_length_quantile", 1.5),
            ("finisher_min_lap_fraction", 0.0),
            ("pit_min_green_stops", 1),
            ("sim_min_stint_laps", 0),
            ("max_stops", 0),
            ("random_seed", -5),
            ("jolpica_max_retries", 0),
            ("openf1_max_retries", 0),
            ("openf1_request_delay_s", -0.1),
            ("http_timeout_s", 0.0),
            ("outlier_rolling_window_laps", 2),
            ("track_status_end_pad_s", -1.0),
            ("outlier_mad_k", float("inf")),
            ("traffic_gap_threshold_s", float("nan")),
            ("max_stops", 4),
            ("http_backoff_base_s", 0.5),
            ("deleted_lap_time_tolerance_s", 1.0),
            ("gap_data_warn_fraction", 0.0),
        ],
    )
    def test_out_of_range_values_rejected(self, field: str, value: object) -> None:
        with pytest.raises(ValidationError):
            Settings(**{field: value})

    def test_nan_cannot_slip_past_gamma_ordering(self) -> None:
        with pytest.raises(ValidationError):
            Settings(gamma_plausible_range=(float("nan"), 0.0))

    def test_pit_loss_min_must_be_below_max(self) -> None:
        with pytest.raises(ValidationError, match="pit_loss_min_s"):
            Settings(pit_loss_min_s=50.0, pit_loss_max_s=5.0)

    def test_sc_lap_factor_range_must_be_ordered(self) -> None:
        with pytest.raises(ValidationError, match="low < high"):
            Settings(sc_lap_factor_plausible_range=(2.0, 1.1))

    def test_stint_cap_must_cover_minimum_stint(self) -> None:
        with pytest.raises(ValidationError, match="stint_max_laps_cap"):
            Settings(sim_min_stint_laps=10, stint_max_laps_cap=8)

    def test_outlier_window_must_be_odd(self) -> None:
        with pytest.raises(ValidationError, match="odd"):
            Settings(outlier_rolling_window_laps=4)

    def test_outlier_min_laps_must_cover_window(self) -> None:
        with pytest.raises(ValidationError, match="outlier_min_laps"):
            Settings(outlier_rolling_window_laps=7, outlier_min_laps=5)

    def test_seasons_must_be_unique(self) -> None:
        with pytest.raises(ValidationError, match="unique"):
            Settings(seasons=(2024, 2024))

    def test_seasons_before_openf1_coverage_rejected(self) -> None:
        with pytest.raises(ValidationError, match="OpenF1"):
            Settings(seasons=(2019, 2024))

    def test_seasons_must_not_be_empty(self) -> None:
        with pytest.raises(ValidationError):
            Settings(seasons=())

    def test_policy_defaults(self) -> None:
        s = Settings()
        assert s.sim_policy_base_plans == 5
        assert s.sim_policy_kinds == [["SC"], ["SC", "VSC"]]

    @pytest.mark.parametrize(
        "kinds",
        [[], [[]], [["RED"]], [["SC", "RED"]], [["sc"]], [["SC"], []]],
    )
    def test_policy_kinds_must_be_non_empty_subsets_of_sc_vsc(self, kinds: object) -> None:
        with pytest.raises(ValidationError):
            Settings(sim_policy_kinds=kinds)

    def test_policy_kinds_vsc_only_allowed(self) -> None:
        assert Settings(sim_policy_kinds=[["VSC"]]).sim_policy_kinds == [["VSC"]]

    def test_policy_base_plans_must_be_positive(self) -> None:
        with pytest.raises(ValidationError):
            Settings(sim_policy_base_plans=0)


class TestConfigHash:
    def test_hash_is_deterministic(self) -> None:
        assert Settings(random_seed=1).config_hash() == Settings(random_seed=1).config_hash()

    def test_hash_changes_on_param_change(self) -> None:
        assert Settings(random_seed=1).config_hash() != Settings(random_seed=2).config_hash()

    def test_hash_excludes_credentials(self) -> None:
        s1 = Settings(f1tv_username="user1", f1tv_password="pass1")
        s2 = Settings(f1tv_username="user2", f1tv_password="pass2")
        assert s1.config_hash() == s2.config_hash()

    def test_hash_ignores_paths(self, tmp_path: Path) -> None:
        assert Settings(data_dir=tmp_path).config_hash() == Settings().config_hash()

    def test_hash_is_16_chars(self) -> None:
        assert len(Settings().config_hash()) == 16


def test_policy_gain_and_confirmation_defaults_and_bounds() -> None:
    s = Settings()
    assert s.sim_policy_min_gain_s == 0.1
    assert s.sim_policy_confirm_z == 2.0
    with pytest.raises(ValidationError):
        Settings(sim_policy_min_gain_s=-0.1)
    with pytest.raises(ValidationError):
        Settings(sim_policy_confirm_z=0.0)


@pytest.mark.parametrize(
    "kinds", [[["SC"], ["SC"]], [["SC", "SC"]], [["SC", "VSC"], ["VSC", "SC"]]]
)
def test_policy_kinds_reject_repeats(kinds: list[list[str]]) -> None:
    with pytest.raises(ValidationError, match="sim_policy_kinds"):
        Settings(sim_policy_kinds=kinds)
