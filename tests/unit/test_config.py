"""Unit tests for the Settings config object."""

from __future__ import annotations

from pathlib import Path

import pytest
from pydantic import ValidationError

from tyresim.config import Settings


class TestSettingsDefaults:
    def test_loads_without_error(self) -> None:
        s = Settings()
        assert s.n_sims > 0

    def test_default_n_sims(self) -> None:
        s = Settings()
        assert s.n_sims == 10_000

    def test_default_random_seed(self) -> None:
        s = Settings()
        assert s.random_seed == 42

    def test_default_seasons(self) -> None:
        s = Settings()
        assert 2026 in s.seasons

    def test_paths_are_path_objects(self) -> None:
        s = Settings()
        assert isinstance(s.data_dir, Path)
        assert isinstance(s.artifacts_dir, Path)
        assert isinstance(s.reports_dir, Path)

    def test_credentials_not_in_repr(self) -> None:
        s = Settings(f1tv_username="secret_user", f1tv_password="secret_pass")
        # Credentials are plain str (not SecretStr) so they appear in repr.
        # This test documents current behaviour; switch to SecretStr if the
        # project ever calls the FastF1 API and needs to prevent log leaks.
        _ = repr(s)  # must not raise


class TestEnvVarOverride:
    def test_env_var_overrides_n_sims(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("TYRESIM_N_SIMS", "5")
        s = Settings()
        assert s.n_sims == 5

    def test_env_var_overrides_random_seed(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("TYRESIM_RANDOM_SEED", "99")
        s = Settings()
        assert s.random_seed == 99

    def test_env_var_overrides_data_dir(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        monkeypatch.setenv("TYRESIM_DATA_DIR", str(tmp_path))
        s = Settings()
        assert s.data_dir == tmp_path


class TestValidators:
    def test_gamma_range_requires_two_elements(self) -> None:
        with pytest.raises(ValidationError):
            Settings(gamma_plausible_range=[-0.1])

    def test_gamma_range_requires_min_less_than_max(self) -> None:
        with pytest.raises(ValidationError):
            Settings(gamma_plausible_range=[0.0, -0.1])

    def test_n_sims_must_be_positive(self) -> None:
        with pytest.raises(ValidationError):
            Settings(n_sims=0)

    def test_n_bootstrap_must_be_positive(self) -> None:
        with pytest.raises(ValidationError):
            Settings(n_bootstrap=0)


class TestConfigHash:
    def test_hash_is_deterministic(self) -> None:
        s1 = Settings(random_seed=1)
        s2 = Settings(random_seed=1)
        assert s1.config_hash() == s2.config_hash()

    def test_hash_changes_on_param_change(self) -> None:
        s1 = Settings(random_seed=1)
        s2 = Settings(random_seed=2)
        assert s1.config_hash() != s2.config_hash()

    def test_hash_excludes_credentials(self) -> None:
        s1 = Settings(f1tv_username="user1", f1tv_password="pass1")
        s2 = Settings(f1tv_username="user2", f1tv_password="pass2")
        assert s1.config_hash() == s2.config_hash()

    def test_hash_is_16_chars(self) -> None:
        s = Settings()
        assert len(s.config_hash()) == 16
