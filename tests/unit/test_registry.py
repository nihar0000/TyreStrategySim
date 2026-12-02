"""Artifact registry: round trip, provenance, refusals, byte-identical re-save."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from tests.synthetic_race import Truth, make_race
from tyresim.config import Settings
from tyresim.models.degradation import DegFit, fit_race
from tyresim.models.registry import (
    SCHEMA_VERSION,
    ArtifactError,
    ArtifactMeta,
    load_artifact,
    load_meta,
    save_artifact,
    sidecar_path,
)

META = ArtifactMeta(
    kind="deg_race",
    model_version="deg-1",
    season=2024,
    round=1,
    race_name="Synthetic GP",
    training_rounds=(1,),
    data_hash="abc",
    nominations_hash="def",
    git_sha="0123abcd",
    config_hash="feed",
    seed=42,
    metrics={"cv_mae": 0.31},
    flags=("thin_data:SOFT",),
)


@pytest.fixture(scope="module")
def fit() -> DegFit:
    cfg = Settings().with_overrides(n_bootstrap=20, cliff_age_grid_size=2, deg_warmup_laps=0)
    return fit_race(
        make_race(Truth(), seed=1),
        season=2024,
        round_num=1,
        race_name="Synthetic GP",
        c_numbers={"HARD": 2, "MEDIUM": 3, "SOFT": 4},
        cfg=cfg,
        rng=np.random.default_rng(0),
    )


def test_round_trip(tmp_path: Path, fit: DegFit) -> None:
    path = tmp_path / "deg" / "2024" / "r01.joblib"
    save_artifact(fit, META, path)
    loaded, meta = load_artifact(path, "deg_race", DegFit)
    assert meta == replace(META, payload_sha256=meta.payload_sha256)
    assert len(meta.payload_sha256) == 64
    np.testing.assert_array_equal(loaded.params, fit.params)
    np.testing.assert_array_equal(loaded.draws, fit.draws)
    assert loaded.spec == fit.spec
    # The read-only guarantees survive the round trip.
    assert not loaded.draws.flags.writeable
    with pytest.raises(TypeError):
        loaded.n_laps["HARD"] = 0  # type: ignore[index]
    with pytest.raises(TypeError):
        loaded.spec.forms["HARD"] = None  # type: ignore[index]


def test_sidecar_is_readable_json_with_provenance(tmp_path: Path, fit: DegFit) -> None:
    path = tmp_path / "r01.joblib"
    save_artifact(fit, META, path)
    raw = json.loads(sidecar_path(path).read_text(encoding="utf-8"))
    for key in ("git_sha", "config_hash", "data_hash", "nominations_hash", "seed"):
        assert key in raw
    assert raw["schema_version"] == SCHEMA_VERSION
    assert "created" not in json.dumps(raw)  # no timestamps: re-runs must be identical
    assert b"\r\n" not in sidecar_path(path).read_bytes()


def test_resave_is_byte_identical(tmp_path: Path, fit: DegFit) -> None:
    a, b = tmp_path / "a.joblib", tmp_path / "b.joblib"
    save_artifact(fit, META, a)
    save_artifact(fit, META, b)
    assert a.read_bytes() == b.read_bytes()
    assert sidecar_path(a).read_bytes() == sidecar_path(b).read_bytes()


def test_wrong_kind_refused(tmp_path: Path, fit: DegFit) -> None:
    path = tmp_path / "r01.joblib"
    save_artifact(fit, META, path)
    with pytest.raises(ArtifactError, match="expected 'pit_loss'"):
        load_artifact(path, "pit_loss", DegFit)


def test_wrong_type_refused(tmp_path: Path) -> None:
    path = tmp_path / "x.joblib"
    save_artifact({"not": "a fit"}, META, path)
    with pytest.raises(ArtifactError, match="expected DegFit"):
        load_artifact(path, "deg_race", DegFit)


def test_schema_version_mismatch_refused(tmp_path: Path, fit: DegFit) -> None:
    path = tmp_path / "r01.joblib"
    save_artifact(fit, replace(META, schema_version=SCHEMA_VERSION + 1), path)
    with pytest.raises(ArtifactError, match="re-run"):
        load_artifact(path, "deg_race", DegFit)


def test_missing_sidecar(tmp_path: Path, fit: DegFit) -> None:
    path = tmp_path / "r01.joblib"
    save_artifact(fit, META, path)
    sidecar_path(path).unlink()
    with pytest.raises(ArtifactError, match="metadata"):
        load_meta(path)


def test_corrupt_sidecar(tmp_path: Path, fit: DegFit) -> None:
    path = tmp_path / "r01.joblib"
    save_artifact(fit, META, path)
    sidecar_path(path).write_text("{not json", encoding="utf-8")
    with pytest.raises(ArtifactError, match="metadata"):
        load_meta(path)


def test_corrupt_payload(tmp_path: Path, fit: DegFit) -> None:
    path = tmp_path / "r01.joblib"
    save_artifact(fit, META, path)
    path.write_bytes(b"garbage")
    with pytest.raises(ArtifactError, match="payload hash"):
        load_artifact(path, "deg_race", DegFit)


def test_truncated_payload(tmp_path: Path, fit: DegFit) -> None:
    path = tmp_path / "r01.joblib"
    save_artifact(fit, META, path)
    path.write_bytes(path.read_bytes()[:-3])
    with pytest.raises(ArtifactError, match="payload hash"):
        load_artifact(path, "deg_race", DegFit)


def test_stale_sidecar_detected(tmp_path: Path, fit: DegFit) -> None:
    path, other = tmp_path / "r01.joblib", tmp_path / "other.joblib"
    save_artifact(fit, META, path)
    save_artifact({"different": "object"}, META, other)
    path.write_bytes(other.read_bytes())  # new payload, old sidecar
    with pytest.raises(ArtifactError, match="payload hash"):
        load_artifact(path, "deg_race", DegFit)


def test_unpickle_failure_is_an_artifact_error(tmp_path: Path, fit: DegFit) -> None:
    import hashlib
    from dataclasses import replace as dc_replace

    from tyresim.models.registry import ArtifactMeta as Meta

    path = tmp_path / "r01.joblib"
    save_artifact(fit, META, path)
    junk = b"not a pickle at all"
    path.write_bytes(junk)
    side = sidecar_path(path)
    meta = Meta.from_json(side.read_text(encoding="utf-8"))
    side.write_text(dc_replace(meta, payload_sha256=hashlib.sha256(junk).hexdigest()).to_json())
    with pytest.raises(ArtifactError, match="cannot load"):
        load_artifact(path, "deg_race", DegFit)


def test_non_finite_metric_refused(tmp_path: Path, fit: DegFit) -> None:
    path = tmp_path / "r01.joblib"
    with pytest.raises(ArtifactError, match="non-finite"):
        save_artifact(fit, replace(META, metrics={"cv_mae": float("nan")}), path)
    assert not path.exists()


def test_suffix_enforced(tmp_path: Path, fit: DegFit) -> None:
    with pytest.raises(ArtifactError, match=".joblib"):
        save_artifact(fit, META, tmp_path / "r01.pkl")
