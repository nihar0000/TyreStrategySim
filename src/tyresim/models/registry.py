"""
Save and load fitted-model artifacts with a provenance sidecar.

Every artifact is two files:
  <name>.joblib   the fitted object
  <name>.json     who/what/how: kind, schema version, model version,
                  season, round and race name, training races, data
                  manifest hash, nominations hash, git SHA, config hash,
                  seed, metrics, physics flags and the payload's sha256.

Why the sidecar: anyone holding an artifact (the Streamlit app, a backtest,
a reviewer) can see exactly which data, code and settings produced it
without unpickling anything. Why no timestamp in it: re-running the same
fit must produce byte-identical files, which is how reproducibility is
checked (PROJECT_SPEC §11).

The loader refuses an artifact whose schema version or kind doesn't match,
whose payload doesn't match the sidecar's hash, or that holds the wrong
type: unpickling an object from an older layout fails in confusing ways far
from the cause, or worse, loads and silently means something else.
model_version is recorded for provenance but not checked on load.

Trust boundary: joblib files are pickles, and unpickling can run code. That
is acceptable only because every artifact is produced by this pipeline on
the owner's machine and shipped with the app; artifacts are never accepted
from users or downloaded at runtime. Don't load an artifact you didn't
produce or review.
"""

from __future__ import annotations

import hashlib
import io
import json
from dataclasses import asdict, dataclass, field, fields, replace
from typing import TYPE_CHECKING, Any

import joblib

from tyresim.data.io import write_bytes, write_text

if TYPE_CHECKING:
    from pathlib import Path

SCHEMA_VERSION = 1


class ArtifactError(RuntimeError):
    """An artifact is missing, unreadable or doesn't match what was asked for."""


@dataclass(frozen=True)
class ArtifactMeta:
    """Provenance sidecar for one artifact. All fields are JSON-friendly."""

    kind: str
    model_version: str
    season: int
    round: int | None
    race_name: str | None
    training_rounds: tuple[int, ...]
    data_hash: str
    nominations_hash: str
    git_sha: str
    config_hash: str
    seed: int
    metrics: dict[str, float] = field(default_factory=dict)
    flags: tuple[str, ...] = ()
    # sha256 of the .joblib bytes, set by save_artifact and checked on load:
    # catches a truncated/corrupt payload or a sidecar that belongs to an
    # older payload (the two files are written separately).
    payload_sha256: str = ""
    schema_version: int = SCHEMA_VERSION

    def to_json(self) -> str:
        return json.dumps(asdict(self), indent=2, sort_keys=True, allow_nan=False) + "\n"

    @classmethod
    def from_json(cls, text: str) -> ArtifactMeta:
        """Parse a sidecar; every field must be present (no defaults).

        A truncated or hand-edited sidecar missing "flags" or "schema_version"
        must not load as an unflagged, current-version model.
        """
        raw: dict[str, Any] = json.loads(text)
        missing = sorted({f.name for f in fields(cls)} - set(raw))
        if missing:
            msg = f"sidecar is missing field(s) {missing}"
            raise ValueError(msg)
        raw["training_rounds"] = tuple(raw["training_rounds"])
        raw["flags"] = tuple(raw["flags"])
        return cls(**raw)


def sidecar_path(path: Path) -> Path:
    return path.with_suffix(".json")


def save_artifact(obj: object, meta: ArtifactMeta, path: Path) -> None:
    """Write `obj` to `path` (.joblib) and its sidecar, each atomically.

    Metrics must be finite: NaN in a sidecar would make "byte-identical
    re-run" comparisons and downstream JSON readers misbehave.
    """
    if path.suffix != ".joblib":
        msg = f"artifact path must end in .joblib, got {path}"
        raise ArtifactError(msg)
    buffer = io.BytesIO()
    joblib.dump(obj, buffer, compress=3)
    payload = buffer.getvalue()
    meta = replace(meta, payload_sha256=hashlib.sha256(payload).hexdigest())
    try:
        sidecar = meta.to_json()
    except ValueError as exc:
        msg = f"artifact metadata for {path.name} has a non-finite metric: {exc}"
        raise ArtifactError(msg) from exc
    write_bytes(payload, path)
    write_text(sidecar, sidecar_path(path))


def load_meta(path: Path) -> ArtifactMeta:
    """Read just the sidecar (cheap; doesn't unpickle the model)."""
    side = sidecar_path(path)
    try:
        meta = ArtifactMeta.from_json(side.read_text(encoding="utf-8"))
    except (OSError, ValueError, TypeError) as exc:
        msg = f"cannot read artifact metadata {side}: {exc}"
        raise ArtifactError(msg) from exc
    if meta.schema_version != SCHEMA_VERSION:
        msg = (
            f"{side} has schema_version {meta.schema_version}, this code reads "
            f"{SCHEMA_VERSION}; re-run `tyresim fit --season {meta.season}`"
        )
        raise ArtifactError(msg)
    return meta


def load_artifact[T](path: Path, kind: str, expected_type: type[T]) -> tuple[T, ArtifactMeta]:
    """Load an artifact after checking its sidecar's schema version and kind."""
    meta = load_meta(path)
    if meta.kind != kind:
        msg = f"{path} is a {meta.kind!r} artifact, expected {kind!r}"
        raise ArtifactError(msg)
    try:
        payload = path.read_bytes()
    except OSError as exc:
        msg = f"cannot read artifact {path}: {exc}"
        raise ArtifactError(msg) from exc
    if hashlib.sha256(payload).hexdigest() != meta.payload_sha256:
        msg = f"{path} doesn't match its sidecar's payload hash (corrupt or replaced); re-run fit"
        raise ArtifactError(msg)
    try:
        obj = joblib.load(io.BytesIO(payload))
    # The payload hash already matched, so a failure here means the bytes are
    # a valid file of the wrong shape (e.g. a class that moved since it was
    # saved). Unpickling can fail with almost any exception type (joblib
    # raises KeyError on junk), so every failure becomes an ArtifactError.
    except (MemoryError, RecursionError):
        raise  # a resource problem, not a bad file: don't tell the user to re-fit
    except Exception as exc:  # noqa: BLE001
        msg = f"cannot load artifact {path}: {type(exc).__name__}: {exc}"
        raise ArtifactError(msg) from exc
    if not isinstance(obj, expected_type):
        msg = f"{path} holds a {type(obj).__name__}, expected {expected_type.__name__}"
        raise ArtifactError(msg)
    return obj, meta
