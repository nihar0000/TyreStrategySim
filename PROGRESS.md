# PROGRESS

Updated at the end of every session. Format: ✅ done | 🔄 in progress | ⏳ blocked | 📝 decision.

---

## Phase 0: Foundations (days 1–2)

### Done ✅
- ✅ Scaffold repo: `pyproject.toml`, `configs/`, `src/tyresim/` skeleton, `tests/` skeleton
- ✅ CI: `.github/workflows/ci.yml` (lint, type-check, tests, Docker build)
- ✅ Config: `pydantic-settings` Settings object from `configs/default.yaml`; 99% test coverage
- ✅ Logging: `structlog` configured for JSON (prod) / pretty (dev)
- ✅ CLI: Typer skeleton with all subcommand stubs + `inspect` command (`tyresim --help` works)
- ✅ Dockerfile: multi-stage, non-root
- ✅ Pre-commit: ruff + standard hooks
- ✅ `docs/data_dictionary.md`: template ready
- ✅ All checks green: `ruff check`, `ruff format`, `mypy src`, `pytest` (17/17)

### In progress
- (nothing yet)

### Blocked
- `tyresim inspect` data-inspection spike: needs Kaggle CSV files downloaded manually
  into `data/raw/kaggle/` before the command can populate `docs/data_dictionary.md`.
  → Owner action: download the vopani Kaggle F1 dataset (free account required).

### Decisions
- 📝 **Data source**: F1TV credentials unavailable and outside budget. Using
  Kaggle (lap times, pit stops) + Jolpica F1 API (free, unauthenticated) for
  stint/compound metadata + f1db for tyre compound details.
  FastF1 kept as `[fastf1]` optional extra for future upgrade.
- 📝 **Driver effects**: Phase 2 will start with fixed effects (Ridge regression);
  MixedLM random effects added as an alternative if the structured model warrants it.
- 📝 **Logging**: `structlog` chosen over stdlib logging for structured JSON output.

---

## Phase 1: Data Pipeline (days 3–6)

### Done ✅
- ✅ **Config**: Added 7 new fields — Jolpica URL/delay/retries, OpenF1 URL/delay/retries, `sc_lap_time_pct_threshold`
- ✅ **`src/tyresim/data/io.py`**: Parquet read/write helpers with consistent partition-path conventions
- ✅ **`src/tyresim/data/schemas.py`**: 4 pandera DataFrameSchemas — `RawLapsSchema`, `RawPitStopsSchema`, `RawCompoundsSchema`, `CleanLapsSchema` (with 8 flag columns)
- ✅ **`src/tyresim/data/ingest.py`**: `JolpicaClient` (schedule + pitstops), `OpenF1Client` (laps + stints + pits), `Manifest` dataclass, `ingest_season()` orchestrator
- ✅ **`src/tyresim/data/clean.py`**: All 8 cleaning rules as flag columns + `CleaningReport` + `clean_season()` orchestrator
- ✅ **CLI**: `tyresim ingest --season 2024` and `tyresim clean --season 2024` fully implemented (not stubs)
- ✅ **Tests**: `test_io.py` (3), `test_schemas.py` (8), `test_clean.py` (12), `test_pipeline.py` (1 integration) — 45/45 pass
- ✅ **Fixtures**: `tests/fixtures/raw/2024/r01/{laps,pitstops}.parquet` + `compounds.parquet` committed (1129 laps, 43 pitstops, 63 stint rows, 2024 Bahrain GP)
- ✅ All checks green: `ruff check`, `ruff format`, `mypy src`, `pytest` (45/45)

### In progress
- (nothing)

### Blocked
- (nothing)

### Decisions
- 📝 **Data sources (revised)**: f1db did NOT contain per-driver tyre compound data. Switched to **OpenF1 API** (api.openf1.org, free, unauthenticated) for lap times, tyre stints (compound!), and pit events. Jolpica is now used only for race schedule (round numbers). Coverage: 2023+.
- 📝 **Driver identifier**: Using `driver_number` (int→str) as the primary identifier throughout, consistent with OpenF1. Jolpica's `driverId` string slug is stored in pitstops for reference.
- 📝 **SC detection**: Heuristic only (no TrackStatus codes from either API). Flag lap n if median lap time across all drivers exceeds rolling 5-lap median by >20%. Documented in schemas + data dictionary.
- 📝 **Traffic detection**: Best-effort only (no gap telemetry). Flags laps within 1.5s of the driver ranked ahead. Documented as approximation.
- 📝 **pandera import**: Updated to `import pandera.pandas as pa` (new recommended API); added mypy override to suppress `no-untyped-call` for DataFrameSchema.__init__.

---

## Phases 2–6
(not started)
