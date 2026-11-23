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
- ✅ `docs/data_dictionary.md`: written from real OpenF1 data in Phase 1.5 (see below)
- ✅ All checks green: `ruff check`, `ruff format`, `mypy src`, `pytest` (17/17)

### In progress
- (nothing yet)

### Blocked
- (nothing) — the Kaggle blocker is obsolete; the data source is now OpenF1 + Jolpica
  (see Phase 1 decisions and docs/adr/0001).

### Decisions
- 📝 **Data source** (superseded by Phase 1, then ADR 0001): F1TV credentials unavailable and outside budget. Using
  Kaggle (lap times, pit stops) + Jolpica F1 API (free, unauthenticated) for
  stint/compound metadata + f1db for tyre compound details.
  FastF1 kept as `[fastf1]` optional extra for future upgrade.
- 📝 **Driver effects**: Phase 2 will start with fixed effects (Ridge regression);
  MixedLM random effects added as an alternative if the structured model warrants it.
- 📝 **Logging**: `structlog` chosen over stdlib logging for structured JSON output.

---

## Phase 1: Data Pipeline (days 3–6)

> **Superseded by Phase 1.5 below.** The entries in this section describe the first version of
> the pipeline (heuristic SC and traffic rules, Jolpica pit stops, season-wide compounds file,
> string driver IDs). They are kept as history; none of those designs remain in the code.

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

## Phase 1.5: PR-review fixes (2026-11-22, branch `fix/phase1-review`)

A five-agent review of Phase 0–1 found the pipeline gave wrong results while every check passed:
the old traffic rule (lap-time similarity) removed 95.9 % of laps on the dry 2024 Bahrain fixture,
the SC heuristic missed any SC of 3+ laps, OpenF1 "INTERMEDIATE" counted as dry, schema errors were
swallowed, HTTP retries returned empty data, and a partial ingest overwrote other rounds.

### Done ✅
- ✅ Git initialised (baseline commit on `main`), fixes on `fix/phase1-review`
- ✅ Real-data spike: OpenF1 laps/stints/pit/intervals/race_control/weather for 2024 R1, R2, R21;
  `docs/data_dictionary.md` rewritten from observed data
- ✅ Config: frozen, range-validated, YAML typos and missing file fail loudly, SecretStr creds,
  config hash excludes paths
- ✅ Ingest: one retrying HTTP client that raises `IngestError`; OpenF1 for all race data (one
  driver key), per-round files, validate-all-then-write, compound normalisation, manifest rebuilt
  from disk and merged across runs; failed re-ingest keeps the previous good round
- ✅ Clean: rules from official race-control windows (incl. red-flag restarts and restart laps),
  real deleted laps, traffic from `/intervals` (leader's 0.0 gap handled), wet detection from
  compounds + rainfall, leave-one-out slow-only outlier test, saved `race_excluded`,
  `cleaning_report.json` (byte-identical on re-run)
- ✅ CLI: exit codes (1 failure, 2 usage, 3 not implemented), ASCII output, `inspect` rewritten for
  OpenF1, logging crash fixed (stdlib processors with PrintLogger)
- ✅ Tests: all passing, coverage 97 %, sockets blocked in tests, real fixtures for 3 races
  (Bahrain dry, Saudi SC, São Paulo wet, 1.5 MB)
- ✅ Docs: ADR 0001 (OpenF1 + Jolpica), ADR 0002 (exclusion counts disruption; rain needs 3+ min),
  `docs/methodology.md` lap-cleaning section
- ✅ Full 2024 season ingested and cleaned locally: 24/24 rounds ingested, 21 kept, 3 excluded
  (Canada, Britain, São Paulo: the wet races)

### In progress
- 🔄 Second `/pr-review-toolkit:review-pr` done (2026-11-22). Critical items 1–4 fixed (manifest
  row counts, doc figures, real-payload ingest tests, lap-by-lap traffic tests) and QA-verified.
  Next: decide on items 5–15 below, squash-merge to `main`, then plan Phase 2.

### Open review findings (second PR review, items 5–15)
- 5. A 404 from OpenF1 `/pit` is read as "no pit stops" and the round is marked ok
- 6. A replaced (unreadable/old) manifest forgets earlier rounds; a later `--rounds` ingest then
  makes `clean` delete the other rounds' clean files with exit 0
- 7. A disk error mid-write leaves a round with mixed old/new files, still marked ok
- 8. Missing data reads as a good outcome: no interval samples = clean air, unknown interval text
  = no car ahead, missing weather = dry
- 9. Data-quality diagnostics never reach CLI output; `clean` doesn't list non-ok rounds
- 10. Fixtures 1.5 MB (spec: a few hundred KB); `r01/intervals.parquet` 538 KB > the 500 KB
  pre-commit limit
- 11. Type invariants: `Settings.model_copy(update=)` skips validation, `RoundStatus` rules not
  enforced, `Manifest` accepts duplicate rounds, `CleaningReport.exclusion_threshold` unchecked
- 12. `.env`: `TYRESIM_CONFIG_FILE` silently ignored, `TYRESIM_LOG_JSON` rejected; a developer's
  `.env` leaks into tests
- 13. Integration assertions: São Paulo SC/red sequence unasserted; synthetic RED test lacks
  SESSION STARTED
- 14. `clean_season` catches ValueError/KeyError broadly (hides programming errors, no traceback)
- 15. Intermediate commit f5fe75b is not green on its own (fixed by squash-merging the branch)

### Known debt (deferred)
- Docker polish for Phase 5: pin the uv image, non-editable install, `.dockerignore`, trailing
  `:` in `PYTHONPATH`, copy `app/`
- `configs/circuits.yaml` is not loaded by any code; decide in Phase 3 (pit loss) if it's needed
- Ingest 2023, 2025, 2026 seasons (only 2024 done so far)

### Decisions
- 📝 **OpenF1 for all race data** (ADR 0001); Jolpica only for the schedule. `/pit` stop counts
  matched Jolpica on all checked races (43, 19, 35).
- 📝 **Race exclusion counts disruption only** (owner decision, ADR 0002): traffic laps are removed
  but don't push a race over the 50 % line. 2024 with the final code: 21 races kept, versus 16
  under the old rules.
- 📝 **Wet race = wet tyres or ≥ 3 rain samples** (owner decision, ADR 0002): one sensor blip no
  longer excludes a dry race (2024 Spain).
- 📝 **Outlier rule is slow-only and leave-one-out**: false-positive rate on pure noise 0.3 %
  (an earlier two-sided version with the lap inside its own median flagged ~11 %).
- 📝 **Restart lap after SC/VSC/red is flagged** (`track_status_laps_after: 1`).

---

## Phases 2–6
(not started)
