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
- ✅ All checks green at the end of Phase 0: `ruff check`, `ruff format`, `mypy src`, `pytest` (17/17)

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
  (Bahrain dry, Saudi SC, São Paulo wet; 1.2 MB after zstd)
- ✅ Docs: ADR 0001 (OpenF1 + Jolpica), ADR 0002 (exclusion counts disruption; rain needs 3+ min),
  `docs/methodology.md` lap-cleaning section
- ✅ Full 2024 season ingested and cleaned locally: 24/24 rounds ingested, 21 kept, 3 excluded
  (Canada, Britain, São Paulo: the wet races)

### Done after the second review (2026-11-22 to 2026-11-23) ✅
Second `/pr-review-toolkit:review-pr` items 1–4 fixed first, then 5–15:
- ✅ 5. A 404 counts as "no rows" only with OpenF1's "No results found"; empty `/pit` with
  pit-out laps after lap 1 fails the round (`3d1970c`)
- ✅ 6. Unreadable/old manifest is rebuilt from every round whose files are all on disk (`3d1970c`)
- ✅ 7. A round's six tables are staged then swapped in; disk errors keep the old files (`3d1970c`)
- ✅ 8. Missing gap samples flag `flag_missing_data`, unknown interval text and null rainfall
  fail the round, no weather in the race window fails clean (`3d1970c`, `00211e0`)
- ✅ 9. CLI prints data-quality warnings per race and lists rounds not ingested (`3f99331`)
- ✅ 10. Fixtures recompressed with zstd (data byte-identical when read, manifest hashes
  rebuilt): 1.66 MB → 1.21 MB, largest file 360 KB (under the 500 KB hook). Three tiny tables (r02 pits/stints, r21 stints) stay snappy because zstd made them
  a few bytes larger. Still above the
  spec's "a few hundred KB": the three races' `/intervals` tables (~1 MB together) drive the
  traffic rule and its lap-by-lap tests, so trimming them would weaken those tests.
- ✅ 11. Invariants enforced in the types: `Settings.with_overrides()`, `RoundStatus`,
  `Manifest`, `CleaningReport` (`b4e271e`)
- ✅ 12. `TYRESIM_CONFIG_FILE` and `TYRESIM_LOG_JSON` are read from `.env` too (a real env var
  wins); tests run in an empty temp directory, so a developer's `.env` can't leak in
- ✅ 13. São Paulo integration test asserts the VSC (28), SC→red (30–32), restart (33–34) and
  second SC (39–43) laps; synthetic red-flag tests include SESSION STARTED
- ✅ 14. `clean_season` turns only data errors into failed rounds; bugs propagate (`00211e0`)
- ✅ 15. Moot: the review branch is on `main` as individual green commits

### In progress
- 🔄 Next: plan Phase 2 (degradation model) in plan mode, after the owner approves.

### Observations
- A lap with no lap time can't be placed in an SC/VSC window, so `flag_track_status` misses it;
  `flag_missing_data` removes it instead (3 such laps in 2024 São Paulo, all crash laps). The
  cleaning report attributes them to missing data, not track status.
- `main` is 9+ commits ahead of `origin/main` (not pushed).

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

## Phase 2: Degradation model (2026-11-23, branch `feat/phase2-degradation`)

Plan approved 2026-11-23 (owner decisions: curated C-number file; build on 2024, then add
2025 + 2026).

### Done ✅
- ✅ `configs/compound_nominations.yaml`: Pirelli C-number per race from Pirelli press releases
  (URL per entry): 2024 (24), 2025 (24), 2026 (23 announced). The loader validates
  C1–C6, HARD < MEDIUM < SOFT, duplicate keys, and race names against the manifests.
- ✅ Features layer (`features/stints.py`, `FeatureLapsSchema`): tyre age incl. used sets,
  stint ids, C-number, model_ready.
- ✅ `models/degradation.py`: joint per-race fit (γ shared, compound offsets, fixed driver
  effects), Huber regression, form selection by grouped CV (warm-up and cliff, with sign and
  evidence rules), compound-stratified block bootstrap, physics flags; refuses
  unidentifiable races.
- ✅ `models/pooling.py` (empirical Bayes by C-number, never across seasons) and
  `models/registry.py` (joblib + sidecar, payload hash, no timestamps).
- ✅ `eval/deg_validation.py`: anchored-stint protocol; within-race grouped CV vs constant /
  no-fuel-correction / previous race; GBM challenger; LORO and forward chaining; calibrated
  predictive interval (checked on synthetic data).
- ✅ `tyresim fit --season S [--circuit X] [--skip-validation]`: artifacts under
  `artifacts/deg/S/`, reports under `reports/deg/S/` (report.md, fits.json,
  validation.json, curves.html).
- ✅ Tests: synthetic recovery (γ and β within 5 %, unbiased), form selection, bootstrap,
  pooling, registry, validation (no look-ahead, calibration), property tests, end-to-end on
  fixtures (byte-identical re-run). Coverage: models/ 94–100 % per file.
- ✅ Docs: ADR 0003 (model form), 0004 (fixed driver effects), 0005 (season separation,
  C-numbers, artifact granularity); methodology §2; features table in the data dictionary.
- ✅ QA and review:
  - qa-engineer round 1 FAIL (2 MAJOR: bootstrap could drop a thin compound; pooling spread
    collapsed when τ² = 0) → fixed.
  - Round 2 PASS WITH ISSUES (1 MAJOR: biased calibration metric) → fixed in 58eb2f1, with the
    minors.
  - `/pr-review-toolkit:review-pr` (code, tests, silent failures, comments; the type-design
    reviewer was stopped). 1 critical (unweighted τ² turned partial pooling into full pooling)
    and 13 important issues, all fixed in 8f833eb, ad3b429 and a135594.
  - Final re-review of those fixes: 2 important and 2 minor issues, plus QA minors.
    All fixed in 2092cf3:
    - optimiser failures no longer crash validation or lose a race in the bootstrap;
    - a failed `--circuit` refit removes the old model;
    - calibration skips are counted;
    - the pooling se level comes from config.
    qa-engineer: PASS WITH ISSUES (minor only, addressed).
- ✅ Data: 2025 ingested and cleaned (23/24 rounds) and 2026 (21 rounds; Qatar and Abu Dhabi not
  yet raced).
- ✅ Final fits of 2024, 2025 and 2026 at 2092cf3 (every artifact sidecar: git_sha 2092cf36).
  The headline numbers are unchanged from a135594, and the model payloads are byte-identical.
  Reports: `reports/deg/{2024,2025,2026}/report.md`.

### Results (from the final reports)
| | 2024 | 2025 | 2026 |
|---|---|---|---|
| Races fitted / skipped | 20 / 4 | 20 / 3 (+1 not ingested) | 17 / 4 |
| γ (fuel + track) negative at every fitted race | yes | yes | yes |
| Within race: beats constant pace | 19/20 | 14/20 | 12/17 |
| Within race: beats no-fuel-correction | 20/20 | 20/20 | 15/17 |
| Within race: beats previous race (≥ 5 stints) | 15/15 | 11/15 | 11/14 |
| GBM on residuals beats structured | 10/20 | 10/20 | 6/17 |
| Across races: LORO / forward chaining beat constant pace | 6/20, 6/18 | 5/20, 8/19 | 6/17, 7/16 |
| Predictive interval coverage (target 80 %) | 68 % | 68 % | 75 % (77 % before the 2026 restart-lap fix, see Phase 3) |
| Softer degrades faster (compound pairs) | 19/25 | 17/23 | 13/26 |

- **2024 Monaco is now not fitted:** only 178 of 1,000 bootstrap resamples could separate
  fuel from tyre wear, so it is too weakly identified for an honest interval.

### Phase 2 acceptance (PROJECT_SPEC §12)
- ✅ The synthetic test recovers γ and β within 5 % (39/39 degradation tests pass).
- ✅/⚠️ Held-out MAE beats the baselines on most races within a race, every season. ❌ Not across
  races (spec §9 protocol). The owner accepted this as evidence that degradation is
  circuit-specific (methodology §2.8).
- ✅ Softer degrades faster at most circuits in 2024 and 2025. ❌ Not in 2026, where the owner
  accepted it as real 2026 tyre behaviour, backed by F1 Chronicle's timing-data analysis and a
  Pirelli engineer's quote (methodology §2.8). Exceptions are flagged in every report.

### Next
- Open the Phase 2 PR (`feat/phase2-degradation` → `main`) and merge it after review.
- Phase 3: see below.

### Decisions
- 📝 One artifact per season × race holds all compounds (joint γ, correlated draws) (ADR 0005).
- 📝 Warm-up only after a pit stop; cliff and warm-up must have the physical sign; a cliff needs
  β ≥ 0.
- 📝 `deg_min_cv_gain_s` = 0.005 (the gain is averaged over all laps; warm-up touches ~4 %).
- 📝 Pooling uses DerSimonian–Laird τ² and an interval-based se; only β is pooled.
- 📝 Bootstrap resamples must be identifiable; a race needing more than 5 × n attempts is not
  fitted.
- 📝 `write_text` writes LF on every OS; `git_sha` records `-dirty` and is read once per run.
- 📝 2026 Australia: race-control lap 0 accepted (pre-race notices). 2025 Australia stays out:
  car 30's stints contradict each other and the race was wet.
- 📝 `artifacts/` and `reports/deg/` are committed so the app and reviewers can use them.
- 📝 Owner, 2026-11-23: the 2026 "softer not faster" result is real; degradation is treated as
  circuit-specific (new circuits: season-pooled slope with τ² added, Phase 3).

## Phase 3: Pit loss, Safety Car model, simulator (2026-11-24, branch `feat/phase3-simulator`)

Plan approved 2026-11-24. Branched from `feat/phase2-degradation` because the Phase 2 PR isn't
open yet (no `gh` here): open the Phase 2 PR on GitHub first; the Phase 3 PR then targets `main`.

Owner decisions: SC/VSC risk pools a venue across seasons (hand-curated venue key, ADR 0008);
thin compounds are left out of the strategy search; new-circuit forecasting moves to Phase 6; the
soft-tyre bias (below) is documented now and measured/fixed in Phase 4; the 2026 restart-lap bug
is fixed with a full 2026 degradation refit.

### Done ✅
- ✅ Config: venue key per race (`configs/circuits.yaml`, replaces the unused pit-lane priors) and
  Phase 3 settings, each commented; `sc_prior_alpha/beta` removed (`5e81f71`).
- ✅ Typed SC / VSC / red-flag periods from race control (`cb2cd6c`).
- ✅ **Real-data fix (`c8b759c`, refit `3018787`)**: 2026 race control sends red flags as "RED FLAG -
  RACE SUSPENDED" with no flag=RED, and a standing restart after a formation lap left five
  143–165 s laps clean at 2026 Monaco (in its degradation fit). Both fixed; re-cleaning all 68 races
  changes exactly those 5 laps. 2026 refitted: Monaco CV MAE 1.64 → 1.15 s; headline counts
  unchanged; predictive coverage 77 % → 75 %.
- ✅ Race facts per race: distance, real strategies, baseline, stint caps, SC events (`55931d7`).
- ✅ Pit-loss model (`c7bdf75`): green stops against the degradation model's laps (ADR 0009); SC/VSC
  stops to the end of the neutralisation against cars that stayed out; per-race core with the
  median's SE; season slow-stop tail and VSC multiplier from data, leaving the race out.
- ✅ Safety Car model (`82ca4b3`): per-season rates × venue relative risk, lap-1 bump, durations,
  lap-time factors; vectorised timelines with model / off / forced modes.
- ✅ `tyresim fit --models race,deg,pit` and the strategy-inputs report (`55e842c`).
- ✅ Strategy generator (`1aebeeb`), race model + CRN engine + benchmark (`73c031d`), two-stage
  optimiser (`9578036`), `tyresim simulate` / `tyresim optimise` (`19193cc`).
- ✅ Docs (`d99726c`): methodology §3–6, ADRs 0006 (CRN), 0007 (two-stage optimiser), 0008 (venue
  SC history), 0009 (pit-loss reference); data dictionary; CLAUDE.md commands.
- ✅ Artifacts (`e589c66`): race facts and pit loss for 2024–2026; optimiser reports for every
  usable 2026 race (`reports/strategy/2026/`).

### Phase 3 acceptance (PROJECT_SPEC §12)
- ✅ Benchmark under budget: 10k sims × 20 plans × 70 laps in 0.26 s (budget 3 s); CI job added.
- ✅ Property tests pass: monotone in pit loss and in degradation, CRN independence from the plan
  set and order, every generated plan legal, timelines inside the race.
- ✅ `tyresim optimise --season 2026 --circuit japan` prints a ranked table with P10/P50/P90,
  CVaR-90, P(beats baseline), SC sensitivity and pit windows (7 s end to end).

### Results (from the pipeline runs)
- Pit loss: usable models for 18/20 races (2024; Saudi Arabia and Qatar), 20/20 (2025), 14/17
  (2026; Monza, Baku, Las Vegas): the others had < 5 measurable green stops. 20 implausible green
  stops (garage visits, mis-timed laps) were dropped after QA. Same venue across seasons agrees
  within ~1 s (Bahrain 24.5/24.2 s, COTA 21.5/21.5/21.6 s); correlation with OpenF1 lane time per
  stop 0.80 (2024), 0.78 (2025), 0.58 (2026). Slow stops 9–11 % per season. VSC multiplier from
  data 0.70 / 0.57 / 0.82; SC multiplier on config 0.4 (lap-time measurement unstable: season
  medians 0.28 / 0.67 / 0.90).
- Safety Cars: P(any SC/VSC) ~0.5–0.6 per 2024 race, ~0.7–0.9 in 2026 (24 VSCs vs 7 in 2024).
- 2026 optimiser vs the real baseline: 11 of 14 recommendations are one-stops; within 1 s at 5 of
  13 races with a baseline (Belgium, Madrid and Singapore identical), 2.5–8 s at 4, 11–45 s at 4
  (all soft-heavy). Example reports for 2024 Monza (r16) and 2025 Bahrain (r04) are committed.

### Known issues / debt
- **Soft bias (owner-reviewed, to fix in Phase 4):** where the soft is fitted, the optimiser
  prefers soft-heavy plans (2025 Bahrain +31 s vs the real plan, 2026 Barcelona +45 s, pinned
  on the soft stint cap). Cause: noisy, sometimes unphysical per-race compound offsets (2025 Bahrain:
  fresh MEDIUM fitted 0.42 s/lap slower than fresh HARD). Plan: pool compound offsets by C-number
  and add physical-order checks; judge on backtest regret.
- OpenF1 stint boundaries are a lap off at 11 of 68 races. The strategy models repair them
  (snap to the out-lap marker), but the degradation features still read the stint table, so tyre
  ages after a stop can be one lap off at those races (Phase 2 refit needed to fix).
- Phase 4 needs finishing order (top-10 finishers), which isn't ingested: one Jolpica results
  request per round.
- Benchmark regression gate (> 30 %) needs a baseline from the CI runner: commit the first CI
  `benchmark.json` and enable `--benchmark-compare-fail=mean:30%`.
- Not modelled: used sets, tyre allocation, red-flag free tyre change, traffic, standing start.

### Decisions
- 📝 Stops come from the real strategies (out-lap anchored), not `/pit`; `/pit` is used for lane time.
- 📝 A stop's kind is its in-lap status; green in-lap + neutralised out-lap is left out.
- 📝 `pit_min_green_stops` = 5, with the median's standard error sampled in every simulated race.
- 📝 Season-level pit and SC numbers are never saved; they are recomputed from per-race artifacts
  so they can always leave the target race out.
- 📝 The table adds the paired gap to the best plan (P10..P90) and P(beats best), because absolute
  race-time spread is dominated by Safety Cars that hit every plan alike.

### QA
- qa-engineer: PASS WITH ISSUES. 1 MAJOR (implausible single green stops, e.g. a 1091 s garage visit
  at 2026 Australia, entered the pit-loss spread; 3.4 % of its simulated stops cost 0 s) fixed with
  a per-stop plausibility gate and a core spread from non-slow stops. Minors fixed: > 3-stop plans
  rejected, stale pit artifacts refused, one P(any SC) formula, windows labelled per stop; the
  pooled-slope offset and timeline overlap documented. The benchmark regression gate stays open.
- qa-engineer re-run: PASS WITH ISSUES (minor only). Its three minors were fixed too: a race's
  pit-loss median outside 10–40 s is refused, pit models built with another version or slow-stop
  threshold are refused, and pit artifacts are now version "pit-2". Final: 753+ tests pass,
  coverage models/ + sim/ 96 %, ruff and mypy clean.

### PR review (`/pr-review-toolkit:review-pr`, 5 agents: code, tests, silent failures, comments, types)
- Critical, fixed: the baseline row published placeholder zeros (gap, ranks, P(beats best)); stale or
  wrong numbers in docs and comments (SC medians, venue table, 2026 neutralisation counts, the soft
  bias range, the Monaco/Singapore SC claim, the Japan baseline win rate).
- Important, fixed: NaN can't become a ranking; pit artifacts are tied to the race facts too and
  race-facts version / current config are checked; refused pit models no longer feed other races;
  `optimise` writes the canonical report only with default settings and records the search
  settings; compounds without a usable cap are excluded with a reason; the baseline uses
  confirmed stops (race-facts-2); out-of-range VSC share and SC lap factors fall back to config;
  simulate logs its seed and flags; clock() never prints 60 s; 7 surviving mutants now killed.
- Deferred (latent, 0 cases in current data): unplaceable-lap status, unknown tyre age, lap-1
  default for unplaceable periods, forced SC without history, season-deg provenance hash,
  RaceDraws fingerprint, Literal kinds.

### Next
- Open the Phase 2 PR, then the Phase 3 PR.
- Plan Phase 4 (backtest, finishing order, soft-bias fix) in plan mode.

## Phase 4: Backtesting and reports (2026-11-27, branch `feat/phase4-backtest`)

Plan approved 2026-11-27. Owner decisions:
- soft-bias fix = pool fresh-tyre gaps by C-number pair, plus a physical-order guard, judged by
  the backtest with the fix on and off;
- hindsight backtest, clearly labelled (a pre-race forecast is Phase 6);
- regret scored with modelled **and** replayed real Safety Cars;
- after QA: don't pool a pair whose season average is itself inverted;
- after the backtest: the fix is **off by default**.

`feat/phase3-simulator` pushed to origin (PRs to open on GitHub: Phase 2 → main, then Phase 3).

### Done ✅
- ✅ **Official classification** (`0409f83`):
  - Jolpica results as an auxiliary raw table; `tyresim ingest --results-only` backfill.
  - Real-data spike: Jolpica `number` = OpenF1 driver_number, permanentNumber differs.
  - Cross-check: every car with laps is classified, and classified lap counts match within 1.
    68/68 races pass.
  - A failed refresh keeps the old file.
  - race-facts-3 adds positions and `top_finishers()`.
- ✅ **Soft-bias fix (ADR 0010)**:
  - `pool_gaps` (empirical Bayes by C-number pair, sharing `_pool` with slope pooling);
  - anchored `order_guard` (least squares onto 0 ≥ medium ≥ soft, hardest fixed);
  - inverted season averages are not pooled (flag `season_gap_inverted`);
  - season artifact `deg-season-2`; switches `sim_pool_offsets` / `sim_offset_order_guard`
    (default **off**).
- ✅ **SC replay mode**: `replay_timeline`, `sc_mode="replay"`, `RaceModel.sc_events`. CRN: only
  the timeline changes. Also available as `tyresim simulate --sc replay`.
- ✅ **Backtest** (`eval/backtest.py`, `tyresim backtest`):
  - top-10 classified plans vs the recommendation, scored on independent draws (no winner's
    curse);
  - regret under modelled and replayed SC;
  - timing against each driver's own sequence window, plus stop and sequence agreement (ties not
    judged);
  - bias counts per race (used sets, unconfirmed stops, short of distance, outside the search);
  - both variants; a race is kept only if both ran.
- ✅ **Report** (`eval/backtest_report.py`, `tyresim report`): `reports/<season>/index.{md,html}`
  rendered from JSON only, with caveats first, the default variant as headline, fix on vs off,
  the per-race table, skipped rounds, the deg model-vs-baselines table, physics flags and Plotly
  figures.
- ✅ Docs: ADR 0010 (with result), ADR 0011, methodology §6.1 / §6.2 / §7, data dictionary
  (results table), CLAUDE.md commands.
- ✅ Refit 2024–2026 (race payloads byte-identical; new season artifacts; race facts and pit loss
  rebuilt), backtests and reports for all three seasons.

### Results (default settings, fix off; reports/<season>/index.md)
| Season | Races | Median top-10 regret (model / replay) | ≤ 5 s | Timing hit | Stops agree | Sequence agrees |
|---|---|---|---|---|---|---|
| 2024 | 18 | 3.0 / 3.9 s | 12/18 | 44 % | 15/18 | 2/16 |
| 2025 | 20 | 3.1 / 3.1 s | 12/20 | 48 % | 15/19 | 2/17 |
| 2026 | 14 | 8.9 / 8.7 s | 5/14 | 54 % | 11/14 | 4/12 |

- Fix on vs off: timing is lower with the fix on in every season (39/44 %, 41/48 %, 45/54 %) and
  sequence agreement no better, so it is off by default (ADR 0010). Regret isn't comparable across
  variants (each is scored in its own tyre model).
- The model picks the teams' stop count about 4 races in 5, but rarely their compound order. Many
  disagreements are H→M vs M→H, usually a few seconds; the model doesn't simulate the start.
- The largest regrets are soft-heavy recommendations: 2026 Barcelona 47 s, Monaco 43 s, 2025
  Singapore 24 s.

### Phase 4 acceptance (PROJECT_SPEC §12)
- ✅ Full-season backtest reports for 2025 and 2026 (and 2024) with regret, window hit rate and
  the model-vs-baseline tables: `reports/{2024,2025,2026}/index.{md,html}`.

### QA
- Step 1 (results): FAIL (2 MAJOR: a re-ingest during a Jolpica outage deleted results; a malformed
  body aborted the season) → fixed; re-run PASS WITH ISSUES; minors fixed.
- Step 3 (fix): FAIL. 3 MAJOR:
  - an inverted season mean was used as the pooling target (owner chose to skip and flag);
  - the unanchored guard widened the soft's advantage (now anchored);
  - committed season artifacts were refused (refit).
  All fixed.
- Steps 3–5: FAIL. 1 BLOCKER and 2 MAJOR:
  - a stale CLI test;
  - window hits judged across sequences;
  - bias claims not backed by counts.
  Fixed together with the minors (tie handling, winner's curse, HTML sections, 0-stop plans,
  season check). Re-run: PASS WITH ISSUES; its minors fixed.

### PR review (`/pr-review-toolkit:review-pr`, 5 agents, 2026-11-30)
- Critical, fixed:
  - the season reports showed **no physics flags** (fits.json flags are `{code, message}` objects
    and the renderer kept only strings); now always rendered, "None." or "Not available" when
    missing;
  - doc numbers not backed by outputs: ADR 0010 season gaps (now +0.108 / +0.116 s/lap, published
    in the report's new season-gap table), 2025 regret 3.2 → 3.1 s (the report prints 3.1 for both
    variants), the report's 40 % → 39 % (rates now from counts), and the H→M count and slope–offset
    correlation (now described qualitatively).
- Important, fixed:
  - a race with no scorable top-10 plan is skipped with the reason instead of counting as
    backtested;
  - fix on without a season artifact is refused (it ran unpooled under a "pooled" label);
  - the fix-on variant's offsets and flags have their own table;
  - missing report keys raise instead of printing 0, `non_finite` flags are no longer hidden, and a
    missing deg file says "Not available";
  - skip reasons name the variant and the exception, `StrategyError` no longer aborts a season,
    mismatched fix switches fail before any race, and outdated race facts say to refit;
  - a failed results refresh on an ingested round is printed (last_error), and a rejected previous
    results file is logged with why;
  - race model and facts must be the same race; results notes reach the race flags; regret refuses
    NaN; VARIANTS are immutable and checked against Settings;
  - docs: rising regret under replay is Safety Car bad luck, not disagreement; regret isn't
    comparable across variants; 5 s ≈ 0.07–0.10 s/lap; leave-the-race-out list; "any stint on a
    used set"; rounds never ingested are listed as not backtested with the manifest's reason (2025 R1: its
    stints failed schema validation at ingest; 2026 R22-23 not run yet).
  - Tests added for each, plus replay events reaching a model built from facts, summary
    aggregation (median / mean / boundary), the variant columns, wrong-round results, the red flag
    and guard anchoring on a subset.
- backtest-3 (season gaps, notes in flags); 2024–2026 backtests and reports re-run: headline
  numbers unchanged.
- qa-engineer on the fixes: PASS WITH ISSUES, 2 MAJOR, both fixed:
  - the results warning had been put in RoundStatus.last_error, which `clean` reads as "cleaned
    from older files" and a backfill never cleared; it is now IngestResult.results_warnings,
    printed as RESULTS WARNING;
  - rounds never ingested were all labelled "no OpenF1 data"; the report now shows the
    manifest's reason.
  Minors fixed: skip reasons say "both variants" when the cause doesn't depend on the fix; an
  unreadable or outdated season artifact is an error, not "no gaps"; a NaN regret names the plan;
  an ADR sentence not backed by an output reworded; CLI warning and kept-classification tests added.
- Deferred (no wrong numbers today): Literal types for SC / scoring modes and variants, splitting
  RealPlan, frozen arrays and mappings in RaceModel, per-variant config hash in backtest.json,
  RealStrategy.confirmed length check, results-schema position uniqueness.

### Known issues / debt
- Hindsight only. A real pre-race forecast needs FP2 long runs (Phase 6).
- Soft-heavy recommendations: the slopes, not the offsets (ADR 0010 result). Candidates: joint
  pooling of slope and offset (their bootstrap draws are usually strongly anti-correlated), FP2 data, position-aware
  sim.
- A results backfill rewrites the manifest's git_sha / config_hash, and results change the manifest
  content hash that deg artifacts record as data_hash (deg models don't read results). Design note.
- OpenF1 stint boundaries a lap off at 11 races (deg features), the CI benchmark baseline, and the
  Phase 3 deferred latent items are unchanged.

## Phase 5: App, docs, deploy (2026-11-30, branch `feat/phase5-app`)

Plan approved 2026-11-30. Owner decisions: deploy to Streamlit Community Cloud (the owner makes
the repo public and clicks Deploy); commit `data/features/*/rNN/laps.parquet` (68 files, about
1.3 MB) so the Degradation page can plot real laps; branch from `feat/phase4-backtest` and open
the stacked PRs later.

### Done ✅
- ✅ `src/tyresim/app_data.py`: the app's typed, tested layer. It loads races, deg fits, laps and
  report entries; applies the what-if controls (`with_overrides`: Safety Car multiplier capped at
  certainty, pit-loss override recorded as the source); and computes the CRN distribution and
  expected lap times (summing exactly to the stage-1 time).
- ✅ `viz/plots.py`: distribution (raw or race-by-race paired gap to the best plan),
  cumulative-gap, pit-window (stints in compound colours plus window bands) and SC-sensitivity
  figures.
- ✅ `app/`: Home (headline from `reports/backtest`), Degradation, Strategy Simulator (n_sims,
  SC multiplier, pit-loss override, max stops, seed, SC mode), Backtest, Methodology (plus the
  ADRs). Thin pages; `st.cache_*` on the loaders and the optimiser.
- ✅ Deploy:
  - `app/requirements.txt` from `uv export`; CI diffs it against `uv.lock`. A file in the
    entrypoint folder takes precedence on Community Cloud;
  - the app puts `src/` on the path, so no package install is needed;
  - `.streamlit/config.toml`;
  - the Dockerfile now serves the app on port 8501 with the artifacts baked in. The builder uses
    `/app`, so the venv script shebangs resolve;
  - `.dockerignore`.
- ✅ Docs:
  - README, results first: screenshots, backtest and baseline tables, mermaid architecture,
    a 5-command quick start, the deploy steps, limitations and the disclaimer;
  - `docs/MODEL_CARD.md`;
  - methodology §8 "Using the app";
  - CLAUDE.md commands.
- ✅ Tests:
  - `test_app_data.py` and `test_plots.py`;
  - `tests/integration/test_app_smoke.py`: Streamlit AppTest runs every page, every season on
    Degradation and Backtest, and the Strategy page with overrides. Sockets are limited to
    loopback because Windows asyncio needs a local socket pair.
- ✅ Checked by hand in Chrome on the local app: every page renders, and the headline numbers
  match the reports.
- ✅ Benchmark 0.15 s mean (budget 3 s).

### QA (`qa-engineer`)
- Verdict **PASS WITH ISSUES (minor only)**:
  - lint, types and the full suite pass, with coverage at 96 % on models/ and sim/ and 97 %
    overall;
  - app/requirements.txt matches uv.lock;
  - every README and model-card number matches reports/.
- Minors fixed:
  - the baseline gets its own table row when it isn't the best of its sequence;
  - a public `rate_text` replaces the private `_rate` import on Home;
  - a footer on the Degradation error path;
  - a return type on `_distribution`;
  - "adjacent compound pairs" wording.
- Its 12 edge-case tests are committed (`tests/unit/test_app_data_edges.py`), including
  `sc_probability` against the simulator's own draws, within 1.5 points.
- Left as minor:
  - `sc_probability` adds the SC and VSC rates per lap, so it slightly overstates the risk;
  - the Dockerfile copies the whole local data/features folder;
  - the test socket guard doesn't block DNS lookups.

### Phase 5 acceptance (PROJECT_SPEC §12)
- ✅ Public app URL: https://tyre-strategy-sim.streamlit.app/ (Streamlit Community Cloud, `main`,
  Python 3.12), linked from the README (2026-12-03).
- ✅ README has a hero screenshot, headline numbers, an architecture diagram, a quick start in
  ≤ 5 commands and a limitations section.

### Decisions
- 📝 Strategy page distribution defaults to the paired race-by-race gap. Raw race-time boxes are
  dominated by the Safety Car swing that every plan shares, which hides the plan differences.
- 📝 Pit windows are drawn as each plan's stints with window bands, not a heatmap: the same
  information, and it reads like a strategy chart.
- 📝 App UI ranges (n_sims 1k–10k, default 2k; SC multiplier 0–3; pit-loss input 5–60 s) are
  named constants in `app/_shared.py`, not config. They are widget limits, not model thresholds.
- 📝 The spec's "SC-sensitivity toggle" is delivered as a chart of all three scenarios side by
  side (no SC / modelled / one forced), the "Rank, no SC / one SC" table column, and an SC-mode
  selector for the distribution chart. The SC multiplier changes the modelled risk only.

### PR review (`/pr-review-toolkit:review-pr`, 4 agents: code, silent failures, tests, comments)
All README and model-card numbers were re-derived from `reports/` and matched. Fixed:
- **Missing or bad data is now visible, not silent:**
  - Degradation no longer says "No physics flags" when the race isn't in fits.json; it falls back
    to the artifact's flag codes and warns;
  - an unreadable artifact or laps file shows an error, not a traceback;
  - a missing fits.json is reported as "unknown", not "none skipped";
  - Home handles a None regret median and missing backtest reports;
  - the selector lists races it leaves out and why;
  - replay mode says how many real periods it replays, or that there were none.
- **Strategy page:**
  - the baseline's own row no longer shows "0 %" for P(beats baseline), and it is labelled;
  - the pit-loss input is clamped and warns outside the 10–40 s check;
  - the distribution and gap calculations are inside the error handling;
  - widgets are keyed;
  - P(any SC) stays at or below 1 when the scaled rates sum past 1 per lap. A new test caught the
    old formula giving 0 there.
- **Degradation laps can be coloured by driver** (spec §10). The band text now comes from the fit
  (number of draws), not a typed 200.
- **Docker:** the CLI example writes with `--out` (reports/ is read-only for the non-root user),
  and `PYTHONPATH=/app/src`.
- **Docs:**
  - model card: race exclusion (disruption only), the SC multiplier (config) vs the VSC
    multiplier (data), predictive intervals vs the average-curve band, versioning, skip reasons;
  - Backtest page scope, the "model race time" wording, configs/ listed as read.
- **Tests added:**
  - the pit-loss override changes the recommended stop count;
  - SC multiplier 0 makes mean = mean with no SC in the Monte Carlo stage;
  - multiplier 0 equals "off", and forced/replay ignore the multiplier;
  - page runs with a no-baseline race, a race that can't be simulated, every SC mode, laps
    missing, and driver colours;
  - every shipped deg model has its laps, and they are the rows it was fitted on;
  - the loopback guard still blocks other addresses, with proxy variables cleared.
- **Deferred:**
  - pin the uv image in the Dockerfile;
  - raise the `streamlit>=1.40` floor (the pages use 1.4x+ APIs; the lock pins 1.67.0);
  - mark races without a pit-loss model as unsimulable before loading them (the page shows why
    today).

## Pre-Phase 6 close-out (2026-12-02, branch `feat/phase5-app`)

### Done ✅
- ✅ Working tree: `*.docx` is gitignored (the owner's setup guide sits in the repo root).
- ✅ Benchmark regression gate wired in CI (PROJECT_SPEC §8): when
  `tests/benchmark/baseline/ci-ubuntu-py312.json` exists, the benchmark job runs with
  `--benchmark-compare` and `--benchmark-compare-fail=mean:30%`. Until then it warns and skips the
  gate (`--benchmark-compare-fail` alone is a usage error in pytest-benchmark 5.3). Checked locally
  with scratch files: no baseline → warning, exit 0; compared with itself → exit 0; compared with a
  baseline whose times were halved → "Performance has regressed", exit 1.
  - QA (`qa-engineer`) PASS WITH ISSUES (minor only). Fixed: the job now fails if a benchmark
    isn't named in the baseline (pytest-benchmark otherwise skips it and passes, so a renamed test
    would drop the gate; checked with a renamed baseline → `::error::`, exit 1), and the result is
    uploaded even when the gate fails.
  - 📝 Left open: the gate uses the mean of 5 rounds on shared runners. Locally, with another test
    run using the CPU at the same time, the same benchmark came out 2.2x slower, so watch the
    first gated CI runs and move to `median`/`min` or more rounds if it flakes.
- ✅ Clean-clone check (§14 item 1), Windows laptop, fresh clone of `feat/phase5-app` with no `.env`
  and outbound HTTP pointed at a dead proxy: clone 3 s, `uv sync` 17 s, then clean → fit →
  optimise → backtest → report on the committed 2024 fixtures, every step exit 0.
  First (cold) run 119 s; second run 76 s (clean 4 s, fit 53 s, optimise 6 s, backtest 7 s,
  report 6 s). Cold, clone to report is about 139 s, so the "under 2 minutes" target is met
  warm but not cold; fit at the default 200 bootstrap draws is most of it.

- ✅ Clean clone, full test suite (`uv run --offline pytest -q`): exit 0, coverage 97 %, about
  20 minutes on this laptop. The README now says so and gives the quick unit-only command.
- ✅ Stacked PRs merged into `main` with merge commits, CI green on each: #1 Phase 2, #2 Phase 3,
  #3 Phase 4, #4 Phase 5 (2026-12-03). The repo deletes merged head branches automatically, which
  closed the next stacked PR instead of retargeting it (#2, #3): each was restored by recreating
  its base branch at the merged commit, reopening and retargeting to `main`. Next time, retarget
  the next PR to `main` before merging the one below it.
- ✅ CI on the merged `main` (`4619562`) green. Its benchmark result is committed as the regression
  baseline `tests/benchmark/baseline/ci-ubuntu-py312.json` (ubuntu-latest, Python 3.12.16, mean
  0.042 s over 5 rounds), so the > 30 % gate is now active.
- ✅ Deployed on Streamlit Community Cloud: https://tyre-strategy-sim.streamlit.app/. The first
  deploy failed: the app was created on the default Python 3.14 and `pyarrow==19.0.1` (pinned
  `<20`) has no 3.14 wheel, so it tried to build from source without cmake. Recreated on Python
  3.12; the README deploy steps now warn about it.

### Known debt
- `pyarrow>=15,<20` ties the app to Python ≤ 3.13. Raising the cap would let it install on newer
  Python too (a dependency change: ask first, then re-run the suite).

## Phase 6: Reactive Safety Car policies (2026-12-02, branch `feat/phase6-reactive-sc`)

Plan approved 2026-12-02 (stretch item 1 of PROJECT_SPEC §4). Items 2 (FP2 race-weekend mode) and 3
(position-aware sim) come later.

### Done ✅
- ✅ `sim/policy.py`:
  - a policy is a fixed plan plus "box on the first SC (or SC/VSC) between laps a and b";
  - the next stop moves to the first usable deployment lap, if the moved plan obeys the rules;
  - evaluated by simulating the plans a policy can become (the base plus one moved-stop variant per
    lap) with common random numbers, so each race picks its own variant;
  - every window is scored at once by a sort and cumulative sum;
  - the window is chosen on the draws of `seed` and scored on `seed + 1`. 100 % coverage.
- ✅ `tyresim policy` (new CLI command, approved with the plan) and `eval/policy_report.py`:
  - reports in `reports/policy/<season>/rNN.{json,md}` (default settings only, `--out` otherwise);
  - a verdict line, in the terminal, the Markdown and the app: is any *confirmed* rule clearly
    (> 2 paired standard errors) faster than the fastest fixed plan?
- ✅ Config: `sim_policy_base_plans` (5), `sim_policy_kinds` ([SC], [SC, VSC]),
  `sim_policy_min_gain_s` (0.1) and `sim_policy_confirm_z` (2), commented and validated.
- ✅ App: "React to a Safety Car?" section on the Strategy page (table plus a two-bar chart), with
  the page's settings and cached.
- ✅ Docs: ADR 0012, methodology §6.3 and §8, model card and README limitations, CLAUDE.md
  commands.
- ✅ Tests:
  - unit: deployments, variants, realisation, window search against brute force, evaluation
    contract, report, summary line, figure, `base_plans`;
  - property: every variant legal, untriggered races and SC-off equal the fixed plan, the moved
    stop is on a neutralised lap;
  - CLI and fixture end-to-end runs (byte-identical re-run);
  - app smoke: the section renders, and with SC risk 0 there is no reaction;
  - a 3 s budget test (0.7 s locally for 5 plans x 10k races x 70 laps).

### Results (reports/policy/2026, 14 races, default settings, `policy-2`)
- The fastest fixed plan keeps a rule at 8/14 races, all confirmed. The median saving is 0.15 s over
  all 14 races (0.37 s over the 8 with a rule), at most 1.20 ± 0.11 s (China). When the rule fires
  it saves 1.7–4.9 s.
- The other 6 say why:
  - Australia, Miami and Monaco: the final soft stint is already at the soft's cap;
  - Barcelona, Britain and the US GP: no window saved 0.1 s. At the US GP this dropped a 0.01 s
    rule that was noise.
- At 7/14 races a different plan with a confirmed rule is faster than the fastest fixed plan, by
  0.18–0.90 s, each by about 3 or more paired standard errors (2.97 at Miami, 0.04–0.07 s SE).
- Every kept rule is confirmed on the independent races (62/62 rows), and no row has a negative
  average saving.

### Decisions
- 📝 The policy is time-only and single-car: the savings are likely optimistic (the field pits too),
  and they scale with the assumed SC stop cost (0.4). At most one reaction, no extra stop.
- 📝 Owner, 2026-12-02 (after the PR review): a minimum gain (0.1 s on the selection draws) plus
  error bars and a "confirmed" label (saving > 2 SE on the scoring draws). The alternatives were a
  statistical test only, or error bars only.
- 📝 The budget test is a plain timing test, not a pytest-benchmark: the CI regression gate's
  baseline only holds the engine benchmark, and a new benchmark name fails the gate's name check.
- 📝 The CLI and app use the optimiser's best rows (one per compound sequence) plus the baseline as
  base plans (`base_plans`).

### QA (`qa-engineer`)
- Verdict **PASS WITH ISSUES (minor only)**:
  - the policy logic matched an independent lap-by-lap brute force on 48 random cases (1–3 stops,
    SC / SC+VSC / VSC triggers), with 0 mismatches;
  - the winner's-curse claim was verified;
  - 7 of 8 doc numbers matched the reports exactly.
- Fixed:
  - "at least 1.7 s at 8 of 9" (really 7; now "1.6 s at 8 of 9");
  - the median saving now says which races it covers (0.15 s over 14, 0.36 s over the 9 with a
    rule);
  - "useful rule" became "a rule is kept (7 save at least 0.2 s)";
  - the VSC share is quoted for 2026 (77–84 %);
  - the first-lap-only trigger is listed as a limitation;
  - `realise_from_triggers` can't count "no trigger" as a hit for a window ending past the flag;
  - one rule text (`ScPolicy.rule`) for the CLI, report and app, so a one-lap window reads "lap 25"
    everywhere.
- Its tests are committed: a hypothesis brute force of the window search and realisation (it
  caught two deliberately planted bugs), a test that reported numbers come only from the scoring
  draws, and config validation for the new keys.
- A fresh `tyresim policy` run reproduces the published 2026 reports byte for byte.

### PR review (`/pr-review-toolkit:review-pr`, 4 agents: code, tests, silent failures, comments)
No critical issues; the core logic was confirmed independently (no look-ahead, fair per-stop cost
draws, independent seed streams).
- **Important, fixed:**
  - noise-level rules were kept and counted (US GP: 0.014 s, losing more races than it won).
    Fixed with the minimum gain, standard errors and "confirmed" (owner's choice);
  - no spread on any saving: added the saving SE and the paired margin vs the fastest fixed plan
    with its SE;
  - the verdict line could call a losing rule a win or flip signs, and it never reached the
    terminal (an earlier edit had silently missed). It now names a rule only when confirmed and
    > 2 SE faster, and it prints everywhere;
  - "no reaction" covered four different situations: each row now states its reason.
- **Medium, fixed:**
  - the baseline note in the report header;
  - `StrategyError` caught, and failures logged with context in the CLI and the app;
  - a notice when fewer plans than `--base` survive the screen;
  - the chart leaves a gap ("no rule") instead of a 0 s bar, and the app says why when nothing
    reacts;
  - the config validator names the bad option and rejects repeats.
- **Docs, fixed:**
  - the SC stop cost (0.4) is stated as assumed everywhere it matters;
  - "no reaction to a second SC" (wrong: the rule skips unusable laps and keeps watching) became
    "at most one reaction per race";
  - "usually 5–20 variants" became 0–54, median 14; "~1,000 windows" became hundreds, up to
    about 3,000;
  - "upper bound" became "likely optimistic";
  - the README's "median race" wording;
  - the trigger defined precisely (a Safety Car that *starts* in the window).
- **Tests added:**
  - trigger-option choice (VSC-only race, cheap-SC/full-price-VSC race);
  - row order;
  - every summary branch word for word;
  - a deterministic window check. It ends on lap 11, not the reviewer's predicted 14: a 4-lap SC
    starting on lap 12-14 still covers the planned lap-15 stop, so reacting gains nothing;
  - the statistics invariants against the scoring draws;
  - the variant trick equals simulating each plan alone (replacing a test that couldn't fail);
  - `moved()` moves exactly the next stop;
  - minimum gain, reasons, thresholds;
  - the pit-loss override reaches the policy;
  - config repeats.

## Phase 6, items 2 and 3
(not started)
