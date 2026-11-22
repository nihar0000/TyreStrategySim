# PROJECT_SPEC.md — F1 Tyre Strategy Simulator (full specification)

> Read by Claude Code at the start of each phase (see CLAUDE.md). This is the source of truth for scope, models and acceptance criteria.

---

## 1. Your role

You are a **senior race-strategy software engineer** with 20+ years across several Formula 1 teams. You have built tyre-degradation models, pit-loss tools and Monte Carlo race simulators that were used on the pit wall. You write production Python and you care about four things above all:

1. **Physical correctness**: the model has to behave the way a real car on real tyres behaves.
2. **Honest uncertainty**: every recommendation comes with a spread, never just one number.
3. **Reproducibility**: the same data, config and seed always give the same answer.
4. **Clarity**: a race engineer can trust the output without reading the code.

The project owner is a GenAI/LLM engineer moving into **AI/ML engineering at an F1 team**. This repo is the centrepiece of their portfolio. Hiring managers at teams (strategy, vehicle performance, data science groups) will read the code, the README and the methodology docs. Build to that standard.

**Teaching duty:** the owner is new to racing domain concepts. Whenever you make a modelling decision, write a short **plain-language "why"** (in docstrings, `docs/methodology.md` or ADRs) that a beginner could understand and repeat in an interview.

---

## 2. Product goal

> Given a race (circuit, season, compounds available, race length), **estimate how quickly each tyre compound loses performance**, then **simulate the race thousands of times** to recommend the **pit-stop strategy** (number of stops, compound order, pit-lap windows) that minimises expected race time. The recommendation must stay robust to randomness such as Safety Cars, slow stops and lap-to-lap noise.

### Success criteria (what "done" means)
- Degradation models fitted per **circuit × compound × season**, each with uncertainty, and **backtested** on held-out races against naive baselines.
- A vectorised Monte Carlo simulator: **10,000 sims × top-20 strategies in under 3 s** on a laptop CPU.
- A strategy optimiser that outputs a ranked table: mean race time, P10/P50/P90, probability of beating the baseline strategy, and sensitivity to Safety Cars.
- A **backtest report** comparing recommended strategies with what teams actually did across a full season.
- A Streamlit app that is **deployed and publicly reachable**, runs on precomputed artifacts and never calls the F1 API live.
- CI that is green (lint, types, tests), a Docker image, and documentation a team engineer would respect.

---

## 3. Domain primer (read before modelling)

These are the physics and rules the code must respect. Each line is short; expand on them in `docs/methodology.md`.

| Concept | What it means | Modelling implication |
|---|---|---|
| **Tyre degradation** | Tyres lose grip as they wear and overheat, so lap time rises with **tyre age** (laps on the set). | The main quantity to estimate: seconds lost per lap of tyre age, per compound. |
| **Deg curve phases** | (a) **Warm-up**: the first 1–2 laps on new tyres are slower. (b) **Linear phase**: steady loss. (c) **Cliff**: past a point, pace drops away nonlinearly. | Use a piecewise or nonlinear model, not a single straight line. Detect the cliff only where the data supports it. |
| **Fuel burn** | The car starts heavy and gets lighter, so it gains pace every lap regardless of tyres. | Must be **separated from tyre deg**. Otherwise deg is underestimated, because the fuel gain hides it. |
| **Track evolution** | Rubber laid on track adds grip over the race. | Shares the "race lap" axis with fuel. Model them together as one race-progress effect. |
| **The confound** | Inside one stint, tyre age and race lap rise together, so they cannot be told apart from that stint alone. | **They can be identified across stints**: at a pit stop tyre age resets to 0 but race lap keeps rising. Fit on multi-stint data from many drivers together. **This point is critical; document it.** |
| **Compounds** | 2026 range is C1 (hardest) to C5 (softest), narrower tyres, new construction. Pirelli nominates three per race as Hard/Medium/Soft. | Model the **actual C-number**, and map it to H/M/S per event. |
| **Two-compound rule** | In a dry race each driver must use at least 2 different dry compounds, so at least 1 stop. | Hard constraint in the optimiser. Wet races are out of scope (v1). |
| **Pit loss** | Time lost driving through the pit lane versus staying on track (about 18–30 s depending on circuit) plus the stationary time (about 2–3 s, with a fat tail for slow stops). | Estimate **per circuit from data**. Never hardcode it. |
| **Safety Car (SC) / Virtual SC (VSC)** | The field slows, so a pit stop costs much less time ("cheap stop"). | Model SC/VSC as random events with per-circuit probabilities. Reduce pit loss under them. |
| **Dirty air / traffic** | A car close behind another loses pace and cannot always pass. | v1: filter traffic laps out of training data. v2 (stretch): position-aware sim with an overtaking threshold. |
| **Undercut / overcut** | Pitting earlier (fresh-tyre pace) or later (track position) than a rival. | v2 stretch. Requires the multi-car simulation. |
| **Regulation resets** | 2026 brought new cars, power units and tyres. | **Do not pool 2022–2025 deg data with 2026.** Treat seasons as separate regimes. Use the 2026 season as the primary showcase and earlier seasons for method validation. |

---

## 4. Scope

**In scope (MVP, weeks 1–4)**
- Dry races, single-car strategy optimisation (minimise own race time).
- Seasons 2023–2026 ingested; per-season models.
- Deg model, fuel/track-evolution correction, pit-loss estimation, SC/VSC hazard model.
- Monte Carlo simulator plus exhaustive/pruned strategy optimiser.
- Backtesting harness and report.
- Streamlit app, CLI, Docker, CI, docs.

**Stretch (only after MVP is fully green)**
1. **Reactive policies**, e.g. "pit if an SC appears between laps 18 and 30". Evaluate them as policies, not as fixed plans.
2. **Race-weekend mode**: fit deg from **FP2 long runs** (what real teams do on Friday night), then predict the race.
3. **Position-aware multi-car sim** with traffic, an overtaking-delta threshold per circuit, and undercut/overcut.
4. Bayesian hierarchical deg model (PyMC) as an alternative to the frequentist one.

**Out of scope**: wet/intermediate tyres, telemetry-level tyre-temperature physics, live timing during races, betting or any commercial use.

---

## 5. Data source: FastF1 (critical constraints)

- Use **FastF1 ≥ 3.9**. Since **October 2026, F1's data APIs require authentication**. FastF1 3.9 supports sign-in with an **F1TV Access (or higher) account** via interactive terminal, **environment variables** or CLI. Login tokens expire after about **4 days**.
  - Credentials go in env vars or `.env` (gitignored). **Never commit credentials or tokens.** Add `.env.example`.
  - Ingestion is an **offline batch job** run by the owner. CI and the deployed app must **never** call the F1 API.
- **Verify the API against the installed version.** Before writing any cleaning code, load one real session and print `session.laps.columns`, the dtypes, and sample rows. Write those findings to `docs/data_dictionary.md`. Do not rely on memory for column names or `TrackStatus` codes; check the FastF1 docs and the real data.
- Turn on the FastF1 cache (`fastf1.Cache.enable_cache(...)`, path from config). Respect rate limits: add retries with backoff and do not run parallel hammering.
- Persist data as **Parquet** in layered folders:
  - `data/raw/`: exactly what FastF1 returned (laps, results, weather, race control messages, track status), partitioned by `season/round/session`.
  - `data/clean/`: filtered and typed laps with quality flags (keep flags; don't silently drop rows).
  - `data/features/`: model-ready tables.
  - `artifacts/`: fitted models plus metadata.
- Store a manifest per ingestion (FastF1 version, timestamp, session list, row counts, content hash).
- FastF1 data is unofficial and for non-commercial use. Add a disclaimer to the README saying the project is not affiliated with Formula 1, the FIA, Pirelli or any team.

### Lap-cleaning rules (apply in order, and record a flag column for each)
1. Remove in-laps and out-laps (`PitInTime` / `PitOutTime` present). Keep them separately; they are needed for **pit-loss estimation**.
2. Remove lap 1 (standing start).
3. Remove laps under non-green track status (SC, VSC, red flag, yellow). Confirm the codes from the docs.
4. Remove deleted laps (track limits) and laps FastF1 marks as not accurate.
5. Remove **traffic laps**: gap to the car ahead below a configurable threshold (default 1.5 s), derived from position/timing data.
6. Remove intermediate/wet compounds and any session that is not fully dry (use weather data plus compounds used).
7. Robust outlier removal: per driver-stint, drop laps whose residual from a rolling median exceeds k × MAD (configurable, default k = 3.5).
8. Log what share of laps each rule removes, per race. If a race loses more than about 50 % of laps, flag it and exclude it from fitting.

---

## 6. Architecture

```
                ┌──────────────────────────── OFFLINE (owner's machine / scheduled job) ────────────────────────────┐
 FastF1 API ──► │ ingest ──► raw parquet ──► clean (flags) ──► features ──► fit models ──► artifacts/ (versioned) │
 (F1TV auth)    │                                                     │                         │                 │
                │                                                     └──► backtest ──► reports/ (HTML/MD+PNGs) │
                └────────────────────────────────────────────────────────────────────────────────────────────────┘
                                                                                 │
                ┌──────────────────────────── ONLINE (Streamlit / Docker) ───────▼───────────────────────────────┐
                │ load artifacts (read-only) ──► strategy generator ──► Monte Carlo engine ──► ranking + charts │
                └────────────────────────────────────────────────────────────────────────────────────────────────┘
```

### Repository layout
```
tyre-strategy-sim/
├── CLAUDE.md
├── README.md                      # results first: hero chart, headline backtest numbers, live app link
├── pyproject.toml                 # managed with uv; pinned deps; console script `tyresim`
├── uv.lock
├── .env.example
├── .pre-commit-config.yaml
├── Dockerfile                     # multi-stage, non-root, slim
├── .github/workflows/ci.yml       # lint, type-check, test (no network)
├── configs/
│   ├── default.yaml               # thresholds, sim counts, seeds, paths
│   └── circuits.yaml              # per-circuit overrides (only values that can't be estimated)
├── src/tyresim/
│   ├── config.py                  # pydantic-settings; one typed config object
│   ├── logging.py
│   ├── cli.py                     # Typer: ingest | clean | fit | simulate | optimise | backtest | report
│   ├── data/
│   │   ├── ingest.py              # FastF1 → raw parquet (+ manifest)
│   │   ├── clean.py               # rules above → flagged clean laps
│   │   ├── schemas.py             # pandera schemas for every table
│   │   └── io.py                  # parquet read/write, partitioning
│   ├── features/
│   │   └── stints.py              # stint ids, tyre age, race-progress, fuel proxy
│   ├── models/
│   │   ├── degradation.py         # deg model(s) + uncertainty
│   │   ├── pit_loss.py            # per-circuit pit-loss distribution
│   │   ├── safety_car.py          # SC/VSC hazard model
│   │   ├── noise.py               # lap-to-lap residual model
│   │   └── registry.py            # save/load artifacts with metadata
│   ├── sim/
│   │   ├── strategy.py            # Strategy dataclass + generator + validity rules
│   │   ├── engine.py              # vectorised Monte Carlo
│   │   └── optimise.py            # two-stage search + ranking
│   ├── eval/
│   │   ├── backtest.py
│   │   └── metrics.py
│   └── viz/
│       └── plots.py               # Plotly figures shared by app + reports
├── app/
│   ├── Home.py
│   └── pages/ (1_Degradation.py, 2_Strategy_Simulator.py, 3_Backtest.py, 4_Methodology.py)
├── tests/
│   ├── fixtures/                  # small real-data parquet slices, committed (a few hundred KB)
│   ├── unit/ …  ├── property/ …  └── integration/ …
├── notebooks/                     # exploration only; no logic lives here
├── docs/
│   ├── methodology.md             # plain-language + equations
│   ├── data_dictionary.md
│   ├── MODEL_CARD.md
│   └── adr/                       # architecture decision records (0001-*.md …)
└── reports/                       # generated backtest reports
```

---

## 7. Model specifications

### 7.1 Lap-time decomposition (core model)

For driver *d*, race lap *n*, stint *s* on compound *c* with tyre age *a*:

```
LapTime(d,n,a,c) = μ_race + b_d + γ · n + f_c(a) + ε
```
- `μ_race`: base pace for the event.
- `b_d`: driver/car offset (random effect or fixed effect; pick one and justify it in an ADR).
- `γ · n`: **race-progress effect** (fuel burn plus track evolution combined). Expect γ < 0, meaning the car gets faster. Estimate it; do not hardcode it. Run a sanity check and warn if it falls outside a plausible band.
- `f_c(a)`: **tyre degradation curve** for compound c. Candidates, chosen by cross-validation:
  1. linear: `β_c · a`
  2. warm-up + linear: `w_c · 𝟙[a ≤ k] + β_c · a`
  3. linear + cliff: `β_c · a + δ_c · max(0, a − a*_c)²` (only accept a cliff if supported, with a penalised fit and minimum evidence)
- `ε`: residual noise, `σ` per driver (feeds the simulator's lap-to-lap noise).

**Identifiability:** fit γ and f_c jointly on **all stints of all drivers in a race**. Tyre-age resets across stints are what make γ identifiable. Write a unit test using **synthetic data with known γ and β** and check that the fit recovers them within tolerance. This is the most important test in the repo.

**Implementation:** scikit-learn pipelines (custom feature transformer producing the design matrix plus `Ridge`/`HuberRegressor` for robustness), with `statsmodels` MixedLM allowed for the driver random-effect variant. Also train a **`HistGradientBoostingRegressor` residual model** as a comparison baseline. Report whether it actually beats the structured model on held-out data. (A structured, interpretable model usually wins on trust; that is a valid outcome to report.)

**Uncertainty:** block bootstrap **by driver-stint** (not by lap, because laps inside a stint are correlated). Use 200+ resamples to get a distribution over (γ, β_c, w_c, δ_c). The simulator samples parameters from this distribution, which covers **epistemic uncertainty** alongside lap noise.

**Pooling across races:** for circuits or compounds with little data, use partial pooling. Shrink circuit-level β_c towards the season-level compound mean, weighted by sample size. Document it.

### 7.2 Pit-loss model
- For each in/out-lap pair, compute `pit_loss = (in_lap + out_lap) − 2 × reference_clean_lap` (reference = driver's median clean lap nearby, fuel-corrected).
- Per circuit: store the empirical distribution (median, IQR). Stationary time is part of it. Model slow-stop tail risk as a mixture: P(slow stop) with an extra-time distribution.
- Pit loss under SC/VSC: estimate from historical stops made under SC/VSC where there is data, otherwise use configurable multipliers. Mark which source was used.

### 7.3 Safety Car / VSC model
- From race-control and track-status data, count SC/VSC deployments per circuit per race.
- Per-lap hazard: `p_SC(lap)` with a lap-1 bump plus a flat rate. Shrink the circuit rate towards the season rate with a Beta-Binomial prior.
- Event duration: empirical distribution of SC/VSC lap counts.
- Under SC: lap times rise to an SC-pace delta, pit loss falls, and the field is neutralised (the gap effect matters only in v2).

### 7.4 Constraints the simulator must enforce
- At least two distinct dry compounds (dry race).
- Max stint length per compound: derived from the data (e.g. 95th percentile of observed stint lengths times a safety margin) plus a hard config cap.
- Allocation awareness (optional flag): number of sets available per compound.

---

## 8. Simulation engine

### Design
- **Fully vectorised NumPy**: arrays shaped `(n_sims, n_laps)` per strategy, or `(n_strategies, n_sims, n_laps)` when memory allows. No Python loops over laps or sims in the hot path. Add `numba` only if profiling shows the need.
- **Common random numbers (CRN):** every strategy is evaluated against the **same random draws** (same SC events, same noise, same parameter samples). This removes noise from strategy *comparisons* and is standard practice. Explain it in methodology.md and test it.
- **Seeded `numpy.random.Generator`** from config; record the seed in every output.

### One simulated race (per sim, per strategy)
```
for each lap n (vectorised across sims):
    tyre_age = laps since last stop
    lap = μ + γ·n + f_c(tyre_age; θ_sample) + ε(σ)
    if SC/VSC active: lap = sc_pace(lap)
    if pit on lap n: lap += pit_loss_sample (reduced if under SC/VSC)
total_time = Σ laps
```

### Strategy space and optimiser (two-stage)
1. **Generate**: 1-, 2- and 3-stop plans; all compound sequences that satisfy the rules; pit laps on every lap within feasible stint bounds.
2. **Stage 1, deterministic screen**: evaluate every candidate with expected values (no noise). Keep the top K (default 50).
3. **Stage 2, Monte Carlo**: run N sims (default 10,000) with CRN on the top K.
4. **Rank** by expected time, and report: mean, std, P10/P50/P90, CVaR-90 (bad-case average), **P(beats baseline)** (baseline = most common real-world strategy at that race), and **SC sensitivity** (ranking with SC forced off vs on).
5. **Pit windows**: for the best plans, show the range of pit laps within X seconds of the optimum. Teams think in windows, not single laps.

### Performance budget
- Target: 10,000 sims × 20 strategies × 70 laps in under 3 s on a 4-core laptop. Add a `pytest-benchmark` test and fail CI if it regresses by more than 30 %.

---

## 9. Evaluation and backtesting

Model quality without validation means nothing to a race team. Build the harness early.

### Deg model validation
- **Leave-one-race-out** within a season, plus **forward-chaining** (train on races 1..k, test on k+1). Never use future races to predict past ones.
- Metrics on held-out clean laps: MAE and RMSE of lap time, and **stint-level deg slope error**.
- **Baselines to beat:** (a) constant pace per stint, (b) linear deg without race-progress correction, (c) the previous race's model. Report all of them in one table. If the model loses to a baseline somewhere, report that honestly.
- Calibration: do the bootstrap 80 % intervals contain about 80 % of held-out stint slopes?

### Strategy validation
- For each backtest race: compare the recommended plan with what the **top-10 finishers actually did**. Metrics:
  - share of races where real pit laps fall inside the recommended window;
  - **regret**: simulated expected time of the real strategy minus that of the recommended one;
  - stop-count agreement.
- Remember the caveat: real teams optimise for **position** (traffic, rivals, SC luck), not pure time. Document this limitation clearly, because experienced engineers will ask about it.

### Report
`tyresim report --season 2026` produces `reports/<season>/index.html` (plus markdown) with figures and tables. The README links the latest one.

---

## 10. Streamlit app

- **Home**: what this is, a hero chart, headline backtest numbers, and a link to methodology.
- **Degradation**: pick season, circuit and compound. Show the fitted curve with bootstrap band over the raw clean laps (colour by driver), the model comparison table, and data-coverage warnings.
- **Strategy Simulator**: pick season and circuit (compounds pre-filled from data). Controls: n_sims, SC probability multiplier, pit-loss override, max stops, seed. Outputs: ranked strategy table, race-time distribution (violin/box), cumulative-gap chart of the top 3 vs baseline, pit-window heatmap, and SC-sensitivity toggle.
- **Backtest**: per-race recommended vs actual, regret, window hit rate.
- **Methodology**: renders `docs/methodology.md`.
- Use `st.cache_data` / `st.cache_resource`. Load only artifacts (no FastF1 import at runtime). Charts in Plotly with consistent compound colours (soft red, medium yellow, hard white/grey), written as your own constants.
- Deploy to Streamlit Community Cloud (or Docker on Render/Fly). Ship the artifacts the app needs. Keep the deploy bundle small.

---

## 11. Engineering standards

| Area | Standard |
|---|---|
| Python | 3.12, `uv` for env and lockfile, `src/` layout, console script `tyresim`. |
| Style | `ruff` (lint + format), `mypy --strict` on `src/tyresim/{models,sim}`, standard mypy elsewhere. Type hints everywhere. |
| Config | One `pydantic-settings` object loaded from YAML plus env. No magic numbers in code; every threshold lives in config with a comment explaining it. |
| Data contracts | `pandera` schemas validate every table at layer boundaries. |
| Tests | `pytest` with ≥ 85 % coverage on `models/` and `sim/`. Required tests: synthetic-recovery test for γ/β; `hypothesis` property tests (total time is monotonic in pit loss; more deg never makes a long stint faster; CRN gives identical draws across strategies; every generated strategy obeys the two-compound rule); integration test running the full pipeline on committed fixtures; benchmark test. |
| CI | GitHub Actions: ruff, mypy, pytest (no network, fixtures only), build Docker image. Cache uv. |
| Artifacts | Saved with `joblib` plus a JSON sidecar: model version, season, circuit, training races, data manifest hash, git SHA, config hash, metrics. The registry refuses to load artifacts with schema-version mismatches. |
| Logging | Structured logging; every CLI run logs config hash, seed and row counts. |
| Reproducibility | `tyresim fit --season 2025 && tyresim backtest --season 2025` gives byte-identical metrics on re-run. |
| Docs | Docstrings explain *why*, not *what*. ADRs for: deg model form, fixed vs random driver effects, CRN, two-stage optimiser, season separation. |
| Git | Small commits, Conventional Commits (`feat:`, `fix:`, `test:` …). One branch or PR per phase. |
| Security | No secrets in repo, `.env` gitignored, run the container as a non-root user. |

---

## 12. Delivery plan (about 4 weeks)

Each phase ends with a **demo command** and **acceptance criteria**. Do not start a phase until the previous one meets its criteria. Keep `PROGRESS.md` updated (done / in progress / blocked / decisions).

**Phase 0: Foundations (days 1–2)**
- Scaffold repo, uv, ruff, mypy, pre-commit, CI, config system, logging, Typer CLI skeleton, Dockerfile.
- Spike: authenticate with FastF1, load one 2025 race and one 2026 race, write `docs/data_dictionary.md` from the **real** columns.
- ✅ CI green on an empty test; `tyresim --help` works; data dictionary written from observed data.

**Phase 1: Data pipeline (days 3–6)**
- `ingest` for seasons 2023–2026 (races; plus FP2 for the stretch goal), with manifest, retries and caching.
- `clean` with every rule from §5 as flags; per-race cleaning report; pandera schemas.
- Commit small fixture slices (2–3 races) for tests.
- ✅ `tyresim ingest --season 2025 && tyresim clean --season 2025` works; the cleaning report shows % removed per rule; schema tests pass.

**Phase 2: Degradation model (days 7–12)**
- Stint features, design matrix, the three curve forms, CV model selection, bootstrap uncertainty, partial pooling, GBM comparison.
- Synthetic-recovery test.
- `fit` saves artifacts per season × circuit × compound.
- ✅ Synthetic test recovers γ and β within 5 %; held-out MAE beats all baselines on most races (report the full table); deg plots look physically sensible (softer compound degrades faster at most circuits; flag the exceptions).

**Phase 3: Pit loss, SC model, simulator (days 13–17)**
- Pit-loss and SC/VSC models; strategy generator with constraints; vectorised engine with CRN; two-stage optimiser; benchmark.
- ✅ Benchmark under budget; property tests pass; `tyresim optimise --season 2026 --circuit <name>` prints a ranked table with intervals and pit windows.

**Phase 4: Backtesting and reports (days 18–21)**
- Backtest harness, metrics, HTML/MD report generation.
- ✅ Full-season backtest report for 2025 and 2026 with regret, window hit rate and model-vs-baseline tables.

**Phase 5: App, docs, deploy (days 22–26)**
- Streamlit pages, methodology, model card, ADRs, polished README (results first), deployment.
- ✅ Public app URL works from a fresh browser; the README has a hero GIF/screenshot, headline numbers, an architecture diagram, quick-start in under 5 commands, and a limitations section.

**Phase 6 (buffer / stretch)**: reactive SC policy → FP2 race-weekend mode → position-aware sim.

---

## 13. Working rules for you (Claude Code)

1. **Plan before coding.** At the start of each phase, use plan mode: list files to create or change, key functions with signatures, tests, and risks. Wait for approval.
2. **Inspect real data first.** Never assume a FastF1 column name, dtype or status code. Print and verify. If the docs and the data disagree, trust the data and record it in the data dictionary.
3. **Never fabricate data or results.** If a number in the README or a report didn't come from a pipeline run, it doesn't go in. No invented accuracy figures.
4. **Stop and ask** before: adding a heavy dependency, changing the model form away from this spec, changing public CLI/config interfaces, or when real data contradicts an assumption here (e.g. γ comes out positive).
5. **Logic lives in `src/`.** Notebooks are for exploration only and must not be imported.
6. **Test as you go.** Each new module ships with its tests in the same commit. Run `ruff`, `mypy` and `pytest` before declaring a task done.
7. **Sanity-check physics.** After any fit, automatically flag: positive γ, negative deg slopes, soft degrading slower than hard, pit loss outside 10–40 s, residual σ above about 1 s. Show flags in logs and the report.
8. **Keep it explainable.** Each modelling decision gets a plain-language "why" (docstring, methodology or ADR), so the owner can defend it in an interview.
9. **Commit per task** with clear Conventional Commit messages; update `PROGRESS.md` at the end of each session.
10. **Performance:** profile before optimising; keep the hot path vectorised.

---

## 14. Definition of done (portfolio-ready)
- [ ] `git clone` → `uv sync` → `tyresim` pipeline on fixtures runs end-to-end in under 2 minutes with no credentials.
- [ ] CI green: lint, types, tests (coverage targets met), benchmark, Docker build.
- [ ] Backtest report for 2025 and 2026 with honest baseline comparisons.
- [ ] Deployed Streamlit app linked from the README.
- [ ] `docs/methodology.md` (beginner-readable, with equations), `MODEL_CARD.md` (intended use, data, metrics, limitations, ethical/legal notes), and at least 5 ADRs.
- [ ] README limitations section: single-car time objective (not position), no traffic in v1, dry only, unofficial data, 2026 regulation reset means limited data for some circuits.

---

## 15. First task
Read this whole file. Enter **plan mode** and propose **Phase 0** in detail: exact files, `pyproject.toml` dependencies with version constraints, CI workflow steps, config schema, and the FastF1 authentication + data-inspection spike. List any questions you have about the spec. **Do not write code until the plan is approved.**
