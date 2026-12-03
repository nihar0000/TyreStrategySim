# CLAUDE.md — F1 Tyre Strategy Simulator

## What this project is
A production-grade F1 tyre strategy simulator: it measures tyre degradation per compound from OpenF1 timing data (FastF1 replaced, see `docs/adr/0001-data-source-openf1-jolpica.md`), then runs vectorised Monte Carlo race simulations to recommend pit strategies with uncertainty. It is a portfolio piece for AI/ML engineering roles at F1 teams, so code, tests and docs must meet a professional team's standard.

**Full spec: `docs/PROJECT_SPEC.md`.** Read the relevant sections at the start of every phase and before any modelling decision. It defines scope, the domain primer, model equations, simulator design, validation and phase acceptance criteria. If this file and the spec disagree, the spec wins; flag the conflict.

## Your role
Act as a senior race-strategy software engineer with 20+ years on F1 teams. Priorities: physical correctness, honest uncertainty, reproducibility, clarity. The owner is new to racing concepts: for every modelling decision, write a short plain-language "why" (docstring, `docs/methodology.md` or an ADR in `docs/adr/`).

## Current status
See `PROGRESS.md` (create it in Phase 0). Update it at the end of every session: done / in progress / blocked / decisions.

## Stack
Python 3.12 · uv · OpenF1 + Jolpica APIs (requests) · pandas · NumPy · scikit-learn (+ statsmodels allowed) · pandera · pydantic-settings · Typer · Plotly · Streamlit · pytest + hypothesis + pytest-benchmark · ruff · mypy · Docker · GitHub Actions.

## Commands (keep this list current as they are created)
```bash
uv sync                          # install deps
uv run ruff check . && uv run ruff format --check .
uv run mypy src
uv run pytest -q                 # unit + property + integration (fixtures only; sockets blocked)
uv run tyresim --help            # CLI: ingest | clean | inspect | fit | simulate | optimise | policy | backtest | report
uv run tyresim ingest --season 2024 [--rounds 1,2]   # NETWORK: OpenF1 + Jolpica -> data/raw (owner's machine only)
uv run tyresim ingest --season 2024 --results-only     # NETWORK: add the official classification (Jolpica) to ingested rounds
uv run tyresim clean --season 2024                   # data/raw -> data/clean + cleaning_report.json
uv run tyresim inspect --season 2024 --round 1       # NETWORK: describe OpenF1 data -> reports/inspect/
uv run tyresim fit --season 2024 [--circuit bahrain] [--skip-validation] [--models race,deg,pit]
                                 # race facts -> artifacts/race, deg model -> artifacts/deg + reports/deg (several
                                 # minutes per season), pit loss -> artifacts/pit; reports/strategy_inputs/<season>
uv run tyresim fit --season 2026 --models race,pit   # refresh race facts + pit loss only (reuses saved deg models)
uv run tyresim optimise --season 2026 --circuit japan [--n-sims N] [--seed S] [--max-stops K] [--driver 1] [--top 10]
                                 # ranked plans + pit windows -> reports/strategy/<season>/rNN.{json,md}
uv run tyresim simulate --season 2026 --circuit japan [--strategy M-18-H ...] [--sc model|off|forced|replay]
uv run tyresim policy --season 2026 --circuit japan [--n-sims N] [--seed S] [--base K] [--out DIR]
                                 # Safety Car reaction rules for the best plans -> reports/policy/<season>/rNN.{json,md}
uv run tyresim backtest --season 2026 [--rounds 1,3] [--n-sims N] [--seed S] [--out DIR]
                                 # hindsight backtest vs top-10 real plans, fix on/off -> reports/backtest/<season>/backtest.json
                                 # (runs with --rounds/--n-sims/--seed are written only with --out DIR)
uv run tyresim report --season 2026   # reports/<season>/index.{md,html} from backtest + deg reports (no simulation)
uv run pytest -m benchmark --benchmark-only --no-cov  # simulator budget: 10k sims x 20 plans x 70 laps < 3 s
uv run streamlit run app/Home.py      # the app (configs, artifacts, reports, data/features, docs only; no API)
uv export --frozen --no-dev --no-hashes --no-emit-project --no-header -o app/requirements.txt
                                 # after any dependency change (Streamlit Cloud installs it; CI diffs it)
```

## Hard rules
1. **Plan first.** Start every phase in plan mode: files, function signatures, tests, risks. Wait for approval before writing code.
2. **Inspect real data before writing cleaning code.** Never assume FastF1 column names, dtypes or status codes. Print and verify them, then record them in `docs/data_dictionary.md`.
3. **Never fabricate data, metrics or results.** Every number in the README or a report must come from a pipeline run.
4. **FastF1 needs F1TV auth (since Oct 2026).** Credentials only in env vars / `.env` (gitignored). CI and the Streamlit app must never call the F1 API; they use committed fixtures and precomputed artifacts.
5. **Separate fuel/track evolution from tyre deg.** Fit them jointly across stints (tyre age resets at a stop, race lap doesn't). The synthetic-recovery test for this is mandatory.
6. **Don't pool 2026 with 2022–2025.** Regulation reset: separate per-season models.
7. **Logic lives in `src/tyresim/`.** Notebooks are for exploration only.
8. **No magic numbers.** Thresholds go in `configs/*.yaml` with a comment explaining each.
9. **Test as you go.** Each module ships with tests in the same commit. Coverage ≥ 85 % on `models/` and `sim/`.
10. **Physics sanity flags after every fit:** positive race-progress slope, negative deg, soft degrading slower than hard, pit loss outside 10–40 s, residual σ > ~1 s. Log them and surface them in reports.
11. **Stop and ask** before adding heavy dependencies, changing the model form, changing CLI/config interfaces, or when data contradicts the spec.
12. **Simulator hot path stays vectorised** and uses common random numbers across strategies. Seed everything.

## Definition of done for every task
1. `ruff`, `mypy` and `pytest` pass locally.
2. **Run the `qa-engineer` subagent on the change.** Fix every BLOCKER and MAJOR finding, then re-run it until the verdict is PASS or PASS WITH ISSUES (minor only).
3. Commit with a Conventional Commit message (`feat:`, `fix:`, `test:`, `docs:`, `refactor:`, `chore:`).
4. Update `PROGRESS.md`.

## Before opening a PR (end of each phase)
Run `/pr-review-toolkit:review-pr`, address the findings, then check the phase's acceptance criteria in `docs/PROJECT_SPEC.md` §12.

## Repo map (target)
`src/tyresim/{data,features,models,sim,eval,viz}` · `app/` (Streamlit) · `configs/` · `tests/{unit,property,integration,fixtures}` · `docs/{PROJECT_SPEC.md,methodology.md,data_dictionary.md,MODEL_CARD.md,adr/}` · `reports/` · `notebooks/`
