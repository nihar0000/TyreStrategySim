# Model card: F1 tyre degradation model and strategy simulator

Every figure in this card comes from the committed reports (`reports/deg/<season>/`,
`reports/backtest/<season>/`, `reports/<season>/index.md`). Re-running the pipeline with the same
data, config and seed reproduces them exactly.

## Overview

| | |
|---|---|
| What it is | A per-race lap-time model that separates tyre degradation from fuel burn and track evolution, plus a Monte Carlo race simulator and a strategy optimiser built on it |
| Outputs | Degradation curves per race × compound with bootstrap intervals; ranked pit strategies with mean, P10/P50/P90, CVaR-90, P(beats the most common real plan), Safety Car sensitivity and pit windows |
| Seasons | 2024, 2025, 2026, each modelled separately (the 2026 regulation reset means the regimes are never pooled) |
| Version | Degradation, pit-loss and race-facts artifacts carry their model version, data and config hashes and git SHA in JSON sidecars, and the registry refuses schema mismatches; backtest reports record their version, config hash and seed |
| Code | `src/tyresim/` · decisions in `docs/adr/` · method in `docs/methodology.md` |

## Intended use

- Explaining and exploring F1 tyre strategy: how fast compounds wear at a circuit, which pit
  plans are close to optimal, and how robust that is to Safety Cars and pit loss.
- A portfolio demonstration of a modelling and simulation pipeline: data contracts,
  uncertainty, validation against baselines, reproducibility.

**Out of scope.** Real-time race decisions, betting or any commercial use, wet races, and
position or traffic effects (overtaking, undercut, overcut).

## Data

- **Sources.** OpenF1 (laps, stints, pit stops, race control, weather) and Jolpica (schedule,
  official classification). Both are community-run and unofficial, and were ingested offline. The
  app and CI never call them. FastF1 was replaced because F1's feed now needs a paid account
  (ADR 0001).
- **Cleaning.** Every rule is a flag column, and no rows are silently dropped. The rules remove
  in/out laps, lap 1, non-green laps (SC/VSC/red/yellow), deleted laps, traffic laps (gap to the
  car ahead below 1.5 s), non-dry compounds and rolling-median outliers (k × MAD). A race that
  loses more than 50 % of its laps to disruption (Safety Car/VSC/red/yellow, missing data,
  rain) is excluded from fitting; traffic and outlier removals don't count towards that
  (ADR 0002). Per-rule shares are in each season's
  `cleaning_report.json`.
- **Coverage.**
  - Races fitted / skipped: 20 / 4 in 2024; 20 / 3 in 2025 (plus 1 not ingested: 2025 Round 1,
    whose stint data fails schema validation); 17 / 4 in 2026 (plus 2 not ingested: R22 and R23
    were not finished at ingest time).
  - The skipped races are wet or disrupted, plus 2024 Monaco (too weakly identified: only 178 of
    1,000 bootstrap attempts separated fuel from tyre age).

## Model

- **Lap time.** `μ_race + b_driver + γ·lap + f_c(tyre age) + ε`, fitted jointly on every stint
  of every driver in a race. Tyre age resets at a pit stop while the lap number doesn't, and
  that is what separates tyre wear from the fuel and track effect (γ).
- **Curve forms.** Per compound: linear, warm-up + linear, or linear + cliff. The form is chosen
  by grouped cross-validation, and a cliff is accepted only with enough evidence (ADR 0003).
  Driver effects are fixed effects (ADR 0004).
- **Uncertainty.** 200 bootstrap refits that resample whole driver-stints, because laps within a
  stint are correlated. Slopes are partially pooled towards the season mean for the same Pirelli
  C-number, weighted by precision.
- **Pit loss.** Measured per circuit from in/out-lap pairs against a fuel-corrected reference.
  There is a slow-stop tail. Under a VSC the stop's share of the green cost is measured from data
  when the season has enough such stops (otherwise config); under a Safety Car it is the
  configured 0.4, because lap times can't measure it reliably (methodology §3.3). The source is
  recorded.
- **Safety Car / VSC.** A per-lap hazard with a lap-1 bump: the season rate scaled by the venue's
  history in the other seasons, never the race's own Safety Cars (ADR 0008). Event durations are
  empirical.
- **Simulator.** Vectorised NumPy. Common random numbers across all plans (ADR 0006). The
  optimiser has two stages: an expected-time screen of every legal plan, then 10,000 Monte Carlo
  races for the best 50 (ADR 0007).

## Evaluation

**Degradation, held-out stints within each race** (lower MAE is better; anchored-stint protocol):

| | 2024 | 2025 | 2026 |
|---|---|---|---|
| Beats constant pace per stint | 19/20 | 14/20 | 12/17 |
| Beats linear deg without the fuel/track correction | 20/20 | 20/20 | 15/17 |
| Beats the previous race's model | 15/15 | 11/15 | 11/14 |
| Gradient-boosted residual model improves on it | 10/20 | 10/20 | 6/17 |
| Median held-out MAE (s/lap) | 0.396 | 0.389 | 0.436 |
| 80 % predictive interval coverage | 68 % | 68 % | 75 % |

Across races, season-average curves (leave-one-race-out and forward chaining) beat constant pace
at only 6/20 and 6/18 races in 2024, 5/20 and 8/19 in 2025, and 6/17 and 7/16 in 2026.
Degradation is circuit-specific, and a race needs its own data.

**Strategy, hindsight backtest against the top-10 finishers' real plans** (default settings):

| | 2024 | 2025 | 2026 |
|---|---|---|---|
| Races backtested | 18 | 20 | 14 |
| Median top-10 regret, modelled SC / real SC replayed | 3.0 / 3.9 s | 3.1 / 3.1 s | 8.9 / 8.7 s |
| Races with median regret ≤ 5 s (modelled SC) | 12/18 | 12/20 | 5/14 |
| Drivers who stopped inside the model's window | 44 % | 48 % | 54 % |
| Recommended stop count = the top 10's most common | 15/18 | 15/19 | 11/14 |
| Recommended compound order = the top 10's most common | 2/16 | 2/17 | 4/12 |

**Physics checks after every fit.** The pipeline flags a positive race-progress slope, a negative
degradation slope, softer degrading slower than harder, pit loss outside 10–40 s, and residual
σ above about 1 s. The flags are listed in every report and on the app's Degradation page.

## Limitations and known biases

- **Time, not position.** The objective is one car's race time with no traffic. Teams optimise
  finishing position, so a positive regret is not evidence a team erred.
- **Hindsight.** A race is simulated with its own fitted tyre curves and pit loss, which tests
  the optimiser rather than a pre-race forecast. Fitting on Friday practice is the planned next
  step.
- **Predictive intervals under-cover** (68–75 % against a nominal 80 %), so stint-to-stint spread
  is somewhat underestimated. The bands on the degradation plots are the uncertainty of the
  *average* curve, not where an individual stint will fall.
- **Soft-heavy recommendations** drive the largest regrets (for example 2026 Barcelona and
  Monaco). In 2026 the softer compound degraded faster in only 13 of 26 adjacent compound pairs, against
  19/25 in 2024. That is treated as real tyre behaviour and flagged, not forced (methodology
  §2.8). A gap-pooling fix was tested and left off (ADR 0010).
- **Safety Car reactions (Phase 6) are time-only.** A "box under the Safety Car" rule's saving
  ignores the rest of the field pitting at the same time (queues, double-stacking, lost places),
  so it is likely optimistic. The SC stop cost (40 % of a green stop) is an assumed config
  value, not measured, and the savings scale with it. There is at most one reaction per race,
  and it never adds a stop. Rules must save at least 0.1 s per race and are labelled "confirmed"
  only if they hold up on independent simulated races (ADR 0012).
- **Simplifications.**
  - Real plans with a used-set stint are simulated on new tyres.
  - A red flag is simulated as a Safety Car, and its free tyre change is not modelled.
  - OpenF1 stint boundaries are a lap off at some races.
- **Small samples.** Pit loss is unmeasurable (fewer than 5 green stops) at a few races, and a
  venue's Safety Car history is at most two other races (2024–2026 are ingested), so its risk stays
  close to the season rate.

## Ethical and legal notes

- Unofficial data, used for non-commercial purposes only. The project is **not affiliated with
  Formula 1, the FIA, Pirelli or any team**.
- No personal data beyond public race results (car numbers and classified positions).
- No credentials are stored in the repository. The data pipeline needs none, and the app reads
  only committed files.
- Not for betting or wagering: the model ignores position, traffic and incidents, and its
  intervals are known to be narrow.
