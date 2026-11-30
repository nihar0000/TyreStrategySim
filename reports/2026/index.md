# 2026 season: strategy backtest

hindsight: each race's own fitted tyre model (see eval/backtest.py). 10,000 simulated races per plan, seed 42, top 10 classified finishers, config b89574a8b516b139, backtest-2.

## Read this first

- **Hindsight backtest.** Each race's tyre model is fitted on that race's own laps. This tests the optimiser and simulator (given the tyre behaviour seen that day, was the teams' plan close to optimal?), not whether that behaviour could be forecast before the race (Phase 6: fitting on Friday practice). Pit-loss tails and Safety Car risk leave the race out.
- **Time, not position.** The model minimises one car's race time with no traffic. Teams optimise finishing position (track position, undercuts, rivals, Safety Car luck), so a positive regret is not proof a team was wrong.
- **Regret** = simulated race time of the real plan minus the recommendation's, on the same simulated races (common random numbers). It is reported with random Safety Cars (what the optimiser plans for) and with the race's real Safety Cars replayed, which credits a team that pitted under a real Safety Car.
- Real plans that started on a used set are simulated on new tyres, cars short of the full distance (lapped or a late retirement) are simulated to the full distance, and plans outside the optimiser's search space are still scored; each is counted per race (Biased column). A red flag is simulated as a Safety Car (its free tyre change is not modelled) and flagged. **Timing** is judged against the window of the sequence each driver actually ran; **sequence** agreement is reported separately.
- Unofficial data (OpenF1, Jolpica). Not affiliated with Formula 1, the FIA, Pirelli or any team.

## Headline (soft-bias fix off, the default)

| Measure | Value |
|---|---|
| Races backtested | 14 |
| Median regret of the top 10 (modelled Safety Cars), median over races | +8.9 s |
| Same, with the race's real Safety Cars replayed | +8.7 s |
| Races where the top 10 lost <= 5 s to the recommendation (modelled SC) | 5/14 (36%) |
| Same, real Safety Cars replayed | 6/14 (43%) |
| Top-10 drivers who stopped inside the window for the sequence they ran | 40/74 (54%) |
| Races whose baseline plan is inside its sequence's window | 6/8 (75%) |
| Recommended stop count = the top 10's single most common (ties not judged: 0) | 11/14 (79%) |
| Recommended compound sequence = the top 10's single most common (ties not judged: 2) | 4/12 (33%) |
| Scored top-10 plans with a known bias: used sets / unconfirmed stops / short of full distance / outside the search space | 37 / 4 / 27 / 14 |
| Recommended stops (races) | 1-stop: 11, 2-stop: 3 |

## Soft-bias fix: on vs off (ADR 0010)

Each variant's regret is scored in its own tyre model; agreement with the teams is comparable across variants.

| Measure | Fix on (pooled gaps + order guard) | Fix off (raw race offsets) |
|---|---|---|
| Median regret, modelled SC | +10.3 s | +8.9 s |
| Mean regret, modelled SC | +15.8 s | +12.6 s |
| Median regret, real SC replayed | +9.6 s | +8.7 s |
| Window hit (drivers) | 35/78 (45%) | 40/74 (54%) |
| Stop-count agreement | 11/14 (79%) | 11/14 (79%) |
| Compound-sequence agreement | 4/12 (33%) | 4/12 (33%) |

## Per race (soft-bias fix off, the default)

| Rd | Race | Recommended | Window | Baseline (regret model / replay) | Top-10 median regret (model / replay) | Window hits | Stops agree | Scored | Biased (used / unconf. / short / outside) | Flags |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | Australian Grand Prix | S-26-H | stop 1: L24-26 | M-15-H (+11.6 s / +14.0 s) | +14.9 s / +14.4 s | 1/7 | yes | 10/10 | 0/0/4/1 | softer_degrades_slower:MEDIUM<HARD; sigma_fallback |
| 2 | Chinese Grand Prix | H-40-M | stop 1: L37-43 | M-10-H (+2.3 s / -15.8 s) | +2.3 s / -15.8 s | 0/9 | yes | 9/10 | 0/0/2/1 | thin_data:SOFT; sigma_fallback |
| 3 | Japanese Grand Prix | M-18-H | stop 1: L14-22 | M-21-H (+0.5 s / +1.3 s) | +0.7 s / -7.2 s | 10/10 | yes | 10/10 | 0/0/0/0 | sigma_fallback |
| 4 | Miami Grand Prix | H-37-S | stop 1: L37-37 | M-27-H (+7.8 s / +8.4 s) | +7.9 s / +8.5 s | - | yes | 10/10 | 0/0/0/1 | negative_deg:SOFT; softer_degrades_slower:SOFT<MEDIUM; sigma_fallback |
| 6 | Monaco Grand Prix | M-37-S | stop 1: L37-39 | M-32-H-65-S (+24.8 s / +10.0 s) | +42.7 s / +20.4 s | 0/2 | no | 10/10 | 8/1/0/3 | softer_degrades_slower:SOFT<MEDIUM; sigma_fallback; red_flag: free tyre change not modelled |
| 7 | Barcelona Grand Prix | M-18-S-42-S | stop 1: L18-18, stop 2: L42-42 | M-14-H-37-H (+44.9 s / +48.4 s) | +47.3 s / +49.9 s | - | yes | 10/10 | 3/0/5/0 | softer_degrades_slower:SOFT<MEDIUM; sigma_fallback |
| 8 | Austrian Grand Prix | S-25-S-50-H | stop 1: L22-25, stop 2: L47-50 | M-19-H-47-H (+7.1 s / +13.0 s) | +8.6 s / +14.3 s | - | yes | 10/10 | 2/0/2/0 | softer_degrades_slower:SOFT<MEDIUM; sigma_fallback |
| 9 | British Grand Prix | H-22-M | stop 1: L21-27 | - | +9.3 s / +16.5 s | 1/1 | no | 1/10 | 1/0/0/0 | softer_degrades_slower:MEDIUM<HARD; thin_data:SOFT; sigma_fallback |
| 10 | Belgian Grand Prix | M-18-H | stop 1: L15-22 | M-18-H (+0.0 s / +0.0 s) | +0.2 s / +3.6 s | 8/8 | yes | 9/10 | 1/0/9/1 | thin_data:SOFT; sigma_fallback |
| 11 | Hungarian Grand Prix | M-23-S-47-S | stop 1: L19-28, stop 2: L42-51 | M-21-H-42-H (+13.9 s / +13.4 s) | +15.5 s / +14.7 s | 0/3 | yes | 10/10 | 5/0/3/1 | softer_degrades_slower:MEDIUM<HARD; sigma_fallback |
| 14 | Spanish Grand Prix | M-14-H | stop 1: L11-16 | M-14-H (+0.0 s / +0.0 s) | +0.2 s / +0.6 s | 8/10 | yes | 10/10 | 1/0/2/0 | negative_deg:SOFT; softer_degrades_slower:SOFT<MEDIUM; bootstrap_off_centre:beta:SOFT; sigma_fallback |
| 17 | Singapore Grand Prix | M-29-S | stop 1: L25-33 | M-29-S (+0.0 s / +0.0 s) | +4.2 s / +0.4 s | 6/9 | yes | 10/10 | 5/1/0/1 | - |
| 18 | United States Grand Prix | S-29-H | stop 1: L25-31 | S-25-H (+0.9 s / +0.3 s) | +9.3 s / +8.9 s | 4/7 | yes | 10/10 | 1/0/0/0 | softer_degrades_slower:SOFT<MEDIUM; sigma_fallback |
| 19 | Mexico City Grand Prix | M-31-S | stop 1: L26-35 | S-31-M-44-S (+7.6 s / -4.5 s) | +13.8 s / +3.2 s | 2/8 | no | 10/10 | 10/2/0/5 | softer_degrades_slower:SOFT<MEDIUM; sigma_fallback; red_flag: free tyre change not modelled |

## Not backtested

- R5: wet race (the simulator covers dry races only)
- R12: wet race (the simulator covers dry races only)
- R13: R13 Italian Grand Prix: only 2 measurable green-flag stops (need 5), so its pit loss isn't known; most stops were made under a Safety Car or red flag
- R15: R15 Azerbaijan Grand Prix: only 2 measurable green-flag stops (need 5), so its pit loss isn't known; most stops were made under a Safety Car or red flag
- R16: wet race (the simulator covers dry races only)
- R20: wet race (the simulator covers dry races only)
- R21: R21 Las Vegas Grand Prix: only 1 measurable green-flag stops (need 5), so its pit loss isn't known; most stops were made under a Safety Car or red flag

## Degradation model vs baselines (held out)

From reports/deg/2026/validation.json; see reports/deg/2026/report.md for the per-race table.

| Measure | Value |
|---|---|
| Within race: structured model beats constant pace | 12 of 17 |
| Within race: beats linear deg without fuel/track correction | 15 of 17 |
| Within race: beats the previous race's model | 11 of 14 |
| GBM on residuals beats the structured model | 6 of 17 |
| Across races, leave-one-race-out beats constant pace | 6 of 17 |
| Across races, forward chaining beats constant pace | 7 of 16 |
| Predictive interval coverage (target 80%) | 75% over 599 stints |
| Median held-out MAE: structured / constant / no correction / GBM (s/lap) | 0.436 / 0.543 / 0.440 / 0.449 |

Interactive figures: [index.html](index.html).
