# 2025 season: strategy backtest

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
| Races backtested | 20 |
| Median regret of the top 10 (modelled Safety Cars), median over races | +3.1 s |
| Same, with the race's real Safety Cars replayed | +3.1 s |
| Races where the top 10 lost <= 5 s to the recommendation (modelled SC) | 12/20 (60%) |
| Same, real Safety Cars replayed | 14/20 (70%) |
| Top-10 drivers who stopped inside the window for the sequence they ran | 79/163 (48%) |
| Races whose baseline plan is inside its sequence's window | 9/17 (53%) |
| Recommended stop count = the top 10's single most common (ties not judged: 1) | 15/19 (79%) |
| Recommended compound sequence = the top 10's single most common (ties not judged: 3) | 2/17 (12%) |
| Scored top-10 plans with a known bias: used sets / unconfirmed stops / short of full distance / outside the search space | 74 / 0 / 10 / 6 |
| Recommended stops (races) | 1-stop: 11, 2-stop: 9 |

## Soft-bias fix: on vs off (ADR 0010)

Each variant's regret is scored in its own tyre model; agreement with the teams is comparable across variants.

| Measure | Fix on (pooled gaps + order guard) | Fix off (raw race offsets) |
|---|---|---|
| Median regret, modelled SC | +3.1 s | +3.1 s |
| Mean regret, modelled SC | +6.8 s | +6.4 s |
| Median regret, real SC replayed | +2.4 s | +3.1 s |
| Window hit (drivers) | 70/169 (41%) | 79/163 (48%) |
| Stop-count agreement | 15/19 (79%) | 15/19 (79%) |
| Compound-sequence agreement | 2/17 (12%) | 2/17 (12%) |

## Per race (soft-bias fix off, the default)

| Rd | Race | Recommended | Window | Baseline (regret model / replay) | Top-10 median regret (model / replay) | Window hits | Stops agree | Scored | Biased (used / unconf. / short / outside) | Flags |
|---|---|---|---|---|---|---|---|---|---|---|
| 2 | Chinese Grand Prix | H-34-M | stop 1: L34-36 | M-14-H (+4.8 s / +4.9 s) | +4.4 s / +4.4 s | 2/10 | yes | 10/10 | 0/0/0/1 | bootstrap_off_centre:beta:MEDIUM; sigma_fallback |
| 3 | Japanese Grand Prix | H-29-M | stop 1: L25-32 | M-23-H (+0.1 s / +0.0 s) | +0.6 s / +0.5 s | 7/10 | yes | 10/10 | 1/0/0/0 | thin_data:SOFT; sigma_fallback |
| 4 | Bahrain Grand Prix | M-19-S-38-S | stop 1: L16-22, stop 2: L35-41 | S-9-M-28-H (+31.2 s / +34.9 s) | +16.9 s / +7.7 s | 0/5 | yes | 10/10 | 6/0/0/0 | softer_degrades_slower:MEDIUM<HARD; sigma_fallback |
| 5 | Saudi Arabian Grand Prix | H-30-M | stop 1: L26-34 | M-20-H (+0.2 s / +1.7 s) | +0.3 s / +1.8 s | 9/10 | yes | 10/10 | 0/0/0/1 | - |
| 7 | Emilia Romagna Grand Prix | M-33-H | stop 1: L29-36 | M-13-H-30-H (+18.5 s / +17.0 s) | +13.8 s / +3.9 s | 1/10 | no | 10/10 | 2/0/0/0 | softer_degrades_slower:MEDIUM<HARD; sigma_fallback |
| 8 | Monaco Grand Prix | M-19-H-48-H | stop 1: L14-24, stop 2: L43-54 | H-48-M (+5.6 s / +6.9 s) | +5.6 s / +6.9 s | 3/5 | yes | 7/10 | 4/0/3/0 | softer_degrades_slower:MEDIUM<HARD; thin_data:SOFT; sigma_fallback |
| 9 | Spanish Grand Prix | M-25-S-45-S | stop 1: L21-29, stop 2: L42-49 | S-18-M-46-S-55-S (+15.0 s / +6.0 s) | +16.1 s / +8.1 s | 0/8 | no | 9/10 | 8/0/0/1 | - |
| 10 | Canadian Grand Prix | H-48-M | stop 1: L48-51 | H-56-M (+3.5 s / +5.3 s) | +11.8 s / +12.1 s | 6/9 | no | 9/10 | 4/0/2/0 | sigma_fallback |
| 11 | Austrian Grand Prix | H-24-H-49-M | stop 1: L20-29, stop 2: L45-54 | M-25-H-51-M (+2.9 s / +3.0 s) | +3.0 s / +3.1 s | 8/9 | yes | 9/10 | 1/0/3/0 | thin_data:SOFT; sigma_fallback |
| 14 | Hungarian Grand Prix | M-20-H-45-H | stop 1: L16-25, stop 2: L40-50 | M-35-H (+1.6 s / +1.9 s) | +1.7 s / +1.9 s | 5/10 | no | 10/10 | 4/0/1/0 | thin_data:SOFT |
| 15 | Dutch Grand Prix | H-24-M-48-M | stop 1: L20-28, stop 2: L46-52 | M-23-H-53-S (+8.2 s / -4.6 s) | +9.6 s / +6.0 s | - | yes | 10/10 | 5/0/0/1 | sigma_fallback |
| 16 | Italian Grand Prix | H-32-M | stop 1: L26-39 | M-29-H (+1.4 s / +1.4 s) | +1.2 s / +1.2 s | 3/8 | yes | 8/10 | 1/0/0/0 | thin_data:SOFT; sigma_fallback |
| 17 | Azerbaijan Grand Prix | H-31-M | stop 1: L25-36 | M-21-H (+0.0 s / +0.9 s) | +1.3 s / +1.7 s | 4/10 | yes | 10/10 | 8/0/0/0 | - |
| 18 | Singapore Grand Prix | H-26-S | stop 1: L26-28 | M-25-H (+25.0 s / +26.3 s) | +24.4 s / +25.8 s | 0/3 | yes | 10/10 | 3/0/1/0 | softer_degrades_slower:MEDIUM<HARD |
| 19 | United States Grand Prix | S-26-M | stop 1: L22-30 | M-31-S (+0.2 s / +1.4 s) | +0.3 s / +1.4 s | 10/10 | yes | 10/10 | 9/0/0/0 | softer_degrades_slower:SOFT<MEDIUM; thin_data:HARD |
| 20 | Mexico City Grand Prix | M-20-S-46-S | stop 1: L15-24, stop 2: L41-50 | S-24-M-47-S (+0.7 s / +0.5 s) | +2.6 s / +2.1 s | 8/10 | - | 10/10 | 6/0/0/0 | thin_data:HARD |
| 21 | Sao Paulo Grand Prix | S-19-M-45-M | stop 1: L15-23, stop 2: L41-49 | M-34-S-50-M (+2.7 s / +3.3 s) | +2.9 s / +3.1 s | 2/9 | yes | 9/10 | 9/0/0/2 | thin_data:HARD; sigma_fallback |
| 22 | Las Vegas Grand Prix | M-21-H | stop 1: L16-26 | M-21-H (+0.0 s / +0.0 s) | +0.2 s / +0.6 s | 8/9 | yes | 9/10 | 0/0/0/0 | - |
| 23 | Qatar Grand Prix | H-22-H-44-M | stop 1: L16-27, stop 2: L38-49 | M-7-M-32-H (+7.3 s / -8.5 s) | +7.3 s / -8.5 s | 0/10 | yes | 10/10 | 0/0/0/0 | softer_degrades_slower:MEDIUM<HARD; thin_data:SOFT; sigma_fallback |
| 24 | Abu Dhabi Grand Prix | H-35-M | stop 1: L32-38 | M-16-H (+3.4 s / +3.4 s) | +3.3 s / +3.4 s | 3/8 | yes | 8/10 | 3/0/0/0 | - |

## Not backtested

- R6: wet race (the simulator covers dry races only)
- R12: wet race (the simulator covers dry races only)
- R13: wet race (the simulator covers dry races only)

## Degradation model vs baselines (held out)

From reports/deg/2025/validation.json; see reports/deg/2025/report.md for the per-race table.

| Measure | Value |
|---|---|
| Within race: structured model beats constant pace | 14 of 20 |
| Within race: beats linear deg without fuel/track correction | 20 of 20 |
| Within race: beats the previous race's model | 11 of 15 |
| GBM on residuals beats the structured model | 10 of 20 |
| Across races, leave-one-race-out beats constant pace | 5 of 20 |
| Across races, forward chaining beats constant pace | 8 of 19 |
| Predictive interval coverage (target 80%) | 68% over 659 stints |
| Median held-out MAE: structured / constant / no correction / GBM (s/lap) | 0.389 / 0.518 / 0.402 / 0.382 |

Interactive figures: [index.html](index.html).
