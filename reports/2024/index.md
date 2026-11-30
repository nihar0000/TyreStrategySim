# 2024 season: strategy backtest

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
| Races backtested | 18 |
| Median regret of the top 10 (modelled Safety Cars), median over races | +3.0 s |
| Same, with the race's real Safety Cars replayed | +3.9 s |
| Races where the top 10 lost <= 5 s to the recommendation (modelled SC) | 12/18 (67%) |
| Same, real Safety Cars replayed | 12/18 (67%) |
| Top-10 drivers who stopped inside the window for the sequence they ran | 64/144 (44%) |
| Races whose baseline plan is inside its sequence's window | 5/15 (33%) |
| Recommended stop count = the top 10's single most common (ties not judged: 0) | 15/18 (83%) |
| Recommended compound sequence = the top 10's single most common (ties not judged: 2) | 2/16 (12%) |
| Scored top-10 plans with a known bias: used sets / unconfirmed stops / short of full distance / outside the search space | 48 / 0 / 27 / 10 |
| Recommended stops (races) | 1-stop: 11, 2-stop: 7 |

## Soft-bias fix: on vs off (ADR 0010)

Each variant's regret is scored in its own tyre model; agreement with the teams is comparable across variants.

| Measure | Fix on (pooled gaps + order guard) | Fix off (raw race offsets) |
|---|---|---|
| Median regret, modelled SC | +3.2 s | +3.0 s |
| Mean regret, modelled SC | +6.5 s | +6.1 s |
| Median regret, real SC replayed | +3.6 s | +3.9 s |
| Window hit (drivers) | 58/147 (40%) | 64/144 (44%) |
| Stop-count agreement | 15/18 (83%) | 15/18 (83%) |
| Compound-sequence agreement | 1/16 (6%) | 2/16 (12%) |

## Per race (soft-bias fix off, the default)

| Rd | Race | Recommended | Window | Baseline (regret model / replay) | Top-10 median regret (model / replay) | Window hits | Stops agree | Scored | Biased (used / unconf. / short / outside) | Flags |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | Bahrain Grand Prix | H-20-S-38-S | stop 1: L17-23, stop 2: L36-41 | S-12-H-33-H (+3.7 s / +3.7 s) | +3.6 s / +3.7 s | 2/10 | yes | 10/10 | 9/0/0/1 | - |
| 3 | Australian Grand Prix | M-15-H-37-H | stop 1: L11-19, stop 2: L32-41 | M-9-H-37-H (+2.3 s / +1.9 s) | +1.9 s / +1.1 s | 5/10 | yes | 10/10 | 4/0/1/1 | sigma_fallback |
| 4 | Japanese Grand Prix | M-21-S-37-S | stop 1: L21-21, stop 2: L37-37 | M-15-M-34-H (+12.8 s / +13.2 s) | +18.9 s / +19.6 s | - | yes | 10/10 | 4/0/1/4 | softer_degrades_slower:SOFT<MEDIUM; sigma_fallback; red_flag: free tyre change not modelled |
| 5 | Chinese Grand Prix | M-18-H-37-H | stop 1: L14-20, stop 2: L34-40 | M-11-H-23-H (+14.6 s / +3.3 s) | +15.1 s / +4.2 s | 1/8 | yes | 8/10 | 1/0/0/1 | thin_data:SOFT; sigma_fallback |
| 6 | Miami Grand Prix | M-31-H | stop 1: L27-36 | M-24-H (+2.0 s / +17.1 s) | +1.4 s / +16.3 s | 5/10 | yes | 10/10 | 4/0/9/0 | softer_degrades_slower:MEDIUM<HARD; thin_data:SOFT; sigma_fallback |
| 7 | Emilia Romagna Grand Prix | H-35-M | stop 1: L31-38 | M-24-H (+1.2 s / +1.1 s) | +1.5 s / +1.4 s | 4/10 | yes | 10/10 | 4/0/1/0 | thin_data:SOFT; sigma_fallback |
| 10 | Spanish Grand Prix | S-21-S-42-M | stop 1: L18-23, stop 2: L39-45 | S-14-M-37-H (+5.5 s / +5.7 s) | +3.8 s / +3.9 s | 2/5 | yes | 10/10 | 9/0/0/0 | - |
| 11 | Austrian Grand Prix | H-26-H-51-M | stop 1: L21-29, stop 2: L47-54 | M-21-H-50-M (+0.8 s / +0.6 s) | +1.9 s / +2.0 s | 5/9 | yes | 9/10 | 1/0/8/1 | thin_data:SOFT |
| 13 | Hungarian Grand Prix | H-23-M-46-M | stop 1: L19-27, stop 2: L43-50 | M-7-H-36-H (+17.4 s / +17.8 s) | +2.6 s / +2.6 s | 2/8 | yes | 9/10 | 2/0/0/0 | thin_data:SOFT |
| 14 | Belgian Grand Prix | M-17-H | stop 1: L13-18 | M-12-H-29-H (+6.8 s / +6.7 s) | +7.0 s / +6.9 s | 5/7 | no | 7/10 | 0/0/0/0 | thin_data:SOFT; sigma_fallback |
| 15 | Dutch Grand Prix | S-26-H | stop 1: L25-26 | M-29-H (+3.2 s / +3.6 s) | +3.4 s / +3.9 s | 8/9 | yes | 10/10 | 1/0/2/0 | - |
| 16 | Italian Grand Prix | M-21-H | stop 1: L17-22 | M-15-H (+2.1 s / +2.2 s) | +9.3 s / +9.1 s | 6/10 | no | 10/10 | 0/0/0/0 | thin_data:SOFT; sigma_fallback |
| 17 | Azerbaijan Grand Prix | H-31-M | stop 1: L31-34 | M-13-H (+3.2 s / +2.8 s) | +2.5 s / +2.8 s | 1/9 | yes | 9/10 | 1/0/0/0 | - |
| 18 | Singapore Grand Prix | S-31-M | stop 1: L31-31 | M-29-H (+17.7 s / +18.1 s) | +18.6 s / +19.0 s | 0/1 | yes | 10/10 | 2/0/3/0 | negative_deg:SOFT; softer_degrades_slower:SOFT<MEDIUM; sigma_fallback |
| 19 | United States Grand Prix | H-25-M | stop 1: L22-30 | M-26-H (+0.9 s / +1.3 s) | +1.1 s / +1.5 s | 5/10 | yes | 10/10 | 0/0/0/0 | softer_degrades_slower:MEDIUM<HARD; thin_data:SOFT |
| 20 | Mexico City Grand Prix | H-45-M | stop 1: L41-49 | M-30-H (+1.1 s / +4.9 s) | +1.1 s / +4.9 s | 6/9 | yes | 9/10 | 0/0/2/1 | thin_data:SOFT; sigma_fallback |
| 22 | Las Vegas Grand Prix | H-32-M | stop 1: L32-32 | M-11-H-29-H (+12.9 s / +12.8 s) | +13.4 s / +13.4 s | 2/9 | no | 9/10 | 3/0/0/0 | thin_data:SOFT; sigma_fallback |
| 24 | Abu Dhabi Grand Prix | H-31-M | stop 1: L29-34 | M-22-H (+2.1 s / +2.7 s) | +2.3 s / +2.9 s | 5/10 | yes | 10/10 | 3/0/0/1 | thin_data:SOFT; sigma_fallback |

## Not backtested

- R2: R2 Saudi Arabian Grand Prix: only 4 measurable green-flag stops (need 5), so its pit loss isn't known; most stops were made under a Safety Car or red flag
- R8: 2024 R8 Monaco Grand Prix has no degradation model (see reports/deg/2024/report.md for why)
- R9: wet race (the simulator covers dry races only)
- R12: wet race (the simulator covers dry races only)
- R21: wet race (the simulator covers dry races only)
- R23: R23 Qatar Grand Prix: only 4 measurable green-flag stops (need 5), so its pit loss isn't known; most stops were made under a Safety Car or red flag

## Degradation model vs baselines (held out)

From reports/deg/2024/validation.json; see reports/deg/2024/report.md for the per-race table.

| Measure | Value |
|---|---|
| Within race: structured model beats constant pace | 19 of 20 |
| Within race: beats linear deg without fuel/track correction | 20 of 20 |
| Within race: beats the previous race's model | 15 of 15 |
| GBM on residuals beats the structured model | 10 of 20 |
| Across races, leave-one-race-out beats constant pace | 6 of 20 |
| Across races, forward chaining beats constant pace | 6 of 18 |
| Predictive interval coverage (target 80%) | 68% over 721 stints |
| Median held-out MAE: structured / constant / no correction / GBM (s/lap) | 0.396 / 0.511 / 0.488 / 0.409 |

Interactive figures: [index.html](index.html).
