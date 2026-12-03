# 2026 season: strategy backtest

hindsight: each race's own fitted tyre model (see eval/backtest.py). 10,000 simulated races per plan, seed 42, top 10 classified finishers, config b89574a8b516b139, backtest-3.

## Read this first

- **Hindsight backtest.** Each race's tyre model is fitted on that race's own laps. This tests the optimiser and simulator (given the tyre behaviour seen that day, was the teams' plan close to optimal?), not whether that behaviour could be forecast before the race (Phase 6: fitting on Friday practice). Pit-loss tails and Safety Car risk leave the race out.
- **Time, not position.** The model minimises one car's race time with no traffic. Teams optimise finishing position (track position, undercuts, rivals, Safety Car luck), so a positive regret is not proof a team was wrong.
- **Regret** = simulated race time of the real plan minus the recommendation's, on the same simulated races (common random numbers). It is reported with random Safety Cars (what the optimiser plans for) and with the race's real Safety Cars replayed, which credits a team that pitted under a real Safety Car.
- Real plans with any stint started on a used set are simulated on new tyres, cars short of the full distance (lapped or a late retirement) are simulated to the full distance, and plans outside the optimiser's search space are still scored; each is counted per race (Biased column). A red flag is simulated as a Safety Car (its free tyre change is not modelled) and flagged. **Timing** is judged against the window of the sequence each driver actually ran; **sequence** agreement is reported separately.
- Unofficial data (OpenF1, Jolpica). Not affiliated with Formula 1, the FIA, Pirelli or any team.

## Headline (soft-bias fix off, the default)

| Measure | Value |
|---|---|
| Races backtested | 14 |
| Median regret of the top 10 (modelled Safety Cars), median over races | +8.9 s |
| Same, with the race's real Safety Cars replayed | +8.7 s |
| Races where the top 10's median regret is <= 5 s (modelled SC) | 5/14 (36%) |
| Same, real Safety Cars replayed | 6/14 (43%) |
| Top-10 drivers who stopped inside the window for the sequence they ran | 40/74 (54%) |
| Races whose baseline plan is inside its sequence's window | 6/8 (75%) |
| Recommended stop count = the top 10's single most common (ties not judged: 0) | 11/14 (79%) |
| Recommended compound sequence = the top 10's single most common (ties not judged: 2) | 4/12 (33%) |
| Scored top-10 plans with a known bias: used sets / unconfirmed stops / short of full distance / outside the search space | 37 / 4 / 27 / 14 |
| Recommended stops (races) | 1-stop: 11, 2-stop: 3 |

## Soft-bias fix: on vs off (ADR 0010)

Each variant's regret is scored in its own tyre model, so regret is not comparable across variants; timing and agreement with the teams are.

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
| 6 | Monaco Grand Prix | M-37-S | stop 1: L37-39 | M-32-H-65-S (+24.8 s / +10.0 s) | +42.7 s / +20.4 s | 0/2 | no | 10/10 | 8/1/0/3 | softer_degrades_slower:SOFT<MEDIUM; sigma_fallback; red_flag: free tyre change not modelled; red_flag: simulated as a Safety Car (free tyre change not modelled) |
| 7 | Barcelona Grand Prix | M-18-S-42-S | stop 1: L18-18, stop 2: L42-42 | M-14-H-37-H (+44.9 s / +48.4 s) | +47.3 s / +49.9 s | - | yes | 10/10 | 3/0/5/0 | softer_degrades_slower:SOFT<MEDIUM; sigma_fallback |
| 8 | Austrian Grand Prix | S-25-S-50-H | stop 1: L22-25, stop 2: L47-50 | M-19-H-47-H (+7.1 s / +13.0 s) | +8.6 s / +14.3 s | - | yes | 10/10 | 2/0/2/0 | softer_degrades_slower:SOFT<MEDIUM; sigma_fallback |
| 9 | British Grand Prix | H-22-M | stop 1: L21-27 | - | +9.3 s / +16.5 s | 1/1 | no | 1/10 | 1/0/0/0 | softer_degrades_slower:MEDIUM<HARD; thin_data:SOFT; sigma_fallback |
| 10 | Belgian Grand Prix | M-18-H | stop 1: L15-22 | M-18-H (+0.0 s / +0.0 s) | +0.2 s / +3.6 s | 8/8 | yes | 9/10 | 1/0/9/1 | thin_data:SOFT; sigma_fallback |
| 11 | Hungarian Grand Prix | M-23-S-47-S | stop 1: L19-28, stop 2: L42-51 | M-21-H-42-H (+13.9 s / +13.4 s) | +15.5 s / +14.7 s | 0/3 | yes | 10/10 | 5/0/3/1 | softer_degrades_slower:MEDIUM<HARD; sigma_fallback |
| 14 | Spanish Grand Prix | M-14-H | stop 1: L11-16 | M-14-H (+0.0 s / +0.0 s) | +0.2 s / +0.6 s | 8/10 | yes | 10/10 | 1/0/2/0 | negative_deg:SOFT; softer_degrades_slower:SOFT<MEDIUM; bootstrap_off_centre:beta:SOFT; sigma_fallback |
| 17 | Singapore Grand Prix | M-29-S | stop 1: L25-33 | M-29-S (+0.0 s / +0.0 s) | +4.2 s / +0.4 s | 6/9 | yes | 10/10 | 5/1/0/1 | - |
| 18 | United States Grand Prix | S-29-H | stop 1: L25-31 | S-25-H (+0.9 s / +0.3 s) | +9.3 s / +8.9 s | 4/7 | yes | 10/10 | 1/0/0/0 | softer_degrades_slower:SOFT<MEDIUM; sigma_fallback |
| 19 | Mexico City Grand Prix | M-31-S | stop 1: L26-35 | S-31-M-44-S (+7.6 s / -4.5 s) | +13.8 s / +3.2 s | 2/8 | no | 10/10 | 10/2/0/5 | softer_degrades_slower:SOFT<MEDIUM; sigma_fallback; red_flag: free tyre change not modelled; red_flag: simulated as a Safety Car (free tyre change not modelled) |

## Per race (soft-bias fix on): offsets and flags

| Rd | Race | Recommended | Top-10 median regret (model / replay) | Offsets | Flags |
|---|---|---|---|---|---|
| 1 | Australian Grand Prix | M-27-H | +13.5 s / +12.0 s | gaps pooled: SOFT vs MEDIUM (w=0.00); not pooled (season average inverted): C3->C4; order guard changed MEDIUM 78%, SOFT 48% | softer_degrades_slower:MEDIUM<HARD; sigma_fallback; offset_order_guard:MEDIUM:0.78; season_gap_inverted:C3->C4 |
| 2 | Chinese Grand Prix | H-40-M | +2.7 s / -15.3 s | gaps pooled: MEDIUM vs HARD (w=0.19); order guard changed MEDIUM 10% | thin_data:SOFT; sigma_fallback |
| 3 | Japanese Grand Prix | M-22-H | +0.0 s / +7.7 s | gaps: race only; order guard changed MEDIUM 64% | sigma_fallback; offset_order_guard:MEDIUM:0.64 |
| 4 | Miami Grand Prix | S-20-M | +4.7 s / +4.2 s | gaps pooled: SOFT vs MEDIUM (w=0.00); not pooled (season average inverted): C3->C4; order guard changed MEDIUM 60%, SOFT 48% | negative_deg:SOFT; softer_degrades_slower:SOFT<MEDIUM; sigma_fallback; offset_order_guard:MEDIUM:0.60; season_gap_inverted:C3->C4 |
| 6 | Monaco Grand Prix | M-37-S | +45.8 s / +25.1 s | gaps pooled: SOFT vs MEDIUM (w=0.00); not pooled (season average inverted): C3->C4; order guard changed MEDIUM 34%, SOFT 23% | softer_degrades_slower:SOFT<MEDIUM; sigma_fallback; season_gap_inverted:C3->C4; red_flag: free tyre change not modelled; red_flag: simulated as a Safety Car (free tyre change not modelled) |
| 7 | Barcelona Grand Prix | H-18-S-42-S | +64.3 s / +67.1 s | gaps pooled: MEDIUM vs HARD (w=0.26); not pooled (season average inverted): C3->C4; order guard changed MEDIUM 61%, SOFT 60% | softer_degrades_slower:SOFT<MEDIUM; sigma_fallback; offset_order_guard:MEDIUM:0.61; offset_order_guard:SOFT:0.59; season_gap_inverted:C3->C4 |
| 8 | Austrian Grand Prix | M-21-S-46-S | +21.5 s / +21.7 s | gaps pooled: SOFT vs MEDIUM (w=0.00); not pooled (season average inverted): C3->C4; order guard changed MEDIUM 66%, SOFT 21% | softer_degrades_slower:SOFT<MEDIUM; sigma_fallback; offset_order_guard:MEDIUM:0.67; season_gap_inverted:C3->C4 |
| 9 | British Grand Prix | H-22-M | +8.8 s / +15.9 s | gaps: race only; order guard changed MEDIUM 50% | softer_degrades_slower:MEDIUM<HARD; thin_data:SOFT; sigma_fallback |
| 10 | Belgian Grand Prix | M-21-H | +0.7 s / +5.7 s | gaps pooled: MEDIUM vs HARD (w=0.02); order guard changed MEDIUM 19% | thin_data:SOFT; sigma_fallback |
| 11 | Hungarian Grand Prix | M-24-S-47-M | +23.3 s / +22.7 s | gaps pooled: SOFT vs MEDIUM (w=0.00); not pooled (season average inverted): C3->C4; order guard changed MEDIUM 79%, SOFT 56% | softer_degrades_slower:MEDIUM<HARD; sigma_fallback; offset_order_guard:MEDIUM:0.79; offset_order_guard:SOFT:0.56; season_gap_inverted:C3->C4 |
| 14 | Spanish Grand Prix | H-38-S | +4.8 s / +0.7 s | gaps pooled: MEDIUM vs HARD (w=0.11); not pooled (season average inverted): C3->C4; order guard changed MEDIUM 76%, SOFT 59% | negative_deg:SOFT; softer_degrades_slower:SOFT<MEDIUM; bootstrap_off_centre:beta:SOFT; sigma_fallback; offset_order_guard:MEDIUM:0.76; offset_order_guard:SOFT:0.59; season_gap_inverted:C3->C4 |
| 17 | Singapore Grand Prix | M-33-S | +5.6 s / +2.0 s | gaps pooled: SOFT vs MEDIUM (w=0.00); order guard changed SOFT 3% | - |
| 18 | United States Grand Prix | H-26-S | +11.8 s / +11.5 s | gaps pooled: MEDIUM vs HARD (w=0.21); not pooled (season average inverted): C3->C4; order guard changed MEDIUM 63%, SOFT 56% | softer_degrades_slower:SOFT<MEDIUM; sigma_fallback; offset_order_guard:MEDIUM:0.63; offset_order_guard:SOFT:0.56; season_gap_inverted:C3->C4 |
| 19 | Mexico City Grand Prix | M-30-S | +13.2 s / +2.9 s | gaps pooled: SOFT vs MEDIUM (w=0.00); order guard changed SOFT 2% | softer_degrades_slower:SOFT<MEDIUM; sigma_fallback; red_flag: free tyre change not modelled; red_flag: simulated as a Safety Car (free tyre change not modelled) |

### Season fresh-tyre gaps the fix pools towards

Softer minus harder compound, fresh-tyre pace in s/lap (negative = softer faster, the physical order), precision-weighted over the season's races. A pair needs at least pooling_min_races races to be pooled; an inverted season gap is not used as a target.

| Pair (harder -> softer) | Races | Season gap (s/lap) | Pooled | Used as target |
|---|---|---|---|---|
| C1 -> C2 | 2 | -0.009 | no | no |
| C2 -> C3 | 5 | -0.140 | yes | yes |
| C3 -> C4 | 9 | +0.108 | yes | no (inverted) |
| C4 -> C5 | 10 | -0.180 | yes | yes |

## Not backtested

- R5: wet race (the simulator covers dry races only)
- R12: wet race (the simulator covers dry races only)
- R13: both variants: RaceModelError: R13 Italian Grand Prix: only 2 measurable green-flag stops (need 5), so its pit loss isn't known; most stops were made under a Safety Car or red flag
- R15: both variants: RaceModelError: R15 Azerbaijan Grand Prix: only 2 measurable green-flag stops (need 5), so its pit loss isn't known; most stops were made under a Safety Car or red flag
- R16: wet race (the simulator covers dry races only)
- R20: wet race (the simulator covers dry races only)
- R21: both variants: RaceModelError: R21 Las Vegas Grand Prix: only 1 measurable green-flag stops (need 5), so its pit loss isn't known; most stops were made under a Safety Car or red flag
- R22: not ingested (skipped: race not finished)
- R23: not ingested (skipped: race not finished)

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

## Physics flags from the degradation fits

| Race | Flags |
|---|---|
| R1 Australian Grand Prix | softer_degrades_slower:MEDIUM<HARD: MEDIUM beta = 0.020 below HARD beta = 0.039 s/lap (bootstrap P = 0.94); sigma_fallback: 3 driver(s) with < 10 laps use the race-wide sigma |
| R2 Chinese Grand Prix | thin_data:SOFT: SOFT: only 7 clean laps from 1 stint(s) (need 30 laps, 3 stints), not fitted; sigma_fallback: 1 driver(s) with < 10 laps use the race-wide sigma |
| R3 Japanese Grand Prix | sigma_fallback: 3 driver(s) with < 10 laps use the race-wide sigma |
| R4 Miami Grand Prix | negative_deg:SOFT: SOFT gets faster with age (beta = -0.005 s/lap); softer_degrades_slower:SOFT<MEDIUM: SOFT beta = -0.005 below MEDIUM beta = 0.027 s/lap (bootstrap P = 0.97); sigma_fallback: 2 driver(s) with < 10 laps use the race-wide sigma |
| R6 Monaco Grand Prix | softer_degrades_slower:SOFT<MEDIUM: SOFT beta = 0.026 below MEDIUM beta = 0.029 s/lap (bootstrap P = 0.72); sigma_fallback: 2 driver(s) with < 10 laps use the race-wide sigma |
| R7 Barcelona Grand Prix | softer_degrades_slower:SOFT<MEDIUM: SOFT beta = 0.077 below MEDIUM beta = 0.173 s/lap (bootstrap P = 0.58); sigma_fallback: 2 driver(s) with < 10 laps use the race-wide sigma |
| R8 Austrian Grand Prix | softer_degrades_slower:SOFT<MEDIUM: SOFT beta = 0.062 below MEDIUM beta = 0.081 s/lap (bootstrap P = 0.80); sigma_fallback: 1 driver(s) with < 10 laps use the race-wide sigma |
| R9 British Grand Prix | softer_degrades_slower:MEDIUM<HARD: MEDIUM beta = 0.047 below HARD beta = 0.061 s/lap (bootstrap P = 0.92); thin_data:SOFT: SOFT: only 13 clean laps from 4 stint(s) (need 30 laps, 3 stints), not fitted; sigma_fallback: 1 driver(s) with < 10 laps use the race-wide sigma |
| R10 Belgian Grand Prix | thin_data:SOFT: SOFT: only 25 clean laps from 5 stint(s) (need 30 laps, 3 stints), not fitted; sigma_fallback: 4 driver(s) with < 10 laps use the race-wide sigma |
| R11 Hungarian Grand Prix | softer_degrades_slower:MEDIUM<HARD: MEDIUM beta = 0.057 below HARD beta = 0.084 s/lap (bootstrap P = 0.87); sigma_fallback: 1 driver(s) with < 10 laps use the race-wide sigma |
| R13 Italian Grand Prix | softer_degrades_slower:MEDIUM<HARD: MEDIUM beta = 0.024 below HARD beta = 0.027 s/lap (bootstrap P = 0.73); sigma_fallback: 2 driver(s) with < 10 laps use the race-wide sigma |
| R14 Spanish Grand Prix | negative_deg:SOFT: SOFT gets faster with age (beta = -0.010 s/lap); softer_degrades_slower:SOFT<MEDIUM: SOFT beta = -0.010 below MEDIUM beta = 0.045 s/lap (bootstrap P = 0.75); bootstrap_off_centre:beta:SOFT: beta:SOFT = -0.010 lies outside its own 80 % bootstrap interval [-0.007, +0.251]: weakly identified; sigma_fallback: 2 driver(s) with < 10 laps use the race-wide sigma |
| R15 Azerbaijan Grand Prix | softer_degrades_slower:SOFT<MEDIUM: SOFT beta = 0.017 below MEDIUM beta = 0.031 s/lap (bootstrap P = 1.00); sigma_fallback: 4 driver(s) with < 10 laps use the race-wide sigma |
| R18 United States Grand Prix | softer_degrades_slower:SOFT<MEDIUM: SOFT beta = 0.055 below MEDIUM beta = 0.077 s/lap (bootstrap P = 0.90); sigma_fallback: 1 driver(s) with < 10 laps use the race-wide sigma |
| R19 Mexico City Grand Prix | softer_degrades_slower:SOFT<MEDIUM: SOFT beta = 0.035 below MEDIUM beta = 0.042 s/lap (bootstrap P = 0.78); sigma_fallback: 1 driver(s) with < 10 laps use the race-wide sigma |
| R21 Las Vegas Grand Prix | negative_deg:MEDIUM: MEDIUM gets faster with age (beta = -0.010 s/lap); negative_deg:SOFT: SOFT gets faster with age (beta = -0.028 s/lap); softer_degrades_slower:SOFT<MEDIUM: SOFT beta = -0.028 below MEDIUM beta = -0.010 s/lap (bootstrap P = 0.93); sigma_fallback: 3 driver(s) with < 10 laps use the race-wide sigma |

Interactive figures: [index.html](index.html).
