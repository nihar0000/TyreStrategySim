# Strategy inputs 2024: pit loss and Safety Car risk

Config hash `b89574a8b516b139`. Built from the saved race-facts and pit-loss artifacts. Season numbers use every race; the simulator recomputes them leaving out the race being simulated. Each race's Safety Car risk below already leaves it out.

## Season numbers

- Slow-stop tail: P(slow) = 0.094, excess beyond 3 s ~ exponential, mean 4.8 s (data (n=487 stops, 46 slow; 2 race(s) left out)).
- Pit loss under SC: x0.40 (config (SC not estimated from lap times; measured median 0.28, n=28)).
- Pit loss under VSC: x0.70 (data (n=11)).
- Deployments per 100 green laps: SC 0.59, VSC 0.51 (2024: 7 deployments in 1188 laps (21 races); 2024: 6 deployments in 1188 laps (21 races)).
- Lap time under SC x1.46, under VSC x1.21; 8 of 58 races had a lap-1 deployment (all seasons).

## Pit loss per race

Green stop: (in-lap + out-lap) minus the degradation model's laps for that car. Median [IQR] in seconds; SE is the median's standard error (sampled by the simulator). Lane = OpenF1 pit-lane time, a cross-check only.

| R | Race | Venue | Green stops | Median [IQR] | SE | Lane | SC / VSC stops | Flags |
|---|---|---|---|---|---|---|---|---|
| 1 | Bahrain Grand Prix | bahrain | 40 | 24.5 [24.0, 25.0] | 0.13 | 24.7 | 0 / 0 | - |
| 2 | Saudi Arabian Grand Prix | jeddah | 4 | 21.6 [20.8, 22.7] | 0.90 | 21.6 | 14 / 0 | pit_too_few_green_stops |
| 3 | Australian Grand Prix | albert_park | 27 | 21.2 [19.9, 21.8] | 0.34 | 17.9 | 0 / 4 | - |
| 4 | Japanese Grand Prix | suzuka | 34 | 22.6 [21.6, 23.6] | 0.25 | 23.3 | 0 / 0 | - |
| 5 | Chinese Grand Prix | shanghai | 16 | 24.0 [23.6, 24.9] | 0.28 | 22.9 | 18 / 0 | - |
| 6 | Miami Grand Prix | miami | 10 | 20.0 [19.7, 20.8] | 0.16 | 22.7 | 9 / 4 | - |
| 7 | Emilia Romagna Grand Prix | imola | 21 | 28.4 [27.4, 29.0] | 0.32 | 30.1 | 0 / 0 | - |
| 10 | Spanish Grand Prix | barcelona | 42 | 22.8 [22.2, 23.6] | 0.17 | 22.2 | 0 / 0 | - |
| 11 | Austrian Grand Prix | red_bull_ring | 41 | 21.0 [20.2, 22.5] | 0.22 | 21.6 | 0 / 0 | - |
| 13 | Hungarian Grand Prix | hungaroring | 34 | 20.9 [20.1, 21.5] | 0.22 | 21.7 | 0 / 0 | - |
| 14 | Belgian Grand Prix | spa | 32 | 18.8 [18.3, 19.3] | 0.17 | 23.0 | 0 / 0 | - |
| 15 | Dutch Grand Prix | zandvoort | 26 | 23.3 [22.8, 24.3] | 0.18 | 21.2 | 0 / 0 | - |
| 16 | Italian Grand Prix | monza | 29 | 26.2 [25.3, 26.9] | 0.25 | 24.6 | 0 / 0 | - |
| 17 | Azerbaijan Grand Prix | baku | 17 | 22.4 [21.0, 23.5] | 0.53 | 20.5 | 0 / 2 | - |
| 18 | Singapore Grand Prix | marina_bay | 22 | 30.3 [29.3, 31.6] | 0.39 | 29.4 | 0 / 0 | - |
| 19 | United States Grand Prix | cota | 21 | 21.5 [21.0, 23.3] | 0.38 | 24.2 | 1 / 0 | - |
| 20 | Mexico City Grand Prix | mexico_city | 18 | 23.6 [22.9, 25.5] | 0.42 | 22.7 | 0 / 0 | - |
| 22 | Las Vegas Grand Prix | las_vegas | 35 | 23.4 [22.1, 24.9] | 0.27 | 21.3 | 0 / 0 | - |
| 23 | Qatar Grand Prix | lusail | 4 | 26.9 [26.4, 28.2] | 0.54 | 28.8 | 2 / 0 | pit_too_few_green_stops |
| 24 | Abu Dhabi Grand Prix | yas_marina | 22 | 23.4 [22.3, 24.9] | 0.30 | 22.1 | 0 / 1 | - |

## Safety Car risk and race facts

Per 100 green laps after lap 1, venue-adjusted. RR = venue relative risk (observed / expected deployments at this venue in other races, shrunk to 1). P(any) = probability of at least one SC or VSC.

| R | Race | Laps | Actual SC/VSC | SC / VSC per 100 | RR (obs/exp, races) | P(any) | Baseline | Stint caps |
|---|---|---|---|---|---|---|---|---|
| 1 | Bahrain Grand Prix | 57 | none | 0.67 / 0.57 | 1.08 (1/0.77, 1) | 0.57 | S-12-H-33-H (14/20) | H29 S22 |
| 2 | Saudi Arabian Grand Prix | 50 | SC 7-9 | 0.39 / 0.39 | 0.74 (0/0.70, 1) | 0.41 | M-7-H (13/18) | H48 M41 S20 |
| 3 | Australian Grand Prix | 58 | VSC 17-18, VSC 58-58 | 0.83 / 0.47 | 1.34 (3/1.73, 1) | 0.59 | M-9-H-37-H (12/17) | H33 M21 S7 |
| 4 | Japanese Grand Prix | 53 | RED 1-2 | 0.42 / 0.36 | 0.69 (1/2.37, 2) | 0.42 | M-15-M-34-H (3/17) | H33 M24 S16 |
| 5 | Chinese Grand Prix | 56 | SC 22-26, SC 27-31 | 0.29 / 0.34 | 0.65 (1/2.58, 2) | 0.39 | M-11-H-23-H (4/17) | H38 M23 S20 |
| 6 | Miami Grand Prix | 58 | VSC 23-23, SC 28-32 | 0.42 / 0.35 | 0.80 (1/1.73, 1) | 0.45 | M-24-H (8/19) | H47 M37 S29 |
| 7 | Emilia Romagna Grand Prix | 63 | none | 0.90 / 0.77 | 1.45 (2/0.76, 1) | 0.70 | M-24-H (13/19) | H56 M40 S8 |
| 8 | Monaco Grand Prix | 78 | RED 1-1 | 0.58 / 0.50 | 0.92 (3/3.45, 2) | 0.62 | M-51-H (3/6) | H60 M60 S29 |
| 9 | Canadian Grand Prix (wet) | 70 | SC 25-29, SC 54-58 | 0.60 / 0.51 | 1.01 (1/0.97, 1) | 0.60 | - | H32 M30 |
| 10 | Spanish Grand Prix | 66 | none | 0.63 / 0.54 | 1.01 (3/2.95, 2) | 0.60 | S-14-M-37-H (11/20) | H40 M30 S27 |
| 11 | Austrian Grand Prix | 72 | VSC 66-66 | 0.47 / 0.34 | 0.76 (2/3.28, 2) | 0.52 | M-21-H-50-M (8/20) | H37 M29 S10 |
| 12 | British Grand Prix (wet) | 52 | none | 0.84 / 0.72 | 1.42 (3/1.52, 1) | 0.61 | - | H20 M29 S18 |
| 13 | Hungarian Grand Prix | 70 | none | 0.35 / 0.30 | 0.56 (1/3.35, 2) | 0.45 | M-7-H-36-H (5/19) | H44 M33 S16 |
| 14 | Belgian Grand Prix | 44 | none | 0.74 / 0.63 | 1.21 (2/1.32, 1) | 0.52 | M-12-H-29-H (6/15) | H34 M18 S7 |
| 15 | Dutch Grand Prix | 72 | none | 1.33 / 1.14 | 2.12 (4/0.83, 1) | 0.85 | M-29-H (13/20) | H54 M35 S26 |
| 16 | Italian Grand Prix | 53 | none | 0.56 / 0.48 | 0.90 (2/2.43, 2) | 0.50 | M-15-H (7/19) | H42 M22 S2 |
| 17 | Azerbaijan Grand Prix | 51 | VSC 51-51 | 0.59 / 0.42 | 0.96 (2/2.15, 2) | 0.48 | M-13-H (11/19) | H55 M20 S5 |
| 18 | Singapore Grand Prix | 62 | none | 0.51 / 0.44 | 0.82 (2/2.88, 2) | 0.52 | M-29-H (11/19) | H50 M40 S31 |
| 19 | United States Grand Prix | 56 | SC 3-5 | 0.58 / 0.58 | 1.10 (3/2.54, 2) | 0.55 | M-26-H (11/19) | H44 M34 S7 |
| 20 | Mexico City Grand Prix | 71 | SC 1-6 | 0.73 / 0.63 | 1.17 (4/3.12, 2) | 0.66 | M-30-H (10/17) | H53 M35 S5 |
| 21 | Sao Paulo Grand Prix (wet) | 69 | VSC 28-29, RED 30-33, SC 39-42 | 0.80 / 0.68 | 1.36 (2/0.95, 1) | 0.69 | - | - |
| 22 | Las Vegas Grand Prix | 50 | none | 0.75 / 0.64 | 1.21 (3/2.12, 2) | 0.57 | M-11-H-29-H (11/18) | H32 M18 S6 |
| 23 | Qatar Grand Prix | 57 | SC 1-4, SC 35-39, SC 40-42 | 0.47 / 0.57 | 1.08 (1/0.77, 1) | 0.51 | M-35-H (9/15) | H33 M38 S21 |
| 24 | Abu Dhabi Grand Prix | 58 | VSC 2-3 | 0.43 / 0.31 | 0.70 (0/0.85, 1) | 0.44 | M-22-H (11/17) | H49 M29 S26 |

## Notes

- R4: red_flag: simulated as a Safety Car (free tyre change not modelled)
- R8: red_flag: simulated as a Safety Car (free tyre change not modelled)
- R9: no_baseline: no finisher ran an all-dry, two-compound plan
- R12: no_baseline: no finisher ran an all-dry, two-compound plan
- R21: no_baseline: no finisher ran an all-dry, two-compound plan
- R21: red_flag: simulated as a Safety Car (free tyre change not modelled)
