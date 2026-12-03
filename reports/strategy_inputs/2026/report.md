# Strategy inputs 2026: pit loss and Safety Car risk

Config hash `b89574a8b516b139`. Built from the saved race-facts and pit-loss artifacts. Season numbers use every race; the simulator recomputes them leaving out the race being simulated. Each race's Safety Car risk below already leaves it out.

## Season numbers

- Slow-stop tail: P(slow) = 0.105, excess beyond 3 s ~ exponential, mean 3.7 s (data (n=266 stops, 28 slow; 3 race(s) left out)).
- Pit loss under SC: x0.40 (config (SC not estimated from lap times; measured median 0.90, n=39)).
- Pit loss under VSC: x0.82 (data (n=70)).
- Deployments per 100 green laps: SC 1.34, VSC 2.12 (2026: 12 deployments in 895 laps (17 races); 2026: 19 deployments in 895 laps (17 races)).
- Lap time under SC x1.44, under VSC x1.16; 8 of 58 races had a lap-1 deployment (all seasons).

## Pit loss per race

Green stop: (in-lap + out-lap) minus the degradation model's laps for that car. Median [IQR] in seconds; SE is the median's standard error (sampled by the simulator). Lane = OpenF1 pit-lane time, a cross-check only.

| R | Race | Venue | Green stops | Median [IQR] | SE | Lane | SC / VSC stops | Flags |
|---|---|---|---|---|---|---|---|---|
| 1 | Australian Grand Prix | albert_park | 8 | 24.6 [21.9, 30.0] | 1.22 | 19.0 | 0 / 20 | - |
| 2 | Chinese Grand Prix | shanghai | 5 | 32.1 [27.8, 36.1] | 1.17 | 23.3 | 9 / 0 | - |
| 3 | Japanese Grand Prix | suzuka | 9 | 23.8 [23.1, 24.0] | 0.26 | 23.7 | 14 / 0 | - |
| 4 | Miami Grand Prix | miami | 18 | 19.9 [19.5, 20.2] | 0.17 | 23.1 | 2 / 0 | - |
| 6 | Monaco Grand Prix | monaco | 17 | 23.7 [22.7, 24.4] | 0.38 | 25.0 | 2 / 0 | - |
| 7 | Barcelona Grand Prix | barcelona | 40 | 24.7 [23.5, 25.3] | 0.25 | 22.6 | 0 / 4 | - |
| 8 | Austrian Grand Prix | red_bull_ring | 33 | 22.1 [21.6, 22.8] | 0.20 | 21.6 | 0 / 5 | - |
| 9 | British Grand Prix | silverstone | 17 | 20.7 [19.8, 21.6] | 0.30 | 28.9 | 9 / 6 | - |
| 10 | Belgian Grand Prix | spa | 5 | 20.6 [19.6, 22.0] | 0.69 | 24.2 | 1 / 11 | - |
| 11 | Hungarian Grand Prix | hungaroring | 36 | 22.8 [21.4, 23.6] | 0.35 | 21.9 | 0 / 7 | - |
| 13 | Italian Grand Prix | monza | 2 | 32.6 [30.9, 34.3] | 2.23 | 28.8 | 0 / 7 | pit_too_few_green_stops |
| 14 | Spanish Grand Prix | madrid | 14 | 27.3 [26.6, 28.4] | 0.39 | 31.4 | 0 / 11 | - |
| 15 | Azerbaijan Grand Prix | baku | 2 | 26.6 [24.7, 28.6] | 2.60 | 21.8 | 1 / 0 | pit_too_few_green_stops |
| 17 | Singapore Grand Prix | marina_bay | 17 | 24.6 [23.7, 25.2] | 0.31 | 24.4 | 0 / 4 | - |
| 18 | United States Grand Prix | cota | 29 | 21.6 [21.3, 23.2] | 0.15 | 24.2 | 0 / 1 | - |
| 19 | Mexico City Grand Prix | mexico_city | 18 | 24.1 [23.1, 27.4] | 0.30 | 22.8 | 2 / 1 | - |
| 21 | Las Vegas Grand Prix | las_vegas | 1 | 48.1 [48.1, 48.1] | 0.00 | 33.1 | 1 / 0 | pit_too_few_green_stops, pit_loss_out_of_range |

## Safety Car risk and race facts

Per 100 green laps after lap 1, venue-adjusted. RR = venue relative risk (observed / expected deployments at this venue in other races, shrunk to 1). P(any) = probability of at least one SC or VSC.

| R | Race | Laps | Actual SC/VSC | SC / VSC per 100 | RR (obs/exp, races) | P(any) | Baseline | Stint caps |
|---|---|---|---|---|---|---|---|---|
| 1 | Australian Grand Prix | 58 | VSC 12-14, VSC 18-20, VSC 34-34 | 2.19 / 2.92 | 1.54 (2/0.59, 1) | 0.96 | M-15-H (8/16) | H50 M27 S26 |
| 2 | Chinese Grand Prix | 56 | SC 10-13 | 1.58 / 2.72 | 1.21 (2/1.31, 2) | 0.92 | M-10-H (10/15) | H50 M22 S12 |
| 3 | Japanese Grand Prix | 53 | SC 22-27 | 0.78 / 1.34 | 0.60 (0/1.33, 2) | 0.72 | M-21-H (17/20) | H39 M30 S4 |
| 4 | Miami Grand Prix | 57 | SC 6-11 | 2.04 / 3.52 | 1.56 (2/0.56, 1) | 0.96 | M-27-H (15/18) | H44 M37 S20 |
| 5 | Canadian Grand Prix (wet) | 68 | VSC 31-32, VSC 46-46, VSC 53-54 | 1.36 / 2.15 | 1.01 (1/0.97, 1) | 0.92 | S-31-M (5/12) | H40 M50 S39 |
| 6 | Monaco Grand Prix | 78 | SC 60-65, RED 66-68 | 0.92 / 1.75 | 0.76 (1/1.94, 2) | 0.89 | M-32-H-65-S (5/15) | H59 M60 S41 |
| 7 | Barcelona Grand Prix | 66 | VSC 41-42, VSC 63-65 | 1.20 / 1.70 | 0.84 (1/1.59, 2) | 0.87 | M-14-H-37-H (8/16) | H33 M26 S24 |
| 8 | Austrian Grand Prix | 71 | VSC 25-26, VSC 52-53 | 1.15 / 1.64 | 0.80 (1/1.76, 2) | 0.88 | M-19-H-47-H (5/18) | H35 M27 S25 |
| 9 | British Grand Prix | 52 | VSC 22-22, VSC 39-39, SC 48-52 | 1.29 / 2.00 | 1.00 (0/0.00, 0) | 0.84 | M-23-H-47-S (14/20) | H30 M31 S8 |
| 10 | Belgian Grand Prix | 45 | SC 1-4, VSC 18-18, VSC 20-21 | 1.13 / 1.61 | 0.81 (0/0.47, 1) | 0.74 | M-18-H (11/18) | H33 M22 S14 |
| 11 | Hungarian Grand Prix | 70 | VSC 56-57 | 0.77 / 1.15 | 0.53 (0/1.78, 2) | 0.77 | M-21-H-42-H (6/19) | H41 M33 S36 |
| 12 | Dutch Grand Prix (wet) | 72 | RED 2-3, VSC 55-57, VSC 70-70 | 2.23 / 3.53 | 1.66 (4/1.61, 2) | 0.99 | S-2-S-24-H-55-S (2/17) | H38 M30 S31 |
| 13 | Italian Grand Prix | 53 | RED 3-4, VSC 28-29 | 0.78 / 1.27 | 0.60 (0/1.34, 2) | 0.71 | M-3-H (6/19) | H55 M55 S26 |
| 14 | Spanish Grand Prix | 57 | VSC 14-15 | 1.43 / 2.14 | 1.00 (0/0.00, 0) | 0.89 | M-14-H (6/18) | H52 M18 S22 |
| 15 | Azerbaijan Grand Prix | 51 | SC 31-35, SC 36-38 | 1.09 / 2.07 | 0.93 (1/1.23, 2) | 0.83 | M-30-S (8/16) | M35 S34 |
| 16 | Bahrain Grand Prix in Malaysia (wet) | 55 | SC 9-12, SC 43-51 | 1.34 / 2.12 | 1.00 (0/0.00, 0) | 0.87 | M-1-H-9-S (1/6) | H35 M49 S46 |
| 17 | Singapore Grand Prix | 62 | VSC 8-9, VSC 39-40 | 0.80 / 1.14 | 0.56 (0/1.57, 2) | 0.74 | M-29-S (6/17) | M42 S49 |
| 18 | United States Grand Prix | 56 | VSC 2-2, VSC 51-53 | 1.70 / 2.41 | 1.20 (2/1.34, 2) | 0.91 | S-25-H (6/18) | H44 M26 S31 |
| 19 | Mexico City Grand Prix | 71 | VSC 7-8, RED 44-46, SC 59-62 | 0.97 / 1.74 | 0.81 (1/1.72, 2) | 0.87 | S-31-M-44-S (8/15) | M37 S45 |
| 20 | Brazilian Grand Prix (wet) | 71 | none | 1.82 / 2.88 | 1.36 (2/0.95, 1) | 0.97 | - | S48 |
| 21 | Las Vegas Grand Prix | 50 | SC 19-25 | 1.61 / 2.78 | 1.25 (2/1.20, 2) | 0.90 | S-19-M (13/18) | M34 S36 |

## Notes

- R6: red_flag: simulated as a Safety Car (free tyre change not modelled)
- R12: red_flag: simulated as a Safety Car (free tyre change not modelled)
- R13: red_flag: simulated as a Safety Car (free tyre change not modelled)
- R19: red_flag: simulated as a Safety Car (free tyre change not modelled)
- R20: no_baseline: no finisher ran an all-dry, two-compound plan
