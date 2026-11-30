# Strategy inputs 2025: pit loss and Safety Car risk

Config hash `b89574a8b516b139`. Built from the saved race-facts and pit-loss artifacts. Season numbers use every race; the simulator recomputes them leaving out the race being simulated. Each race's Safety Car risk below already leaves it out.

## Season numbers

- Slow-stop tail: P(slow) = 0.103, excess beyond 3 s ~ exponential, mean 4.6 s (data (n=428 stops, 44 slow)).
- Pit loss under SC: x0.40 (config (SC not estimated from lap times; measured median 0.67, n=65)).
- Pit loss under VSC: x0.57 (data (n=22)).
- Deployments per 100 green laps: SC 0.79, VSC 0.70 (2025: 9 deployments in 1145 laps (20 races); 2025: 8 deployments in 1145 laps (20 races)).
- Lap time under SC x1.48, under VSC x1.25; 8 of 58 races had a lap-1 deployment (all seasons).

## Pit loss per race

Green stop: (in-lap + out-lap) minus the degradation model's laps for that car. Median [IQR] in seconds; SE is the median's standard error (sampled by the simulator). Lane = OpenF1 pit-lane time, a cross-check only.

| R | Race | Venue | Green stops | Median [IQR] | SE | Lane | SC / VSC stops | Flags |
|---|---|---|---|---|---|---|---|---|
| 2 | Chinese Grand Prix | shanghai | 23 | 23.1 [21.8, 23.5] | 0.31 | 22.7 | 0 / 0 | - |
| 3 | Japanese Grand Prix | suzuka | 17 | 23.9 [23.2, 25.5] | 0.54 | 23.5 | 0 / 0 | - |
| 4 | Bahrain Grand Prix | bahrain | 28 | 24.2 [23.1, 24.8] | 0.30 | 24.8 | 14 / 0 | - |
| 5 | Saudi Arabian Grand Prix | jeddah | 16 | 20.9 [20.0, 21.6] | 0.40 | 20.7 | 0 / 0 | - |
| 7 | Emilia Romagna Grand Prix | imola | 10 | 28.0 [26.9, 28.6] | 0.51 | 30.2 | 9 / 15 | - |
| 8 | Monaco Grand Prix | monaco | 25 | 19.8 [19.0, 22.1] | 0.39 | 24.2 | 0 / 0 | - |
| 9 | Spanish Grand Prix | barcelona | 39 | 22.9 [22.0, 23.9] | 0.27 | 22.0 | 14 / 0 | - |
| 10 | Canadian Grand Prix | montreal | 29 | 20.0 [19.4, 21.0] | 0.23 | 23.6 | 0 / 0 | - |
| 11 | Austrian Grand Prix | red_bull_ring | 25 | 21.6 [20.6, 22.4] | 0.31 | 21.5 | 1 / 0 | - |
| 14 | Hungarian Grand Prix | hungaroring | 24 | 21.3 [20.6, 23.4] | 0.31 | 21.6 | 0 / 0 | - |
| 15 | Dutch Grand Prix | zandvoort | 8 | 18.9 [18.2, 20.0] | 0.59 | 17.6 | 23 / 0 | - |
| 16 | Italian Grand Prix | monza | 13 | 25.1 [25.0, 25.9] | 0.24 | 24.7 | 0 / 0 | - |
| 17 | Azerbaijan Grand Prix | baku | 18 | 21.8 [21.1, 22.7] | 0.33 | 20.5 | 1 / 0 | - |
| 18 | Singapore Grand Prix | marina_bay | 22 | 23.8 [23.1, 26.9] | 0.21 | 24.1 | 0 / 0 | - |
| 19 | United States Grand Prix | cota | 18 | 21.5 [20.5, 22.1] | 0.34 | 24.0 | 0 / 1 | - |
| 20 | Mexico City Grand Prix | mexico_city | 23 | 23.3 [22.0, 24.2] | 0.31 | 22.6 | 0 / 0 | - |
| 21 | Sao Paulo Grand Prix | interlagos | 30 | 22.2 [21.7, 23.4] | 0.15 | 23.5 | 2 / 2 | - |
| 22 | Las Vegas Grand Prix | las_vegas | 16 | 22.6 [20.7, 23.4] | 0.49 | 21.4 | 0 / 4 | - |
| 23 | Qatar Grand Prix | lusail | 20 | 27.4 [26.5, 28.2] | 0.26 | 28.5 | 1 / 0 | - |
| 24 | Abu Dhabi Grand Prix | yas_marina | 24 | 23.0 [22.6, 24.4] | 0.30 | 21.9 | 0 / 0 | - |

## Safety Car risk and race facts

Per 100 green laps after lap 1, venue-adjusted. RR = venue relative risk (observed / expected deployments at this venue in other races, shrunk to 1). P(any) = probability of at least one SC or VSC.

| R | Race | Laps | Actual SC/VSC | SC / VSC per 100 | RR (obs/exp, races) | P(any) | Baseline | Stint caps |
|---|---|---|---|---|---|---|---|---|
| 2 | Chinese Grand Prix | 56 | none | 0.97 / 0.86 | 1.17 (3/2.26, 2) | 0.69 | M-14-H (12/19) | H49 M22 |
| 3 | Japanese Grand Prix | 53 | none | 0.60 / 0.53 | 0.72 (1/2.15, 2) | 0.52 | M-23-H (13/20) | H38 M36 S22 |
| 4 | Bahrain Grand Prix | 57 | SC 32-35 | 0.56 / 0.56 | 0.77 (0/0.61, 1) | 0.54 | S-9-M-28-H (5/19) | H32 M31 S30 |
| 5 | Saudi Arabian Grand Prix | 50 | SC 1-3 | 0.98 / 0.87 | 1.20 (1/0.50, 1) | 0.65 | M-20-H (13/18) | H52 M25 |
| 6 | Miami Grand Prix (wet) | 57 | VSC 2-3, VSC 29-30, VSC 33-34 | 0.92 / 0.81 | 1.17 (3/2.29, 2) | 0.68 | H-34-M (2/2) | H37 M35 |
| 7 | Emilia Romagna Grand Prix | 63 | VSC 29-31, SC 46-53 | 0.55 / 0.48 | 0.75 (0/0.68, 1) | 0.55 | M-13-H-30-H (11/18) | H37 M36 |
| 8 | Monaco Grand Prix | 78 | VSC 2-4 | 0.65 / 0.50 | 0.77 (2/3.20, 2) | 0.65 | H-48-M (3/17) | H60 M54 S30 |
| 9 | Spanish Grand Prix | 66 | SC 55-60 | 0.62 / 0.62 | 0.84 (2/2.79, 2) | 0.62 | S-18-M-46-S-55-S (8/17) | H12 M33 S26 |
| 10 | Canadian Grand Prix | 70 | SC 67-70 | 0.74 / 0.74 | 1.00 (0/0.00, 0) | 0.69 | H-56-M (5/18) | H60 M22 S6 |
| 11 | Austrian Grand Prix | 70 | SC 1-3 | 0.83 / 0.73 | 0.99 (3/3.05, 2) | 0.70 | M-25-H-51-M (4/16) | H42 M34 S17 |
| 12 | British Grand Prix (wet) | 52 | VSC 2-4, VSC 5-7, SC 14-17, SC 18-21 | 1.12 / 0.99 | 1.42 (3/1.52, 1) | 0.71 | - | H14 M14 S15 |
| 13 | Belgian Grand Prix (wet) | 44 | none | 0.83 / 0.74 | 1.06 (2/1.79, 2) | 0.56 | - | H35 M36 |
| 14 | Hungarian Grand Prix | 70 | none | 0.49 / 0.44 | 0.59 (1/3.08, 2) | 0.55 | M-35-H (8/19) | H51 M44 S18 |
| 15 | Dutch Grand Prix | 72 | SC 23-26, VSC 31-32, SC 53-57, SC 65-68 | 0.40 / 0.46 | 0.72 (0/0.78, 1) | 0.53 | M-23-H-53-S (5/18) | H57 M26 S29 |
| 16 | Italian Grand Prix | 53 | none | 0.78 / 0.69 | 0.95 (2/2.23, 2) | 0.60 | M-29-H (10/18) | H55 M49 S11 |
| 17 | Azerbaijan Grand Prix | 51 | SC 1-4 | 1.03 / 0.91 | 1.25 (3/1.99, 2) | 0.67 | M-21-H (10/19) | H44 M40 |
| 18 | Singapore Grand Prix | 62 | none | 0.72 / 0.64 | 0.86 (2/2.64, 2) | 0.63 | M-25-H (8/20) | H52 M53 S36 |
| 19 | United States Grand Prix | 56 | VSC 7-9 | 0.95 / 0.74 | 1.15 (3/2.34, 2) | 0.66 | M-31-S (13/19) | H30 M36 S33 |
| 20 | Mexico City Grand Prix | 71 | VSC 70-71 | 0.87 / 0.67 | 1.04 (3/2.82, 2) | 0.71 | S-24-M-47-S (6/17) | H52 M45 S40 |
| 21 | Sao Paulo Grand Prix | 71 | SC 2-5, VSC 7-8 | 0.74 / 0.65 | 1.00 (0/0.00, 0) | 0.68 | M-34-S-50-M (5/17) | H31 M43 S31 |
| 22 | Las Vegas Grand Prix | 50 | VSC 2-4, VSC 16-16 | 0.62 / 0.41 | 0.75 (1/1.99, 2) | 0.48 | M-21-H (11/17) | H52 M27 S2 |
| 23 | Qatar Grand Prix | 57 | SC 7-10 | 1.17 / 1.17 | 1.60 (2/0.49, 1) | 0.77 | M-7-M-32-H (11/18) | H27 M27 S24 |
| 24 | Abu Dhabi Grand Prix | 58 | none | 0.95 / 0.85 | 1.15 (1/0.60, 1) | 0.70 | M-16-H (9/20) | H48 M28 S8 |

## Notes

- R12: no_baseline: no finisher ran an all-dry, two-compound plan
- R13: no_baseline: no finisher ran an all-dry, two-compound plan
