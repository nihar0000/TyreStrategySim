# Methodology

Plain-language explanations of each modelling decision, with the equations behind them.
This document grows phase by phase; sections for degradation, pit loss, Safety Cars and the
simulator are added as those phases are built.

## 1. Lap cleaning: which laps show a car's true pace?

### Why clean at all?

The degradation model (Phase 2) estimates how much slower a car gets per lap as its tyres wear.
That signal is small: typically a few hundredths of a second per lap. Many laps are slower for
reasons that have nothing to do with tyre wear: driving through the pit lane, following a Safety
Car, being stuck behind another car. If those laps stay in, the model learns the wrong thing. So
every lap gets a set of yes/no **flags**, one per reason it might be unrepresentative, and only
laps with no flag are used for fitting.

No lap is ever deleted. Flagged laps are still needed (in-laps and out-laps measure pit-stop time
loss in Phase 3), and keeping them makes the cleaning auditable.

### The rules, in order

| # | Flag | Why a lap is removed | How it is detected |
|---|---|---|---|
| 1 | `flag_inlap`, `flag_outlap` | The lap into and out of the pits includes the pit lane: about 20 s slower. | OpenF1 `/pit` gives the in-lap; the laps feed marks out-laps. Either source alone is enough, so one missing record can't leave a pit lap in. |
| 2 | `flag_lap1` | The race starts from a standstill. | Lap number 1. |
| 3 | `flag_track_status` | Under a Safety Car, Virtual Safety Car or red flag the whole field drives slowly on purpose. Under a local yellow, drivers must slow down in that part of the track. The first lap after a neutralisation is a restart (cold tyres, bunched field) and is slow too. | Official race-control messages define time windows (e.g. from `SAFETY CAR DEPLOYED` to `TRACK CLEAR`; after a red flag, until `SESSION STARTED`). A lap is flagged if its time span overlaps any window; each driver's first lap after a SC/VSC/red period is flagged as well. |
| 4 | `flag_deleted` | The stewards deleted the lap time because the driver gained time by leaving the track. | Race-control "TIME … DELETED" messages, matched to exactly one lap with that lap time (the stated "LAP n" breaks ties). |
| 4 | `flag_missing_data` | The lap has no time, no start time, or no known tyre compound. | Null checks. |
| 5 | `flag_traffic` | A car close behind another runs in turbulent "dirty air", loses downforce and goes slower than it could. | The average gap to the car ahead during the lap (OpenF1 `/intervals`, sampled every ~4 s) is below 1.5 s. The leader (OpenF1 reports a gap of 0.0) and lapped cars have no car close ahead. |
| 6 | `flag_non_dry` | Wet and intermediate tyres behave completely differently, and a drying track speeds up for reasons unrelated to tyre wear. The project models dry races only. | If anyone used wet/intermediate tyres, or rain was recorded in at least 3 one-minute weather samples during the race, **every** lap of that race is flagged. One isolated sample is treated as a sensor blip (2024 Spain). |
| 7 | `flag_outlier` | One-off slow laps the rules above didn't explain (a lock-up, a moment off track). | Robust rolling-median test, below. |
| 8 | `race_excluded` | If more than half of a race's laps are lost to **disruption**, the race is too disrupted to fit reliably. | Share of laps with a track-status, missing-data or non-dry flag > `max_lap_removal_fraction` (0.5). Traffic, pit, lap-1, deleted and outlier laps are removed one by one but don't count (ADR 0002). |

### The outlier test (rule 7)

Within each driver's stint, using only laps no earlier rule removed:

```
reference_i = median of lap i's neighbours (2 laps before, 2 after; lap i itself excluded)
residual_i  = laptime_i − reference_i
σ̂          = 1.4826 × median( |residual − median(residual)| )
outlier     ⇔ residual_i − median(residual) > 3.5 · σ̂      (slower laps only)
```

- **Why only slower laps?** What spoils a lap (a lock-up, a trip over a kerb) makes it slower.
  A lap faster than its neighbours is real pace; on 2024 data many "fast outliers" were the first
  flying lap on fresh tyres, which the warm-up and degradation terms need.

- **Why a rolling median, not one median per stint?** Lap times rise through a stint as the
  tyres wear. A single stint median sits in the middle, so the slow late-stint laps (exactly the
  degradation signal we want) would look like outliers and be removed. A short rolling median
  follows the trend.
- **Why leave lap i out of its own reference?** If it is included, a lap is often its own median,
  so many residuals are exactly zero and the spread σ̂ is underestimated. On synthetic data with
  pure Gaussian noise, an earlier version (lap included in its own median, slow and fast laps
  flagged) flagged about 11 % of laps. The current rule, which makes both changes, flags 0.3 %
  (44 of the 14,100 laps left after the other rules: 30 synthetic races of 10 drivers × 50
  laps, one stop on lap 25, noise σ 0.1 s, seeds 0–29).
- **Why 1.4826?** For normally distributed noise, 1.4826 × MAD estimates the standard deviation,
  so the threshold reads as "3.5 standard deviations". MAD (median absolute deviation) is used
  instead of the standard deviation because a single huge outlier barely moves it.
- **Why only laps not already removed?** An in-lap (+20 s) would inflate σ̂ and hide real outliers.

### What this does on real races

From the committed fixtures (2024 data, default settings; full table in `docs/data_dictionary.md`):

- **Bahrain** (dry, no Safety Car): 37.2 % of laps removed, mostly traffic (23.1 %); 709 clean
  laps. The leader, Verstappen, keeps 48 of his 57 laps.
- **Saudi Arabia** (dry, Safety Car on laps 7–9): the Safety Car laps and each driver's restart lap
  are flagged for the whole field. Traffic removes 36.1 % (Jeddah's DRS trains), but only 9.9 % of
  laps are lost to disruption, so the race is kept with 428 clean laps.
- **São Paulo** (wet): intermediates and rain are detected, so every lap is flagged and the race
  is excluded.
- **Whole 2024 season:** 21 of 24 races kept; the 3 excluded are exactly the wet races (Canada,
  Britain, São Paulo).

### Known limitations

- **Traffic is time-based, not position-based.** A car 1.4 s behind on a straight and one 1.4 s
  behind through slow corners are treated the same. The threshold is configurable.
- **Yellow flags apply to the whole field.** We don't know where each car is on track, so a local
  yellow flags every lap that overlaps it in time, not only the cars that passed through that
  sector. This is conservative: it removes more laps than strictly needed.
- **Lap start times are approximate** (OpenF1's own description), so laps right at the edge of a
  Safety Car window can be misplaced by a fraction of a second.
- **Real teams optimise for position, not lap time.** Cleaning removes traffic laps because the
  degradation model needs the car's free-air pace; the race simulation must add traffic back in
  (a v2 feature).
