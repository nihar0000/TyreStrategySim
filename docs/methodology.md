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
| 3 | `flag_track_status` | Under a Safety Car, Virtual Safety Car or red flag the whole field drives slowly on purpose. Under a local yellow, drivers must slow down in that part of the track. The first lap after a neutralisation is a restart (cold tyres, bunched field) and is slow too. | Official race-control messages define time windows (e.g. from `SAFETY CAR DEPLOYED` to `TRACK CLEAR`; after a red flag, until `SESSION STARTED`). A lap is flagged if its time span overlaps any window; each driver's first lap after a SC/VSC/red period is flagged as well, and so is the lap in which a standing or rolling restart begins (after a red flag the field may do a formation lap first: at 2026 Monaco the standing-start lap took 143–165 s against a 78 s median). 2026 race control sends red flags as `RED FLAG - RACE SUSPENDED` without a RED flag value; both wordings are recognised. |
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

## 2. Tyre degradation: how much slower does each tyre get?

### 2.1 What we want to know

A strategist asks: "if I leave the car out on these tyres for ten more laps, how much time do I
lose?" The answer is the **degradation slope**: seconds lost per lap of tyre age, for each
compound, at this circuit. Everything in Phase 3 (pit windows, one stop versus two) is built on it.

### 2.2 The model

For each race, every clean lap is described as

    lap_time = μ + b_driver + o_compound + γ · race_lap + f_compound(tyre_age) + noise

| Term | Plain meaning | Rough expectation (prior, not a result) |
|---|---|---|
| μ | base pace of the event | about 90 s |
| b_driver | how fast this car/driver is (ADR 0004) | ± 1 s |
| o_compound | how much faster this compound is on a fresh set | soft ~0.5–1 s quicker than hard |
| γ | race progress: the car gets lighter (fuel) and the track grippier (rubber) | negative, a few hundredths of a second per lap |
| f_compound | tyre degradation: seconds lost versus a fresh set | a few hundredths to a tenth per lap of age |

The tyre curve f takes one of three shapes (chosen by data, ADR 0003):

- **linear**: `β · age`. Steady wear.
- **warm-up + linear**: `w · [first k laps after a stop] + β · age`. A new set is slow for a lap
  or two until it reaches temperature.
- **linear + cliff**: `β · age + δ · max(0, age − a*)²`. Past age a* the tyre "falls off a cliff"
  and gets slower faster.

Tyre age counts laps on the set, not laps since the stop. A set used in qualifying starts the
race a few laps old.

### 2.3 The confound, and why it is solvable

Inside one stint, tyre age and race lap go up together, one lap at a time. Two stories explain
that stint's lap times equally well:

- "the tyres got 0.08 s slower per lap", or
- "the tyres got 0.13 s slower per lap, but the car got 0.05 s faster per lap from burning fuel".

From one stint alone they cannot be told apart. **At a pit stop, though, tyre age drops back to
nearly zero while race lap keeps counting.** A driver who pits on lap 20 is on a fresh set on
lap 21, still late in the race and still light on fuel. Different drivers pit on different laps.
Fitting all stints of all drivers together therefore separates the two effects.

If you ignore the fuel effect, the tyre slope absorbs it and **degradation is underestimated**:
the car seems to wear its tyres less than it does, because the fuel gain hides the wear. A unit
test (`test_ignoring_fuel_underestimates_deg`) demonstrates this on synthetic data, and the
validation report measures what it costs on real races (the "no fuel correction" column).

The model refuses to fit a race where too few drivers have two or more clean stints, because
the two effects can't be separated there.

The most important test in the repo, `TestSyntheticRecovery`, builds races with known γ and β,
mixed exactly as in a real race (with outlier laps). It checks the fit recovers them within 5 %.

### 2.4 How sure are we? (block bootstrap)

We refit the model on 200 resampled versions of the race. Each version is built by drawing
**whole stints** with replacement. Laps within a stint are not independent (same driver, same
day, same set of tyres), so resampling single laps would make us look far more certain than we
are. Stints are resampled within each compound, so every compound appears in every version.

A resampled race must still be able to tell fuel from tyre wear: enough drivers with two or
more stints, and data behind every term. A resample that can't is drawn again (and counted).
Without this check, a resample with almost no pit-stop variety lets the fuel slope and the
tyre slope trade off freely, producing wild draws far from the actual fit. A race where such
resamples are the norm is not given an interval at all.

The spread of the 200 estimates gives the intervals in the report. The curve shape (warm-up,
cliff) stays as chosen on the full data, so the intervals leave out uncertainty about whether
a cliff exists at all. The 200 draws are saved in each race artifact so the Phase 3 simulator
can sample them: a strategy is then tested against "the tyres might wear a bit faster than we
think" as well as lap-to-lap noise.

### 2.5 Borrowing strength across races (partial pooling)

Some races give a compound only a handful of clean stints. On its own, such a slope is noisy.
Each race's slope is pulled towards the season average **for the same Pirelli C-number** (the
actual rubber, ADR 0005):

    β_pooled = w · β_race + (1 − w) · β_season,     w = τ² / (τ² + se²)

- `se` is how uncertain this race's estimate is: the width of the central 80 %
  (`deg_interval_level`) of its bootstrap draws, converted to a standard error. A few extreme draws can't inflate it the way
  they inflate a plain standard deviation.
- `τ²` is how much races genuinely differ for this rubber. It is estimated with the standard
  DerSimonian–Laird method, which compares each race's distance from the average to that race's
  own noise. A very noisy race (2024 Monaco, say) therefore can't hide real differences between
  the precise ones; a simpler version did exactly that and wiped out the differences between
  races.

A precise race keeps most of its own value (w close to 1). A noisy race borrows from the season
(w close to 0). When races genuinely differ a lot (circuit severity dominates), little pooling
happens. The uncertainty after pooling includes the uncertainty in the season average itself, so
it never drops to zero. Seasons are never pooled together (the 2026 regulation reset).

What is and isn't pooled, and where it lives:
- Only the linear tyre slope β is pooled. γ, warm-up, cliff and the compound offsets stay
  race-specific.
- For a compound with a cliff, β is the slope *before* the cliff, yet it is pooled with plain
  linear slopes of the same C-number: a known simplification.
- Pooled slopes are stored in the season artifact and in the report; each race artifact keeps
  its own unpooled draws. Which one the simulator uses is a Phase 3 decision.

### 2.6 Does it actually predict? (validation)

Every parameter used to score a stint is refitted without that stint. The curve shape (whether
there is a warm-up or a cliff, and where the cliff starts) was chosen once on the full race,
which slightly flatters the within-race scores (ADR 0003). The previous-race, leave-one-race-out
and forward-chaining comparisons are fully out of sample.

- **Anchored stints.** No model can know a held-out stint's absolute pace in advance (that
  depends on the driver's day and the track temperature). So every model gets the same
  information: the stint's first three clean laps set its level, and the model predicts the
  rest. That measures the *shape* of the stint, which is what strategy depends on.
- **Within a race:** whole driver-stints are held out (grouped K-fold). The comparison is
  against three baselines:
  - constant pace;
  - linear degradation without the fuel/track term;
  - the most recent earlier fitted race's model, matched on C-number. It counts in the headline
    only with at least `validation_min_compare_stints` matched stints.
- **Across races (the spec's main protocol):** season-average linear slopes from the other
  races (leave-one-race-out), and from earlier races only (forward chaining: never use the
  future to predict the past), compared with constant pace on the same stints. The report gives
  this result as prominently as the within-race one. If it is weak, that is evidence that
  degradation is mostly circuit-specific: the same rubber wears very differently at Bahrain
  and at Monaco.
- **A challenger:** gradient boosting fitted to the structured model's leftovers. If it wins
  everywhere, the structured model is missing something. If it doesn't, the interpretable model
  is the better tool. Both outcomes are reported honestly.
- **Calibration:** do the 80 % intervals contain about 80 % of held-out stint slopes? The report
  gives two numbers:
  - **parameter interval**: uncertainty in the average slope only. It is expected to cover far
    less than 80 % of individual stints.
  - **predictive interval**: adds the stint's own slope noise. That noise comes from the plain
    lap-to-lap spread, outlier laps included, because the observed stint slope is an ordinary
    least-squares slope over raw laps. A unit test checks that this interval covers about 80 %
    of stints on synthetic races where the model is exactly right.

  On real races, a shortfall left after that check suggests individual stints vary in slope more
  than lap noise explains (or that the curve form is wrong somewhere) . Possible causes include tyre management, set-to-set variation and
  track temperature. That is a finding for the Phase 3 simulator, not something to hide.

### 2.7 Physics checks

After every fit the code flags results a race engineer would question:

- γ positive, or outside a plausible band;
- a tyre that gets faster with age;
- a softer C-number wearing slower than a harder one;
- residual noise above about 1 s;
- compounds with too little data.

Flags never change the fit. They appear in the CLI output, the artifact sidecar and the report.
Some are real track behaviour: at low-wear circuits the hard and medium are often
indistinguishable, and a graining-prone compound can look odd. They are listed so a human can
decide.

### 2.8 Two findings from the 2024–2026 fits (owner-reviewed)

Both were raised under the "stop and ask" rule, checked, and accepted by the project owner on
2026-11-23. The numbers come from `reports/deg/{2024,2025,2026}/` (`tyresim fit`, git sha
a1355942).

**1. In 2026 the softer compound does not wear faster.**
- The median tyre slope across fitted races follows the textbook order in 2024
  (hard 0.049 < medium 0.071 < soft 0.089 s/lap) and in 2025 (0.034 < 0.054 < 0.077).
- In 2026 it flips: hard 0.052, medium 0.047, soft 0.035 s/lap.
- Softer degraded faster in only 13 of 26 compound pairs in 2026, against 19/25 in 2024 and
  17/23 in 2025.

Outside sources describe the same thing:
- F1 Chronicle's analysis of official timing data from every dry 2026 Grand Prix ("F1 Tyre
  Degradation in 2026: The Data Behind the Flipped Hierarchy", Oct 2026) finds the 2026 range
  the most closely matched of the ground-effect era: 0.008 s/lap between the fastest- and
  slowest-wearing compound.
- Pirelli's chief engineer at the 2026 Bahrain GP (held at Sepang) said the soft was at times
  "more consistent than the Medium because its higher level of grip helps limit sliding and,
  consequently, heat generation" (press.pirelli.com, 2 Oct 2026).
- Pirelli is designing higher-degradation tyres for 2027 because one-stop races dominated
  2026 (The Race).

The `softer_degrades_slower` flags in 2026 are therefore treated as real tyre behaviour of the
new construction, not a model fault. This is also a reason seasons are never pooled.

**2. Degradation is mostly circuit-specific.**
- Within a race the model predicts held-out stints well. It beats the no-fuel-correction
  baseline in 20/20, 20/20 and 15/17 races, and constant pace in 19/20, 14/20 and 12/17
  (2024/25/26).
- Slopes transferred from other races beat constant pace much less often: 6/20, 5/20 and 6/17
  races leave-one-race-out, and 6/18, 8/19 and 7/16 by forward chaining.
- The same rubber wears very differently by track: the 2024 C3 lost 0.139 s/lap at Bahrain and
  0.025 s/lap at Mexico.

That is why models are fitted per circuit × compound × season, as the spec asks. For a new
circuit with no data, the planned Phase 3 approach uses the season-pooled slope for each
C-number, with the between-race spread (τ²) added to its uncertainty, so recommendations stay
robust to "gentle or harsh track?". Friday FP2 long runs (stretch goal 2) would then replace the
guess with measured data. The Phase 2 acceptance line "beats all baselines on most races" is met
within races but not across races; the report states both.
