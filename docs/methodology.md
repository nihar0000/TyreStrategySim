# Methodology

Plain-language explanations of each modelling decision, with the equations behind them.
This document grows phase by phase: lap cleaning (§1), degradation (§2), pit loss (§3), Safety
Cars (§4), the simulator (§5) and the strategy optimiser (§6).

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
| 3 | `flag_track_status` | Under a Safety Car, Virtual Safety Car or red flag the whole field drives slowly on purpose. Under a local yellow, drivers must slow down in that part of the track. The first lap after a neutralisation is a restart (cold tyres, bunched field) and is slow too. | Official race-control messages define time windows (e.g. from `SAFETY CAR DEPLOYED` to `TRACK CLEAR`; after a red flag, until `SESSION STARTED`). A lap is flagged if its time span overlaps any window; each driver's first lap after a SC/VSC/red period is flagged as well, and so is the lap in which a standing or rolling restart begins (after a red flag the field may do a formation lap first: at 2026 Monaco the standing-start lap took 143–167 s against a 78 s median). 2026 race control sends red flags as `RED FLAG - RACE SUSPENDED` without a RED flag value; both wordings are recognised. |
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

That is why models are fitted per circuit × compound × season, as the spec asks. Forecasting a
circuit with no race data yet (a new venue, or a race not yet run) is deferred to Phase 6, next
to the FP2 race-weekend mode (owner decision, 2026-11-24): it needs season-pooled slopes with the
between-race spread (τ²) added, plus guessed compound offsets, pit loss and race length, and
Friday long runs are the honest way to replace those guesses with measured data. The Phase 2
acceptance line "beats all baselines on most races" is met within races but not across races; the
report states both.

## 3. Pit loss: what does a stop cost?

### 3.1 What a stop costs, and how it is measured

A stop costs the drive through the pit lane at the speed limit instead of racing past it, the
time stationary while the wheels are changed, and a slow out-lap on cold tyres. Pit lanes differ
(Spa costs about 19–21 s, Imola about 28 s), so the cost is measured for every race from its own stops and
never typed in by hand.

For a **green-flag stop** (no Safety Car):

    loss = (in-lap + out-lap) − (model in-lap + model out-lap)

The "model" laps are what the race's degradation model says that car would have done on those two
laps without stopping: its own pace, the fuel load on that lap, the worn tyre on the in-lap and the
new set on the out-lap. The spec asks for "the driver's median clean lap nearby, fuel-corrected";
the model lap is that idea taken all the way, because it also corrects for the tyre age resetting
and the compound changing at the stop (ADR 0009). It is exactly the quantity the simulator adds on
top of its own modelled laps, so measuring and simulating agree by construction.

The check that convinces: pit-lane geometry doesn't change from year to year, so the same venue
should give the same loss every season. From `tyresim fit --models race,pit`:

| Venue | 2024 | 2025 | 2026 |
|---|---|---|---|
| Bahrain | 24.5 s | 24.2 s | – |
| Imola | 28.4 s | 28.0 s | – |
| COTA | 21.5 s | 21.5 s | 21.6 s |
| Suzuka | 22.6 s | 23.9 s | 23.8 s |
| Mexico City | 23.6 s | 23.3 s | 24.1 s |
| Red Bull Ring | 21.0 s | 21.6 s | 22.1 s |

Marina Bay dropped from 30.3 s (2024) to 23.8 s (2025), and OpenF1's own pit-lane time dropped by
a similar amount (29.5 → 24.1 s): the pit lane itself changed.

### 3.2 Which stops count

OpenF1's three sources of stops disagree at some races. The laps feed's out-lap marker is
consistently right. The stint table can put a boundary a lap early (11 of 68 races) and splits one
set into 1-lap "stints" when the field is sent through the pit lane under a Safety Car (2024
Qatar, 2025 Canada). `/pit` can miss stops (2026 Australia). So stops are the stint boundaries of
each driver's real strategy after two repairs: "stints" that just continue the same set are
merged, and a boundary moves to the nearest out-lap marker within 2 laps. A boundary no marker
confirms is not measured. Stops at the end of lap 1, under a red flag, or with a green in-lap and
a neutralised out-lap (neither a green nor a cheap stop) are counted and left out.

### 3.3 Per race and per season

Per race: the median green loss, the spread of an *ordinary* stop (interquartile range / 1.349 of
the stops that aren't slow, a robust σ) and the median's standard error (√(π/2)·σ/√n). Slow stops
are left out of that spread because the simulator draws them from the season's slow-stop tail;
counting them twice would make a race with few stops look wildly variable. A green stop below
10 s or more than 20 s above its race's median is left out altogether (a garage visit or repair,
not a stop anyone plans: 2026 Australia had one at 1,091 s). A race needs at least 5 measurable green stops. Five races
don't have them (2024 Saudi Arabia and Qatar, 2026 Monza, Baku and Las Vegas: nearly everyone
stopped under a Safety Car or red flag), so they can't be optimised. The simulator samples the race's median from its standard error
once per simulated race, so a race measured from few stops gets a wider, honest spread.

Per season, always leaving out the race being simulated:
- **Slow stops**: a stop more than 3 s slower than its race's median counts as slow (a wheel-gun
  problem, an unsafe-release hold, a served penalty). The season's share of slow stops (about 9–11 %
  in every season) and an exponential excess form a tail mixture.
- **Stops under a VSC** cost a share of the green loss measured from data: under a VSC every car
  keeps its gap, so laps compare cleanly. Season medians 0.70, 0.57 and 0.82.
- **Stops under a Safety Car**: the field bunches up behind the Safety Car, and a car that pitted
  catches the train back on the following laps. Summed lap times can't follow that: per-stop
  ratios spread over interquartile ranges 1.05–1.67 wide (some negative), with season medians of
  0.28, 0.67 and 0.90. So the SC multiplier stays at the documented 0.4 (a 22 s stop costs ~9 s;
  `sc_pit_loss_from_data: false`), and the measured value is still shown in the report. Measuring
  it properly needs gap-to-leader data, the spec's v2 "gap effect".

## 4. Safety Cars and Virtual Safety Cars

### 4.1 Why model them

A neutralisation slows the whole field, so a stop made under it is cheap. A plan that is best when
nothing happens can be the wrong call where a Safety Car is likely. Every simulated race therefore
draws its own random Safety Car story.

### 4.2 The model

- **Per-lap risk on laps 2+**, per kind: deployments that started on lap 2 or later divided by the
  green laps at risk, over the target's season. It stays per season because the regime changed:
  2026 race control used the VSC far more often (24 VSCs, against 7 in 2024).
- **Venue risk** (ADR 0008). Safety Cars come from the track layout (walls, run-off, where a
  stopped car can be recovered), not from car or tyre rules, so a venue's history is pooled across
  seasons with a hand-curated venue key (`configs/circuits.yaml`). The 2026 "Spanish Grand Prix"
  was at Madrid, not Barcelona, so race names can't be the key. Relative risk:

      RR = (s + observed) / (s + expected),     s = sc_venue_prior_events = 2

  `observed` counts deployments at this venue in its other races; `expected` is what the season
  rates would have predicted there. This is the Gamma–Poisson form of the spec's Beta-Binomial
  shrinkage (the two agree at small per-lap rates). A venue keeps the season rate until its history
  holds a couple of expected deployments, then moves towards its own record. A new venue (2026
  Madrid or Sepang) gets RR = 1.
- **Lap 1** (start crashes) has its own probability, pooled over every race (8 of 58 dry races).
- **Lengths** are drawn from the observed lap counts of each kind. **Lap time under SC/VSC** is the
  season median of neutralised lap / normal lap (×1.44 under SC and ×1.16 under VSC in 2026).
- The race being simulated is always left out, so a recommendation never peeks at its own race's
  Safety Car luck. Red flags are simulated as Safety Cars; the free tyre change under a red flag is
  not modelled.

### 4.3 Drawing a race

For every simulated race and lap, a uniform random number below the per-lap risk starts a period
of a sampled length. Which laps it covers comes from a running maximum of "start lap + length − 1"
along the race, so there is no loop over laps. A Safety Car overrides a VSC. One approximation:
the risk is estimated per *green* lap, but starts are drawn on every lap, so a start during a
running period extends it slightly (a few per cent more neutralised laps than the hazard implies).

## 5. The race simulator

### 5.1 One simulated race

For lap *n* of a plan:

    green lap:       base + γ·n + offset_c + β_c·age + warm-up + cliff + noise
    SC / VSC lap:    factor × (base + γ·n)          (everyone at neutralised pace)
    stop on lap n:   + pit loss (its ordinary cost × the SC/VSC share if lap n is neutralised;
                     a slow-stop extra is added in full)
    race time      = sum of all laps

- Every simulated race uses one of the race's 200 bootstrap parameter draws, so it carries "the
  tyres might wear a bit faster than we think" as well as lap noise. Slopes are moved to their
  partially pooled value (§2.5) when the season artifact has one.
- The simulated car is the field's median car; `--driver` picks a real one. Pace doesn't change
  which plan is fastest, only the totals.
- Every set fitted at a stop is new (age 0 on the out-lap). The out-lap gets no warm-up term: the
  fit never saw an out-lap, and its cold-tyre time is already inside the measured pit loss. Under a
  Safety Car the tyre age keeps counting, as it does in the fitted data.
- Race times are "model race time": the standing start is left out (it is the same for every plan),
  so differences between plans are what matter.

### 5.2 Common random numbers (ADR 0006)

All plans are run against the *same* random draws: in simulated race 17 the parameter draw, the lap
noise, the Safety Car on lap 23 and the cost of every plan's first stop are identical for every
plan. Comparing two plans then compares like with like. With independent draws, plan A could look
better simply because its simulations happened to get more Safety Cars. A consequence worth
knowing: lap noise and the car's pace hit every plan identically, so they cancel in every
comparison. Differences come from the tyres, the stops and their timing against the Safety Cars.
Tests check that a plan's results don't depend on which other plans run beside it, or in what order.

### 5.3 Speed

The part that doesn't depend on the plan (pace, noise, neutralised laps) is summed once. A plan's
tyre time on green laps is linear in four per-compound terms, so the tyre time of every plan in
every simulated race is one matrix product of the green-lap mask (sims × laps) with the plans' lap
designs. 10,000 races × 20 plans × 70 laps take about 0.1–0.3 s on a laptop (spec budget: 3 s);
a CI job checks it.

## 6. Choosing a strategy (ADR 0007)

1. **Every legal plan**: 1 to 3 stops, at least two dry compounds, every stint at least 5 laps and
   no longer than that compound's cap at this race. The cap is the 95th percentile of the tyre
   lives teams ran there × 1.1, because the degradation curve is only measured that far. A 57-lap
   race has about half a million plans.
2. **Stage 1, deterministic screen**: each plan's expected time (mean parameters, no noise, no
   Safety Car, expected stop cost) from a stint-cost lookup table, all half-million in about 0.2 s.
   The best 50 survive, at most 3 per compound sequence, so the next stage compares genuinely
   different plans. The baseline is always added.
3. **Stage 2, Monte Carlo**: 10,000 races with common random numbers, in three Safety Car modes:
   the fitted risk, none at all, and exactly one at a random lap.
4. **The table** has one row per compound sequence (its best plan): mean, spread (P10/P50/P90,
   CVaR-90 = the mean of the worst 10 %), the gap to the best plan race by race with its P10..P90,
   P(beats the best plan), P(beats the baseline), the rank with Safety Cars off and with one
   forced, and the **pit window**: the pit laps whose expected time is within 1 s of that plan's
   best, per stop.

Example, 2026 Japanese GP (`tyresim optimise --season 2026 --circuit japan`): the best plan is
MEDIUM to lap 18 then HARD (window laps 14–22). HARD-35-MEDIUM is 0.3 s behind and wins 32 % of the
simulated races head to head. The real baseline, M-21-H, is 0.5 s slower on average but faster
in 57 % of the simulated races, so the two are effectively tied. Two-stop plans lose about 9 s.

### 6.1 Known limitations

- **Single car, time only.** Teams optimise finishing position (traffic, rivals, undercuts); this
  optimises the car's own race time. Position-aware simulation is a stretch goal.
- **Hindsight on tyres and pit loss.** A race is simulated with its own fitted degradation and pit
  loss ("knowing how the tyres behaved"); only the Safety Car risk leaves the race out.
- **The soft tyre is favoured where it is modelled** (owner-reviewed, 2026-11-24). At most
  races where the soft is fitted (7 of 10 in the 2026 reports), the optimiser prefers soft-heavy
  plans that beat the real baseline by 7–45 s in simulation (2025 Bahrain +31 s; 2026 Barcelona
  +45 s, pinned against the soft stint cap); at the other 3 (Madrid, Singapore, Austin) it matches
  the real plan within 1 s. Where the soft isn't fitted, it matches teams within 0–2.5 s (2024
  Monza +2.1 s, 2026 Japan +0.5 s, Belgium identical, China +2.5 s). Reports:
  `reports/strategy/{2024/r16,2025/r04,2026/*}`. The engine is verified, so
  the cause is the per-race compound parameters: they are noisy on few soft laps, and some are
  unphysical (2025 Bahrain fits a fresh MEDIUM 0.42 s/lap slower than a fresh HARD). Teams also
  hold back soft sets for qualifying and track position, which the model doesn't see. Phase 4's
  backtest will measure this; the planned fix (pooling compound offsets by C-number, physical-order
  checks) will be judged on backtest regret.
- Not modelled: used tyre sets, the tyre allocation, the free tyre change under a red flag,
  traffic, and the standing start.
