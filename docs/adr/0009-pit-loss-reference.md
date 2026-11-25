# ADR 0009: Pit loss is measured against the degradation model's laps

- **Status:** Accepted (approved with the Phase 3 plan, 2026-11-24)
- **Date:** 2026-11-24
- **Implements:** PROJECT_SPEC §7.2 (pit-loss model), with one deviation

## Context

The spec defines `pit_loss = (in_lap + out_lap) − 2 × reference_clean_lap`, the reference being
"the driver's median clean lap nearby, fuel-corrected". A stop also changes the tyres. The in-lap
runs on the worn set and the out-lap on a new one, often of another compound, and the two can
differ by more than a second from the nearby median. Clean laps near a stop are also scarce (traffic
after rejoining), so a nearby median shifts depending on which side of the stop the laps fall.

The simulator models the in-lap and out-lap as ordinary laps (old set on the in-lap, new set at age
0 on the out-lap) and adds the pit loss on top. Whatever is measured must be exactly that excess.

## Decision

1. **Green stops**: loss = (in-lap + out-lap) − (model in-lap + model out-lap), with the model laps
   from the race's degradation fit for that car (its pace, γ·lap, the old set's compound and age on
   the in-lap, the new set's on the out-lap) via `degradation.normal_lap_time`.
2. **The out-lap gets no warm-up term**, in measurement and in simulation alike (one shared helper,
   `degradation.sim_warmup`): the fit never saw out-laps, so their cold-tyre time belongs to the
   pit loss.
3. **Stops under SC/VSC** are measured from the in-lap to the end of the neutralisation against
   the median of the cars that didn't stop in it. The in-lap's status decides the kind: a stop is
   cheap only if the car came in while the field was slowed.
4. **The SC multiplier stays on its configured value** (`sc_pit_loss_from_data: false`): summed
   lap times can't follow the bunching behind a Safety Car (per-stop ratios spread widely and
   season medians range from 0.28 to 0.90). VSC multipliers come from data.

## Consequences

- Measured green losses repeat per venue across seasons within about a second (Bahrain 24.5 / 24.2 s,
  COTA 21.5 / 21.5 / 21.6 s), and correlate 0.78–0.80 per stop with OpenF1's pit-lane time in
  2024–2025 (0.58 in 2026, where several races were measured from 5–9 green stops).
- Pit loss depends on the degradation fit: a race without one gets no pit-loss model, and a refit
  should be followed by `tyresim fit --models pit`. The pit sidecar's data hash covers the raw data
  and the degradation artifact used.
- Stops by cars or onto compounds the degradation model didn't fit can't be measured (counted as
  `not_in_model`).
- `load_race_model` refuses a pit-loss artifact whose data hash doesn't name the current
  degradation artifact (a degradation refit without `--models pit`).
- The reference uses the race's own point estimates, while the simulator moves slopes to their
  partially pooled value. The measured loss therefore carries (β_race − β_pooled) × in-lap age,
  a few tenths of a second, shared by every plan with the same number of stops.
- Single green stops are checked too: below `pit_loss_min_s` or more than
  `pit_sample_max_excess_s` above the race median, a stop is left out as implausible.
