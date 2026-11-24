# ADR 0003: Degradation model form, selection by grouped CV, and evidence rules

- **Status:** Accepted
- **Date:** 2026-11-23
- **Implements:** PROJECT_SPEC §7.1

## Context

The spec asks for a lap-time decomposition per race:

    lap_time = μ + b_driver + γ·race_lap + f_compound(tyre_age) + ε

It offers three candidate curves for f (linear; warm-up + linear; linear + cliff), to be chosen
by cross-validation. A cliff should be accepted only where the data supports it. Real data adds
three complications: some compounds have very few clean laps; laps inside one stint are
correlated; and the ~0.3 s lap-to-lap noise (median residual σ across the 2024–26 fits) has occasional slow laps the cleaning rules missed.

## Decision

1. **One joint fit per race, all compounds together.** γ (fuel + track) is shared by every
   compound. It is identified only because tyre age resets at a pit stop while race lap doesn't
   ("the confound", methodology §2). The fit is refused (`DegFitError`) when fewer than
   `deg_min_multi_stint_drivers` drivers have 2+ clean stints, or when the design is
   rank-deficient.
2. **A per-compound pace offset is added** (`o_compound`, relative to the hardest compound
   fitted). The spec's equation leaves it implicit, but without it a soft that is 0.8 s faster
   when new would be forced to start at the hard's pace, and its slope would be wrong.
3. **Huber regression** (scikit-learn `HuberRegressor`, ε = 1.35). It behaves like least squares
   for normal scatter and gives a slow outlier lap linear rather than quadratic weight. Columns
   are scaled before fitting and the coefficients are scaled back.
4. **Form selection by grouped K-fold CV, folds = driver-stints.** Holding out single laps would
   let a lap's neighbours give away its level. Selection is nested and greedy: every compound
   starts linear, then (most laps first) warm-up and then a cliff are tried. A term is kept only
   if all of the following hold:
   - it cuts held-out MAE by at least `deg_min_cv_gain_s`;
   - it has the physically right sign (warm-up and cliff must slow the car);
   - for a cliff, it has `cliff_min_laps` clean laps from `cliff_min_stints` stints past the
     onset age, and the linear phase doesn't run downhill (β ≥ 0);
   - for warm-up, at least `warmup_min_stints` stints show early post-stop laps and as many show
     later laps.

   Every training fold must also be able to identify the model; a fold that can't, or whose
   fit fails in the optimiser, is skipped, not scored with a term silently zeroed. Bootstrap
   resamples follow the same rule: one that isn't identifiable or can't be fitted is redrawn.
5. **Warm-up applies only to sets fitted at a pit stop.** First-stint tyres have done the
   formation lap and the standing-start lap 1 (which cleaning removes), so race laps 2–3 aren't
   cold-tyre laps.
6. **Thin compounds are not fitted.** A compound needs `deg_min_laps_per_compound` laps *and*
   `deg_min_stints_per_compound` stints; otherwise it is flagged `thin_data` and not fitted at that
   race, and the strategy optimiser leaves it out there (owner decision, 2026-11-24: thin data
   usually means teams judged that tyre uncompetitive at that race).
7. **Uncertainty: a block bootstrap over driver-stints, stratified by compound.** The forms stay
   fixed at the full-data choice. Stratification keeps every fitted compound in every resample;
   an unstratified resample could miss all stints of a thin compound and produce a fake
   "zero degradation" draw. Each resample must also identify the model (enough multi-stint
   drivers, full rank). Weak resamples are redrawn and counted. A race needing more than
   `bootstrap_max_attempts_factor` × `n_bootstrap` attempts is not fitted. Draws whose interval
   excludes the point estimate are flagged (`bootstrap_off_centre`).

## Consequences

- Good: an interpretable model with honest uncertainty. A beginner can read each parameter in
  seconds per lap.
- Good: the synthetic-recovery test checks that known γ and β come back within 5 %, and that
  ignoring γ underestimates degradation.
- Cost: the forms are chosen once on all the data, then held fixed for the bootstrap and the
  validation folds. Uncertainty about the *form* is not propagated, which slightly flatters the
  intervals and the within-race validation scores.
- Cost: the CV gain is averaged over every lap of the race, so terms that affect few laps (warm-up)
  need a low threshold. Spurious acceptance is limited by the sign and evidence rules.
- Alternative considered: a random-slope mixed model (stint-level slope variation). It is not
  needed for point estimates. Whether real stints vary in slope beyond lap noise is measured by
  the predictive-interval coverage in the validation report. That metric is checked to reach
  ~80 % on correctly specified synthetic races, so a real shortfall suggests stint-level
  variation or a wrong form somewhere (a Phase 3 noise-model question).
