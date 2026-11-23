# ADR 0004: Driver/car effects are fixed effects

- **Status:** Accepted
- **Date:** 2026-11-23
- **Implements:** PROJECT_SPEC §7.1 (`b_d`: "random or fixed effect; pick one and justify it")

## Context

Cars differ in pace by a second or more. The model needs a per-driver level `b_d`, so that "car
44 is 0.6 s faster than car 2" isn't mistaken for degradation or for the fuel effect. There are
two standard choices:

- **Fixed effects:** one dummy column per driver (minus a reference), estimated freely.
- **Random effects:** drivers drawn from a normal distribution whose spread is estimated
  (statsmodels `MixedLM`). Estimates of drivers with few laps are pulled towards the field mean.

## Decision

Use **fixed effects**, estimated inside the same Huber regression as everything else.

Plain-language why:

1. **We don't care about the driver numbers themselves.** `b_d` is a nuisance: it has to be in the
   model so γ and β are right, but the strategy simulator models one car and never uses another
   driver's level. Shrinking driver levels (the main benefit of random effects) doesn't improve
   γ or β here.
2. **Every driver has plenty of laps.** A dry race gives each driver tens of clean laps, so the
   free estimates are already precise. Shrinkage matters when groups are small, and these aren't.
3. **Robustness and simplicity.** `HuberRegressor` gives outlier-robust fixed effects in one fit.
   A robust mixed model would need a different library and is harder to bootstrap reliably
   200 times per race.
4. **No correlation assumption.** Random effects assume driver levels are independent of the
   other regressors. Here they aren't: faster cars tend to run different strategies and stint
   lengths. Fixed effects stay unbiased when that correlation exists.

## Consequences

- One column per driver, about 20 per race. This is cheap.
- In the anchored validation a held-out stint's level comes from its own first laps, so the
  driver term doesn't affect the scores.
- If later work needs driver-specific degradation (driver × tyre-age interactions), random slopes
  become attractive again (PROJECT_SPEC stretch goal 4: Bayesian hierarchical model).
