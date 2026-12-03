# ADR 0006: Every strategy is simulated against the same random draws

- **Status:** Accepted
- **Date:** 2026-11-24
- **Implements:** PROJECT_SPEC §8 (common random numbers), §11 (CRN test)

## Context

The optimiser compares dozens of plans whose expected times often differ by less than a second,
while a single simulated race varies by minutes (a five-lap Safety Car adds two to three minutes for
everyone). With independent random draws per plan, plan A could look better than plan B simply
because its simulations happened to get fewer Safety Cars. Separating a one-second difference from
that noise would take millions of simulations.

## Decision

1. **Common random numbers (CRN).** `sim/engine.draw_race` draws every random input of a batch
   once: the bootstrap parameter draw, the lap noise, the Safety Car timeline, and the cost of the
   1st, 2nd and 3rd stop. `simulate` applies the same draws to every plan, so simulated race *i* is
   the same race for all of them.
2. **Separate seeded streams.** Each component has its own stream spawned from
   `SeedSequence([seed, season, round])`. Switching the Safety Car mode changes only the timeline,
   and stop costs are always drawn for three stops, so a plan's results never depend on which other
   plans are run beside it. The seed is recorded in every output.
3. **Paired statistics.** Head-to-head numbers ("P(beats baseline)", the gap to the best plan with
   its P10..P90) are computed race by race on the shared draws.

## Consequences

- Plan comparisons are far less noisy than independent runs: lap noise and the car's pace hit
  every plan identically and cancel exactly in every difference.
- Tests: a plan gives identical totals whether it runs alone or with others, in any order
  (`tests/property/test_sim_properties.py`); changing the Safety Car mode leaves every other draw
  unchanged (`tests/unit/test_engine.py`).
- The absolute spread of one plan (P10/P50/P90) is still an honest race-time distribution; it is
  just not the right number for choosing between plans, which is why the table also shows the
  paired gap.
