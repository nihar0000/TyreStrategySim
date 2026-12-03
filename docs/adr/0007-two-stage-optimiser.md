# ADR 0007: Two-stage strategy search with a per-family screen

- **Status:** Accepted
- **Date:** 2026-11-24
- **Implements:** PROJECT_SPEC §8 (strategy space and optimiser)

## Context

A 57-lap race with three compounds has about 570,000 legal 1- to 3-stop plans (2026 Miami:
571,824; the count depends on the stint caps; most of them
3-stop). Simulating each 10,000 times is far too slow, and most plans are hopeless. The spec asks
for a deterministic screen followed by Monte Carlo on the best K plans (default 50).

A naive top-50 is dominated by one compound sequence: MEDIUM-HARD pitting on lap 18, 19, 20 and so
on. The Monte Carlo stage would then spend its budget on near-copies, and the table would have
nothing to compare.

## Decision

1. **Generate every legal plan as arrays** (`sim/strategy.generate`): for each compound sequence
   using at least two dry compounds, every stint-length combination within [5 laps, the compound's
   cap at that race], built with a meshgrid per sequence (no per-plan Python loop).
2. **Stage 1, expected values.** `sim/engine.expected_times` scores every plan from a stint-cost
   table (mean parameters, no noise, no Safety Car, expected stop cost including the slow-stop
   tail): about 0.2 s for half a million plans. A test proves it equals the Monte Carlo engine with
   fixed parameters and noise and Safety Cars off.
3. **Per-family screen.** Keep the best `n_top_strategies` plans, at most `stage1_max_per_family`
   (3) per compound sequence, and always add the baseline (the most common real plan).
4. **Stage 2, Monte Carlo** with common random numbers (ADR 0006) in three Safety Car modes (fitted
   risk, off, one forced), then one table row per compound sequence (its best plan by mean).
5. **Pit windows from stage 1.** For each row's sequence, the range of pit laps (per stop) whose
   expected time is within `pit_window_tolerance_s` (1 s) of that sequence's best. Windows use all
   plans, not just the screened ones.

## Consequences

- The screen ignores Safety Cars, so a plan that is only good *because* of Safety Car risk could be
  screened out. The per-family cap keeps the closest alternatives of every sequence alive, and the
  "rank with one forced SC" column shows how the order moves.
- Pit windows are deterministic (expected values). Teams read them as "laps 14–22 are all within a
  second", which is the decision they make on the pit wall.
- At some races the best plan sits on a stint cap (window of one lap). That flags the optimiser
  pushing against the edge of the measured tyre data; the report shows it as a one-lap pit
  window, and the caps are listed in the JSON context.
