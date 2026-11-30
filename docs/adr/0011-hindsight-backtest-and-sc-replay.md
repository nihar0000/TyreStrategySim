# ADR 0011: A hindsight strategy backtest, scored with modelled and replayed Safety Cars

- **Status:** Accepted (owner decision, 2026-11-27)
- **Date:** 2026-11-27
- **Implements:** PROJECT_SPEC §9 (strategy validation), §12 Phase 4

## Context

The spec asks for each backtest race to be compared with what the top-10 finishers actually did:
regret, pit-window hit rate and stop-count agreement. Two choices decide what those numbers mean.

1. **Which tyre model makes the recommendation?** Phase 2 showed that degradation is
   circuit-specific. A curve learned from the other races beats constant pace at only 5–6 races
   per season under leave-one-race-out (6/20, 5/20, 6/17 for 2024–2026; methodology §2.8), and the 2026 regulation reset forbids borrowing from 2025. A genuine
   pre-race forecast needs Friday practice data (spec stretch goal 2, Phase 6), which isn't
   ingested.
2. **How are Safety Cars treated?** Teams often time a stop to a real Safety Car ("cheap stop").
   Scored only against random Safety Cars, a team that reacted well to a real one looks as if it
   lost time.

## Decision

1. **Hindsight backtest, labelled as such everywhere.** The recommendation uses the race's own
   fitted degradation model. The pit-loss tail and the Safety Car risk already leave the race out.
   The question answered is: *given the tyre behaviour seen that day, was the teams' plan close to
   optimal, and where did the optimiser disagree?* This tests the optimiser and the simulator. It
   does not test whether tyre behaviour can be forecast. The report, the JSON (`"kind"`) and the
   methodology say so.
2. **Regret on common random numbers, two ways.** Each top-10 plan and the recommendation run on
   the same simulated races (ADR 0006). Regret is the mean of the paired difference (real minus
   recommended), with P10/P90.
   - **model:** random Safety Cars from the hazard model, the spec's definition and what the
     optimiser plans against.
   - **replay:** the race's real SC / VSC / red-flag periods in every simulated race
     (`sc_mode="replay"`, `models.safety_car.replay_timeline`). Lap noise, parameters and stop
     costs are the same draws as in model mode; only the timeline changes. The recommendation is
     still the one chosen without knowing the real Safety Cars.
3. **Run with the soft-bias fix on and off** (ADR 0010). A race counts only if both variants ran,
   so the two summaries cover the same races.
4. **Top 10 = classified positions 1–10 from the official results** (Jolpica, `race-facts-3`). A
   real plan that can't be simulated (wet tyres, a compound the model couldn't fit, more than three
   stops, retirement) is listed with its reason, not dropped silently.

## Consequences

- The headline numbers measure agreement with expert decisions under the same information about
  tyres. Low regret with real Safety Cars replayed and high regret with modelled ones points to
  a team plan that exploited Safety Car luck. The opposite (regret rising under replay) means the
  real Safety Cars hurt the team's plan relative to the recommendation: bad luck, not a
  disagreement. A model disagreement is high regret under **both** modes.
- Known biases, reported per race: a real plan with any stint started on a used set is simulated on new
  tyres (it looks slightly better than it was), and a red flag is simulated as a Safety Car without
  its free tyre change.
- Teams optimise position, not time, so positive regret isn't proof of a team error. That caveat
  leads the report.
