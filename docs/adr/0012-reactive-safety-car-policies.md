# ADR 0012: Reactive Safety Car policies, evaluated as policies

- **Status:** Accepted (plan approved by the owner, 2026-12-03)
- **Date:** 2026-12-03
- **Implements:** PROJECT_SPEC §4 stretch item 1 ("pit if an SC appears between laps 18 and 30;
  evaluate them as policies, not as fixed plans"), §12 Phase 6

## Context

The optimiser ranks fixed plans: "M-18-H" stops on lap 18 whatever happens. A real pit wall
reacts. If a Safety Car (SC) comes out on lap 15, the car pits now, because a stop while the field
is neutralised costs about 40 % of a green stop (the SC pit-loss share in config) or 77–84 % under a
VSC in 2026 (the share is estimated per season: medians 0.57–0.82 over 2024–2026). Whether reacting pays depends on *when* the Safety Car
comes. If it comes too early, the next stint becomes longer than the tyre can manage. If it comes
too late, there is nothing left to gain. So a rule has to be judged over many races, most of which
have no Safety Car in the window at all.

Three questions decide what the numbers mean:

1. What may a rule do?
2. How can it be evaluated without leaving the vectorised engine (budget: 3 s)?
3. How do we stop a rule chosen from ~1,000 windows from flattering itself?

## Decision

1. **A policy is a fixed plan plus "box on the first SC (or SC/VSC) between laps a and b".** The
   first deployment (the first lap of a neutralisation) in the window that is *usable* moves the
   plan's next stop to that lap. Usable means the moved plan still obeys every rule: the minimum
   stint, the compound caps, and not already stopping on that lap. The in-lap is neutralised, so
   the engine charges the cheap stop through its existing SC/VSC pit-loss multiplier. There is
   one reaction per race, and compounds and later stops don't change. A deployment on an unusable
   lap is ignored and the rule keeps watching.
2. **Evaluate through the plans a policy can become.** Within one base plan, a policy can only
   produce the base itself or the base with its next stop moved to some lap t: at most one
   variant per lap, usually 5–20. All variants are simulated once with `simulate()` on the usual
   common random numbers (ADR 0006). Each simulated race then picks the variant its own Safety
   Car timeline leads to. Every window is scored from those same times: for a start lap a, sort
   the races by their first usable trigger and take a cumulative sum of (variant − base), which
   gives every end lap b at once. The engine is unchanged, and 5 plans × 10,000 races × 70 laps
   take about 0.7 s.
3. **Choose on one set of draws, report on another.** The window and the trigger kinds (SC only,
   or SC/VSC) are chosen on the draws of `seed`. The chosen policy and its fixed plan are then
   simulated again on independent draws (`seed + 1`), and every reported number comes from
   those. This is the same remedy as the backtest's winner's curse (ADR 0011). "No reaction"
   stays an option: a window is kept only if it beats the fixed plan on the selection draws.
4. **Which plans:** the optimiser's best `sim_policy_base_plans` (default 5) rows, one per compound
   sequence, plus the real baseline. Delivered as `tyresim policy` (reports in
   `reports/policy/<season>/`) and a section on the app's Strategy page.

## Consequences

- The answer comes in the tool's usual terms: average saving vs the fixed plan, how often the rule
  fires, the saving when it does, P(faster / slower), P10/P50/P90 and CVaR-90.
- On the 2026 reports (`reports/policy/2026/`, 14 races), a rule is kept for the fastest fixed
  plan at 9 races, and 7 of those save at least 0.2 s on average. The average saving is small,
  because most races have no Safety Car in the window: the median is 0.15 s over all 14 races
  (0.36 s over the 9 with a rule), and the maximum is 1.20 s (China). When the rule fires it saves
  0.4–4.9 s, and at least 1.6 s at 8 of the 9 races. At 7 races the fastest plan *once rules are allowed* is a different plan, by 0.18–0.90 s,
  because some plans leave room to react (2026 Australia: S-26-H with a rule beats the fixed H-32-S
  by 0.9 s). These are small margins, inside the run-to-run spread of the plans they compare.
- A rule never wins when Safety Cars are off, by construction (tested).
- **Limits (documented in the report, the methodology and the model card):**
  - time only, single car: in a real race most of the field pits under the Safety Car too (queues,
    double-stacking, lost places), so the savings are an upper bound;
  - no extra stop under a Safety Car;
  - no reaction to a second Safety Car;
  - only the first lap of a Safety Car triggers: if pitting isn't allowed on that lap (the stint is
    still under the minimum), the rule doesn't pit on a later lap of the same Safety Car, even
    though that lap is still cheap. This is conservative;
  - no undercut or overcut.

## Alternatives considered

- **Simulate the policy lap by lap with per-race plans.** This is the most general option, but it
  needs a new, slower engine path (a Python loop over laps or a per-race design matrix). The
  variant approach gives identical answers for this rule family and reuses the tested engine.
- **Add the window to the strategy generator as extra plan dimensions.** This multiplies the
  search space by about 1,000 windows per plan. Scoring windows from shared variant times costs
  almost nothing extra.
- **Report the window's score on the draws that chose it.** That is optimistic by construction. It
  is kept only as `selection_delta_s` in the JSON, for transparency.
