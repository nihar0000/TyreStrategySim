# ADR 0012: Reactive Safety Car policies, evaluated as policies

- **Status:** Accepted (plan approved by the owner, 2026-12-02; noise filter chosen by the owner
  after the PR review, 2026-12-02)
- **Date:** 2026-12-02
- **Implements:** PROJECT_SPEC §4 stretch item 1 ("pit if an SC appears between laps 18 and 30;
  evaluate them as policies, not as fixed plans"), §12 Phase 6

## Context

The optimiser ranks fixed plans: "M-18-H" stops on lap 18 whatever happens. A real pit wall
reacts. If a Safety Car (SC) comes out on lap 15, the car pits now, because a stop while the field
is neutralised costs less. Under an SC it is about 40 % of a green stop. That share is an
**assumed** config value (`sc_pit_loss_multiplier`): summed lap times can't measure it (methodology
§3.3). Under a VSC it is 77–84 % in 2026, estimated per season from the data.

Whether reacting pays depends on *when* the Safety Car comes:
- too early, and the next stint becomes longer than the tyre can manage;
- too late, and the planned stop is already under the Safety Car.

So a rule has to be judged over many races, most of which have no Safety Car in the window at all.

Four questions decide what the numbers mean:

1. What may a rule do?
2. How can it be evaluated without leaving the vectorised engine (budget: 3 s)?
3. How do we stop a rule chosen from hundreds of windows from flattering itself?
4. When is a gain real rather than simulation noise?

## Decision

1. **A policy is a fixed plan plus "box on the first SC (or SC/VSC) between laps a and b".**
   - The trigger is the first *usable* deployment that *starts* inside the window (the first lap
     of a neutralisation; one already running when the window opens doesn't count).
   - Usable means the moved plan still obeys every rule: the minimum stint, the compound caps,
     and not already stopping on that lap. A deployment on an unusable lap is ignored, and the
     rule keeps watching for a later one.
   - It moves the plan's next stop to that lap. The in-lap is neutralised, so the engine charges
     the cheap stop through its existing SC/VSC pit-loss multiplier.
   - At most one reaction per race. Compounds and later stops don't change.
2. **Evaluate through the plans a policy can become.**
   - Within one base plan, a policy can only produce the base itself or the base with its next
     stop moved to some lap t: at most one variant per lap where the move is legal. That is from
     none to 54 moved variants in the 2026 reports (median 14).
   - All variants are simulated with `simulate()` on the usual common random numbers (ADR 0006).
     Each simulated race then picks the variant its own Safety Car timeline leads to.
   - Every window is scored from those same times. For a start lap a, sort the races by their
     first usable trigger and take a cumulative sum of (variant − base). That gives every end lap
     b at once: hundreds of windows per plan (up to about 3,000).
   - The engine is unchanged. The policy step for 5 plans × 10,000 races × 70 laps takes about
     0.7 s on the owner's laptop (synthetic race, optimiser not included).
3. **Choose on one set of draws, report on another.**
   - The window and the trigger kinds (SC only, or SC/VSC) are chosen on the draws of `seed`.
   - The chosen policy and its fixed plan are simulated again on independent draws (`seed + 1`),
     and every reported number comes from those. This is the same remedy the backtest uses
     against the winner's curse (ADR 0011).
4. **A minimum gain, error bars and a "confirmed" label** (owner's choice after the PR review).
   - On the selection draws, the best of hundreds of windows always looks a little faster than
     never reacting, just by chance. So a rule is kept only if it saves at least
     `sim_policy_min_gain_s` (0.1 s) per race on average there. Otherwise the plan gets "no
     reaction", with the reason stated:
     - the plan itself breaks the stint rules;
     - no earlier stop keeps the stints legal;
     - no Safety Car fell where it could react;
     - no window saved enough.
   - Every saving is reported with its paired standard error on the scoring draws.
   - A rule is **confirmed** when that saving exceeds `sim_policy_confirm_z` (2) standard errors.
   - The verdict line names a plan-plus-rule as faster than the fastest fixed plan only when it is
     confirmed and faster by more than 2 paired standard errors.
5. **Which plans:** the optimiser's best `sim_policy_base_plans` (default 5) rows, one per compound
   sequence, plus the real baseline. Delivered as `tyresim policy` (reports in
   `reports/policy/<season>/`) and a section on the app's Strategy page.

## Consequences

- The answer comes in the tool's usual terms:
  - average saving vs the fixed plan, ± its standard error, and whether it is confirmed;
  - how often the rule fires, and the saving when it does;
  - P(faster / slower), and the margin vs the fastest fixed plan ± its standard error;
  - P10/P50/P90 and CVaR-90.
- On the 2026 reports (`reports/policy/2026/`, 14 races):
  - **The fastest fixed plan keeps a rule at 8 races, all 8 confirmed.** The average saving is
    small, because most races have no Safety Car in the window: the median is 0.15 s over all 14
    races (0.37 s over the 8 with a rule), at most 1.20 ± 0.11 s (China). When the rule fires it
    saves 1.7–4.9 s.
  - At the other 6 races the report says why there is no rule. At three (Australia, Miami,
    Monaco) the final soft stint is already at the soft's cap, so the plan can't stop earlier. At
    the other three no window saved 0.1 s; at the US GP the minimum gain removed a 0.01 s
    "rule" that was noise.
  - **At 7 races, a different plan with a rule is faster than the fastest fixed plan,** by
    0.18–0.90 s, each by about 3 or more paired standard errors (from 2.97 at Miami to 15 at the
    US GP; the standard errors are 0.04–0.07 s). Some plans leave room to
    react (Australia: S-26-H with a rule beats the fixed H-32-S by 0.90 ± 0.07 s).
- A rule never wins when Safety Cars are off, by construction (tested).
- **Limits (documented in the report, the methodology and the model card):**
  - time only, single car: in a real race most of the field pits under the Safety Car too (queues,
    double-stacking, lost places), so the savings are likely optimistic;
  - the SC stop cost is assumed, and the savings scale with it;
  - no extra stop under a Safety Car;
  - at most one reaction per race: once the rule has fired, later Safety Cars are ignored;
  - only the first lap of a Safety Car triggers. If pitting isn't allowed on that lap (the current
    stint is still under the minimum, or the next stint would exceed its compound's cap), the rule
    doesn't pit on a later lap of the same Safety Car, even though that lap is still cheap. This
    is conservative;
  - no undercut or overcut.

## Alternatives considered

- **Simulate the policy lap by lap with per-race plans.** This is the most general option, but it
  needs a new, slower engine path (a Python loop over laps or a per-race design matrix). The
  variant approach gives identical answers for this rule family (tested against a lap-by-lap brute
  force) and reuses the tested engine.
- **Add the window to the strategy generator as extra plan dimensions.** This multiplies the
  search space by hundreds of windows per plan. Scoring windows from shared variant times costs
  almost nothing extra.
- **Report the window's score on the draws that chose it.** That is optimistic by construction. It
  is kept only as `selection_delta_s` in the JSON, for transparency.
- **Error bars only, or a statistical test instead of a minimum gain** (the other options offered
  to the owner). Error bars alone would leave noise-level rules in the table. A pure z-test on the
  selection draws would keep tiny but "significant" rules (a few hundredths of a second over
  10,000 races) that are not worth a pit-wall call.
