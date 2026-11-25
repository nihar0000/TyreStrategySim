# ADR 0008: Safety Car risk pools a venue's history across seasons

- **Status:** Accepted (owner decision, 2026-11-24)
- **Date:** 2026-11-24
- **Implements:** PROJECT_SPEC §7.3 (SC/VSC hazard with circuit shrinkage)

## Context

- The spec asks for a per-lap Safety Car hazard with a lap-1 bump, the circuit rate shrunk towards
  the season rate with a Beta-Binomial prior.
- Within one season each circuit hosts one race, so a "circuit rate" has a single observation.
  Worse, using the race's own Safety Cars to set its own risk is hindsight: a recommendation would
  peek at that race's luck. Leaving the race out leaves nothing at the circuit, and every race
  would get the season average (Monza as risky as Singapore).
- Safety Car risk comes from the track layout (walls, run-off, where a stopped car can be
  recovered), not from car or tyre rules. Season separation (ADR 0005) exists because car and tyre
  *performance* reset in 2026, not track layouts.
- The kinds of neutralisation do change with the regime: 2026 race control used the VSC far more
  often (24 VSCs against 7 in 2024).
- Race names can't identify a track across seasons: the 2026 "Spanish Grand Prix" was at Madrid
  while Barcelona hosted the "Barcelona Grand Prix", and the "Bahrain Grand Prix in Malaysia" was at
  Sepang. No API we use gives a venue id.

## Decision

1. **A hand-curated venue key**, `configs/circuits.yaml` (season → round → race name, venue slug,
   source URL where the name doesn't make the venue obvious), validated like the compound
   nominations. It replaces the file's earlier, unused pit-lane priors.
2. **Per-season base rates per kind** (SC, VSC) on laps 2+: deployments / green exposure laps over
   the target's season.
3. **A venue relative risk pooled across seasons**: RR = (s + O) / (s + E), with O the deployments
   at this venue in its other races, E what each of those races' season rates predicted, and
   s = `sc_venue_prior_events` (2). This is the Gamma–Poisson form of the Beta-Binomial shrinkage
   the spec names; at per-lap rates of about 1 % the two coincide. The risk is rate × RR.
4. **Lap 1 and durations pooled over every dry race**; lap-time factors per season.
5. **The target race is always left out** of every count.
6. `sc_prior_alpha` / `sc_prior_beta` (an unused, non-data-derived 20 % prior) are removed.

## Consequences

- Venues with a long, quiet record (Monza, Marina Bay in 2024–2025) get a lower risk, busy ones a
  higher one (2026 Las Vegas RR ≈ 1.25); new venues (Madrid, Sepang) get the season rate.
- History is at most two other races per venue (2023 isn't ingested), so the shrinkage keeps the
  estimates close to the season rate; ingesting 2023 would strengthen it.
- Leave-one-out uses later seasons too (a 2024 race borrows 2025 and 2026 history at its venue).
  Safety Car deployments are independent random events across races, so this doesn't leak the
  target race's own outcome. Phase 4 can switch to strictly earlier races if needed.
