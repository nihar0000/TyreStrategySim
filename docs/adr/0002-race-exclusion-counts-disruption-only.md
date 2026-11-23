# ADR 0002: Race exclusion counts disruption only; rain needs 3+ minutes

- **Status:** Accepted (decided by the project owner)
- **Date:** 2026-11-22
- **Changes:** PROJECT_SPEC §5 lap-cleaning rules 6 and 8

## Context

The spec says: exclude a race from fitting if cleaning removes more than about 50 % of its laps
(rule 8), and exclude any session that is not fully dry (rule 6).

Running the corrected cleaning (real gaps from OpenF1 `/intervals`, official race-control
windows) on the full 2024 season showed two problems.

1. **Traffic alone pushed dry races over 50 %.** Under the spec's rule (any flagged lap counts)
   and its 1.5 s traffic threshold, dry races with plenty of usable laps were excluded:
   - When the decision was made, an earlier, uncommitted version of the cleaning (before the race
     leader's 0.0 gap was handled and before the outlier rule became leave-one-out and slow-only)
     excluded more dry races, including Monaco, Spa and Las Vegas. Those counts are not quoted
     here because no committed code reproduces them.
   - *Measured with the final code*: 4 dry races cross 50 %: Saudi Arabia 52.5 %,
     China 55.4 %, Miami 58.2 % and Qatar 57.4 %, mainly from traffic, each with 400–465 clean
     free-air laps.

   Because degradation is modelled per circuit, excluding them leaves those circuits with no 2024
   model at all.
2. **One weather blip excluded a dry race.** The 2024 Spanish GP had a single `rainfall = 1`
   sample (1 of the 90 weather samples taken during the race, track at 38.7 °C) and nobody fitted
   intermediates. Under "any rain means not dry" it was excluded.

## Decision

1. **Only disruption counts towards exclusion.** A race is excluded when more than
   `max_lap_removal_fraction` (0.5) of its laps carry a *disruption* flag: `flag_track_status`
   (SC, VSC, red flag, yellows, restart lap), `flag_missing_data` or `flag_non_dry`. Traffic,
   in/out-lap, lap-1, deleted and outlier laps are still removed one by one, but they don't count.
   (`DISRUPTION_FLAGS` in `src/tyresim/data/schemas.py`.)
2. **A race is wet** if anyone used intermediate or wet tyres, **or** rainfall appears in at least
   `rain_min_samples` (3) one-minute weather samples during the race.

## Why

- Exclusion exists to drop races whose remaining laps can't be trusted: Safety Car chaos, broken
  data, changing weather. A processional race is the opposite. Its traffic laps are removed, and
  what remains is exactly the free-air pace the model wants. The spec's goal ("races with too few
  clean laps give unreliable fits") is better served by counting disruption than by counting
  traffic.
- Three minutes of rain is a deliberately low bar. Every real wet race in 2024 (Canada, Britain,
  São Paulo) also had wet tyres in use, so it is caught either way; the bar only filters isolated
  sensor blips.

## Consequences

- 2024 full season (final code): 21 of 24 races kept; the 3 excluded are exactly the wet races.
  The old rules would keep 16 (Saudi Arabia, China, Miami, Qatar and Spain also excluded).
- Some kept races have a high share of removed laps (up to 58 % at Miami). Phase 2 should check
  per-circuit clean-lap counts and data coverage per compound, and report thin coverage instead of
  relying on this rule.
- The cleaning report shows both `total_removed_pct` and `disruption_pct`, so either view can be
  audited.
- Both thresholds are configurable (`max_lap_removal_fraction`, `rain_min_samples`).
