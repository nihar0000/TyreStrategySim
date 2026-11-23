# ADR 0001: Use OpenF1 (with a Jolpica schedule) instead of FastF1

- **Status:** Accepted
- **Date:** 2026-11-22
- **Supersedes:** the spec's FastF1 data source (PROJECT_SPEC §5)

## Context

The spec names FastF1 ≥ 3.9 as the data source. Since October 2026, F1's timing APIs (which FastF1
reads) require an F1TV Access subscription. The project owner does not have one and it is outside
the project's budget. CI and the public app must never call any F1 API anyway, so only the offline
ingest job needs a source.

The pipeline needs, for every dry race from 2023 onwards:

1. lap times per driver, with the in-lap and out-lap of each stop;
2. the tyre compound of every stint;
3. Safety Car, VSC, red-flag and yellow-flag periods;
4. the gap to the car ahead, to remove laps spent in dirty air;
5. whether it rained;
6. pit-lane time per stop.

An earlier attempt used a Kaggle dataset plus f1db; neither has per-stint compounds, so it was dropped.

## Decision

Use **OpenF1** (`api.openf1.org`, free and unauthenticated for historical data from 2023) for all
per-race data: `laps`, `stints`, `pit`, `intervals`, `race_control` and `weather`. Use **Jolpica**
(`api.jolpi.ca`, the Ergast successor) only for the season schedule (round numbers, names, dates).

FastF1 stays an optional extra (`uv sync --extra fastf1`) in case F1TV access becomes available.

## Why

- OpenF1 covers all six needs above, keyed by one identifier (`driver_number`), from one source.
- An earlier version took pit stops from Jolpica, keyed by driver *name*, and joined them to OpenF1
  laps keyed by *number*. A failed name lookup silently left pit laps marked clean. One key removes
  that whole class of bug.
- The data was checked rather than assumed (2024 Bahrain, Saudi Arabia, São Paulo):
  - OpenF1 `/pit` stop counts matched Jolpica exactly: 43, 19 and 35 stops.
  - `race_control` contains explicit `SAFETY CAR DEPLOYED` / `TRACK CLEAR` messages, so the
    guessed Safety Car rule (which missed any SC of 3 or more laps) could be replaced.
  - `intervals` gives the real gap to the car ahead, so the old traffic rule, which compared lap
    times and flagged 90 % of laps on its own (95.9 % of laps were removed overall on 2024
    Bahrain), could be replaced.

## Consequences

**Good**
- No credentials anywhere; anyone can re-run the ingest.
- Cleaning rules are based on official race-control messages and measured gaps, not guesses.

**Costs and risks**
- **Unofficial data.** OpenF1 is community-run. Its data can have gaps (some laps have no time) and
  its format can change. Mitigation: strict pandera schemas fail a round loudly, the manifest
  records what was ingested, and unknown compound labels stop ingest instead of being guessed.
- **Coverage starts in 2023.** Earlier seasons are rejected by config validation. This fits the
  spec, which uses 2023 onwards and never pools across the 2026 regulation reset.
- **No published rate limit.** Ingest waits 2 s between requests (verified to avoid HTTP 429) and
  retries with backoff, honouring `Retry-After`. A full season takes about 5 minutes.
- **Approximate lap start times.** OpenF1 calls `laps.date_start` approximate, so placing laps in
  time against race-control and interval data can be off by a fraction of a second.
- **Compound labels are event-relative** (SOFT/MEDIUM/HARD), not Pirelli C-numbers. A per-event
  mapping is needed in Phase 2.
- The spec's FastF1-specific items (`TrackStatus` codes, `PitInTime`/`PitOutTime`, FastF1 cache)
  do not apply; their OpenF1 equivalents are listed in `docs/data_dictionary.md`.
