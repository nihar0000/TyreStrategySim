# ADR 0005: Seasons are separate; compounds are compared by Pirelli C-number

- **Status:** Accepted (C-number source chosen by the project owner)
- **Date:** 2026-11-23
- **Implements:** PROJECT_SPEC §3 (compounds, regulation resets), §7.1 (pooling)

## Context

- OpenF1 labels tyres only as SOFT/MEDIUM/HARD. Each race uses three of Pirelli's compounds, so
  "SOFT" means the C3 at one race and the C5 at another. Degradation is a property of the rubber,
  so any comparison across races must use the C-number.
- No API this project uses provides the C-numbers.
- 2026 brought new cars, power units and narrower tyres. The spec forbids pooling 2026
  degradation data with 2022–2025.
- The spec says to save artifacts "per season × circuit × compound".

## Decision

1. **C-numbers come from a hand-curated file**, `configs/compound_nominations.yaml`, built from
   Pirelli's own pre-race press releases. Every race entry carries its source URL. The loader
   enforces C1–C6 and HARD < MEDIUM < SOFT and rejects duplicate keys; the race name is checked
   against the ingested data when the race is fitted. A race missing from the file still fits.
   It is flagged `c_number_unknown` and left out of pooling and the transfer baselines. It is
   compared with the previous race by label only if that race also lacks C-numbers.
2. **Seasons are never pooled together.** `pool_season` refuses fits from more than one season.
   Each season's artifacts live under `artifacts/deg/{season}/`.
3. **Pooling is by C-number within a season** (empirical Bayes, methodology §2.5).
4. **One artifact per season × race holds all of that race's compounds**, plus a
   `season_pooled` artifact. The compounds share γ and are fitted jointly, so their bootstrap
   draws are correlated. Splitting them into one file per compound would lose that correlation,
   and the simulator needs it: a draw with a high γ goes with a different β than a draw with a
   low γ. The C-number of each compound is stored in the artifact, so it can still be read "per
   compound".

## Consequences

- Adding a season means curating its nominations (about 24 entries, a few press releases).
- If Pirelli's announcement and the tyres actually used ever disagreed, the file would be wrong
  for that race. Each entry's source makes that checkable.
- The physics check "softer degrades faster" compares C-numbers only when every fitted compound
  at the race has one, and otherwise compares labels. It never mixes the two scales.
