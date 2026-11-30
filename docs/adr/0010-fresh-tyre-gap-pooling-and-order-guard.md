# ADR 0010: Pool fresh-tyre gaps by C-number pair and keep softer tyres faster when new

- **Status:** Implemented, then turned off by default after the backtest (owner decision,
  2026-11-27)
- **Date:** 2026-11-27
- **Implements:** PROJECT_SPEC §7.1 (partial pooling), §13 rule 7 (physics sanity); fixes the
  Phase 3 "soft bias" known issue

## Context

The degradation model gives each compound a **fresh-tyre offset**: how much faster or slower a new
set of that compound is than a new set of the race's hardest fitted compound (ADR 0003). The
optimiser trades these offsets against the slopes, so a soft-heavy plan wins whenever the soft looks
fast when new and slow to wear.

Phase 3 found that where the soft was fitted, the optimiser preferred soft-heavy plans that teams
didn't run (2025 Bahrain +31 s against the real plan, 2026 Barcelona +45 s). Reading the saved
artifacts (2026-11-27) showed why. The per-race offsets are often in the **wrong physical order**:
the bootstrap median shows a softer compound more than 0.05 s/lap slower than a harder one when
both are new.

| Season | Races with an inverted fresh-tyre order |
|---|---|
| 2024 | 6 of 20 |
| 2025 | 7 of 20 |
| 2026 | 10 of 17 |

Examples (bootstrap medians): 2025 Bahrain, fresh MEDIUM +0.34 s vs HARD (the point estimate in
methodology §6.2 is +0.42 s); 2026 Barcelona, fresh SOFT +0.41 s vs HARD.
Physically a softer rubber has more grip when new. A race's fit says otherwise when the softer
tyre ran few laps, ran in traffic, or was managed (teams nursing a tyre to reach a target lap). The
offset is the least-identified number in the model: it rests on the few laps where two compounds
were both fresh.

## Decision

Two steps, both in `sim/race.adjust_offsets`, applied when a RaceModel is built. Config switches
`sim_pool_offsets` and `sim_offset_order_guard` exist so the backtest can compare with and without
the fix.

1. **Pool the gaps (empirical Bayes, as for the slopes).** For each pair of neighbouring fitted
   compounds, the gap (softer minus harder) is pooled across the season's races **by C-number
   pair** (e.g. C3 → C4), with the same maths as slope pooling (`models.pooling._pool`):
   DerSimonian–Laird τ², `w = τ² / (τ² + se²)`. A precise race keeps its own gap, and a noisy one
   moves towards the season's typical gap between those two rubbers. Seasons are never pooled
   together (ADR 0005). The pooled gaps are saved in the season artifact (`SeasonDeg.gaps`,
   artifact version `deg-season-2`; older season artifacts are refused with a refit message).
   **Exception: an inverted season average.** If the season's typical gap for a pair is itself
   backwards (softer slower when new: 2026 C3 → C4 averages +0.108 s/lap over 9 races, 2025
   C1 → C2 +0.116 s/lap over 3; the season-gap table in `reports/<season>/index.md`), it isn't
   used as a target. Pooling towards it would push correctly ordered
   races into the wrong order. Those races keep their own gap, the guard below still applies, and
   the race is flagged `season_gap_inverted:C3->C4` (owner decision after QA, 2026-11-27).
2. **Order guard.** In every bootstrap draw, a softer compound may not be slower than a harder one
   when fresh. A draw that breaks this is replaced by its least-squares projection onto
   `0 ≥ o_medium ≥ o_soft`. The hardest compound is the fixed reference, violating neighbours are
   averaged, and nothing may be slower than the reference. Holding the reference fixed matters. An
   earlier version moved it too and shifted everything back, which widened an already-correct soft
   advantage by 0.05–0.10 s/lap at real races, favouring the soft (QA, 2026-11-27). The guard
   covers only the compounds the optimiser searches, so a compound left out (no stint cap) can't
   move the others. The share of draws the guard changed is reported per compound. A race is
   flagged `offset_order_guard:<compound>:<share>` when the share exceeds
   `sim_offset_guard_flag_share` (0.5).

Only the offsets change. Slopes keep their own pooling (ADR 0005), and the 2026 finding that softer
compounds don't always degrade faster (methodology §2.8) is untouched. The guard constrains fresh
pace, not wear.

## Alternatives considered

- **Order guard only.** Simplest, but a gap that is already in the right order and merely noisy
  (a soft 1.2 s faster when new) passes untouched and still drives the optimiser.
- **Pooling only, flag the rest.** Lets the data decide, but a race with a precise, inverted gap
  keeps it, and the optimiser would still plan around a soft that is slower when new.
- **Constrain the regression itself.** Fitting with the order as a constraint would change the
  degradation model and its validation (ADR 0003). Applying the fix at simulation time keeps the
  fitted model, its reports and its held-out numbers unchanged, and makes the fix switchable.

## Why the gaps are so noisy

QA found the root cause: the fresh-tyre offset is an extrapolation to age 0, and across bootstrap
draws it is strongly anti-correlated with the slope (negatively correlated in most race × compound fits, often strongly). A
compound fitted to wear a little faster gets a slightly faster "new" pace, and vice versa. Pooling
the gap at a reference age (about 10 laps, where the two are uncorrelated) was considered. It
doesn't by itself enforce the fresh-tyre order, because at 10 laps a softer tyre can legitimately
be slower after wearing more, so it was set aside (owner decision).

## Consequences

- The optimiser's inputs now encode a physical prior. The flags and the "Fresh-tyre offsets" line
  in every strategy report show where the data disagreed, so the prior never hides that.
- The fix is judged by the Phase 4 backtest (`tyresim backtest`, both variants). The result is
  reported whichever way it goes.
- A race whose compounds have no C-number (missing from the nominations file) keeps its own gaps;
  the guard still applies.

## Result (Phase 4 backtest, 2026-11-27)

Both variants were backtested on every usable dry race of 2024–2026
(`reports/backtest/<season>/backtest.json`, ADR 0011):

| Season | Timing hit, fix on / off | Sequence agrees, on / off | Median top-10 regret, on / off (model; replay) |
|---|---|---|---|
| 2024 (18 races) | 58/147 (39 %) / 64/144 (44 %) | 1/16 / 2/16 | 3.2 / 3.0 s; 3.6 / 3.9 s |
| 2025 (20 races) | 70/169 (41 %) / 79/163 (48 %) | 2/17 / 2/17 | 3.1 / 3.1 s; 2.4 / 3.1 s |
| 2026 (14 races) | 35/78 (45 %) / 40/74 (54 %) | 4/12 / 4/12 | 10.3 / 8.9 s; 9.6 / 8.7 s |

The comparable evidence is agreement with the teams. Each variant's regret is scored in its own
tyre model, so regret is shown for completeness but isn't a like-for-like comparison (with the
fix on, replay regret is even lower in 2024 and 2025). With the fix on, drivers stopped inside the
model's window less often in every season, and sequence agreement was no better. At 2026 Barcelona the
soft fitted +0.41 s/lap and the medium −0.31 s/lap against the hard when new (fresh-tyre pace,
seconds per lap). The medium-vs-hard gap was pooled (weight 0.26) and the guard changed 61 % of the
medium draws and 60 % of the soft draws (the fix-on table in `reports/2026/index.md`), pulling both
towards the hard's pace. That takes away the medium's advantage as well as the soft's deficit.
The soft preference that remains comes from the slopes, not the offsets.

**Decision:** `sim_pool_offsets` and `sim_offset_order_guard` default to `false`. The code, tests
and switches stay, so the comparison can be re-run as more data comes in. The backtest keeps
reporting both variants.
