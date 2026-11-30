# Data dictionary

Every column name, dtype and value set below was checked against real API responses
(2024 Bahrain, Saudi Arabia and São Paulo races, fetched 2026-11-22) and against the pandera
schemas in `src/tyresim/data/schemas.py`. To re-check a race yourself:

```bash
uv run tyresim inspect --season 2024 --round 1   # writes reports/inspect/2024-r01.md (network)
```

> **Disclaimer.** Data comes from the community-run [OpenF1](https://openf1.org) and
> [Jolpica F1](https://api.jolpi.ca) APIs. It is unofficial and used for non-commercial
> purposes only. This project is not affiliated with Formula 1, the FIA, Pirelli or any team.

## 1. Sources

| Source | Auth | Coverage | Used for |
|---|---|---|---|
| Jolpica F1 (`api.jolpi.ca/ergast/f1`) | none | 1950+ | Race schedule (`round`, `raceName`, `date`, the local race date; paginated with `limit`/`offset` until `MRData.total`) and the official classification per race (`{season}/{round}/results.json`, the `results` table). |
| OpenF1 (`api.openf1.org/v1`) | none for historical data | 2023+ | Everything else, per race session, keyed by `driver_number`. |

OpenF1 endpoints used (one request each per race, `session_key=<key>`):

| Endpoint | Raw table | What it gives | Rows per race (observed) |
|---|---|---|---|
| `sessions?year=Y&session_name=Race` | (none) | `session_key` and UTC `date_start` for each race; fetched once per season | 24 for 2024 |
| `laps` | `laps` | lap time, approximate lap start time, pit-out flag, sector times | 900–1,140 |
| `stints` | `stints` | compound per stint, first/last lap, tyre age at stint start | 39–63 |
| `pit` | `pits` | in-lap of each stop, pit-lane duration | 19–43 |
| `intervals` | `intervals` | gap to the car ahead, about every 4 s | 21,000–30,000 |
| `race_control` | `race_control` | Safety Car, VSC, flags, deleted lap times, other notices | 68–111 |
| `weather` | `weather` | rainfall, temperatures, every minute | 146–201 |

**Matching a Jolpica race to an OpenF1 session.** OpenF1 dates are UTC; Jolpica dates are local.
For night races they differ by a day (Las Vegas 2024: Jolpica 2024-11-23, OpenF1 2024-11-24 06:00 UTC),
so sessions are matched within `session_date_tolerance_days` (default 1).

**Cross-check.** OpenF1 `/pit` stop counts equal Jolpica pit-stop counts on all three checked races
(43, 19 and 35 stops). In every case the `/pit` lap is the in-lap: lap + 1 is always an OpenF1
`is_pit_out_lap`, and the `/pit` lap equals the stint's `lap_end`.

**But not at every race** (checked 2026-11-24 over all 68 races). The laps feed's
`is_pit_out_lap` is consistently right; the other two sources are not:
- the stint table puts the boundary a lap early at some races: the new stint "starts" on the in-lap
  (2024 Australia, 2024 Monaco, 2026 Australia, 2026 Canada, ...: 11 races with < 80 % of `/pit` laps
  followed by a stint starting on the next lap), and is ~6 laps off at 2025 Miami;
- one set appears as several 1-lap stints when cars are sent through the pit lane under a Safety
  Car (2024 Qatar, 2025 Canada); `/pit` then also lists those drive-throughs;
- `/pit` can miss real stops (2026 Australia).

So the strategy models (`features/race_facts.py`) anchor stops on the out-lap marker: stints that
continue the same set are merged, and a stint boundary moves to the out-lap marker's in-lap when one
is within `stint_boundary_snap_laps` (2) laps; otherwise it is kept but marked unconfirmed (and not
used to measure pit loss). `/pit` is used only for its pit-lane time. The degradation features
(`laps_in_stint`, `tyre_age`) still come straight from the stint table, so at those races ages after
a stop can be one lap off (a known Phase 2 limitation, see PROGRESS.md).

**Rate limits.** OpenF1 publishes no limit for free historical access. With 2 s between requests,
18 large responses downloaded with no HTTP 429, so `openf1_request_delay_s` defaults to 2.0.

## 2. Conventions

- **One driver key:** `driver_number` (int, > 0) in every table. There is no driver-name column.
- **Times** are seconds (float). **Timestamps** are timezone-aware UTC (`datetime64[ns, UTC]`).
- **Laps** are numbered from 1.
- **Compounds** use tyresim labels: `SOFT`, `MEDIUM`, `HARD`, `INTER`, `WET`. OpenF1 sends
  intermediates as `INTERMEDIATE` (observed at São Paulo); ingest maps it to `INTER`. `UNKNOWN` and
  `TEST_UNKNOWN` become null. Any other label makes ingest fail for that round rather than guess.
  OpenF1 gives the event-relative label (S/M/H), not Pirelli's C1–C5 number; mapping S/M/H to C-numbers
  per event is Phase 2 work.

## 3. Raw layer: `data/raw/{season}/r{NN}/{table}.parquet`

Each table is stored per round, so re-ingesting one round never touches another. All schemas are
`strict` (no unexpected columns). Every table also has `season` (int) and `round` (int ≥ 1).

### `laps.parquet`
Unique key: (season, round, driver_number, lap_number).

| Column | dtype | Null? | From OpenF1 | Notes |
|---|---|---|---|---|
| `race_name` | str | no | (Jolpica `raceName`) | |
| `session_key` | int | no | `session_key` | |
| `driver_number` | int | no | `driver_number` | |
| `lap_number` | int | no | `lap_number` | ≥ 1 |
| `lap_time_s` | float | yes | `lap_duration` | Null when OpenF1 has no time (2 laps at Saudi Arabia, 5 at São Paulo). Kept, then flagged in clean. |
| `date_start` | datetime UTC | yes | `date_start` | OpenF1 calls this approximate. Used to place laps in time. |
| `is_pit_out_lap` | bool | no | `is_pit_out_lap` | |
| `duration_sector_1..3` | float | yes | `duration_sector_*` | |
| `st_speed` | float | yes | `st_speed` | speed trap, km/h |

Not stored: the per-mini-sector `segments_sector_*` lists and the `i1_speed`/`i2_speed` traps.

### `stints.parquet`
Unique key: (season, round, driver_number, stint). Check: `lap_end ≥ lap_start − 1`, so a
zero-lap stint (`lap_start=1, lap_end=0`) is allowed: at Monaco 2024, 16 drivers changed tyres
under the lap-1 red flag before completing a lap.

| Column | dtype | Null? | From OpenF1 | Notes |
|---|---|---|---|---|
| `driver_number` | int | no | `driver_number` | |
| `stint` | int | no | `stint_number` | ≥ 1 |
| `compound` | str | yes | `compound` (normalised) | tyresim label; null = unknown |
| `compound_raw` | str | yes | `compound` | exactly as sent, for audit |
| `lap_start` | int | no | `lap_start` | |
| `lap_end` | int | no | `lap_end` | If OpenF1 omits it, filled with the driver's last lap |
| `lap_end_imputed` | bool | no | (derived) | True where `lap_end` was filled |
| `tyre_age_at_start` | Int64 | yes | `tyre_age_at_start` | Laps already on the set (used sets from qualifying start at > 0) |

### `pits.parquet`
Unique key: (season, round, driver_number, date).

| Column | dtype | Null? | From OpenF1 | Notes |
|---|---|---|---|---|
| `driver_number` | int | no | `driver_number` | |
| `lap_number` | int | no | `lap_number` | The **in-lap** |
| `date` | datetime UTC | no | `date` | |
| `pit_duration_s` | float | yes | `pit_duration` | **Pit-lane time from entry to exit, stationary time included.** Observed 20–75 s in normal stops; up to 1,426 s at São Paulo, where cars waited in the pit lane under the red flag. There is no upper bound in the schema for this reason. |
| `lane_duration_s` | float | yes | `lane_duration` | Equal to `pit_duration` in 2024 data |
| `stop_duration_s` | float | yes | `stop_duration` | Stationary time; mostly null in 2024 |

### `intervals.parquet`

| Column | dtype | Null? | Notes |
|---|---|---|---|
| `driver_number` | int | no | |
| `date` | datetime UTC | no | Samples about every 4 s; the first samples are from before the start |
| `interval` | str | yes | Gap to the car ahead in seconds **as text** (e.g. `"0.853"`), `"+1 LAP"` when lapped. The **leader's interval is `"0.0"`** (observed for the leading car in 2024 Bahrain and Saudi Arabia); nulls occur for other cars at times. Stored as text because OpenF1 mixes numbers and strings; parsed in clean. |
| `gap_to_leader` | str | yes | Same format, gap to the leader |

### `race_control.parquet`

| Column | dtype | Null? | Observed values |
|---|---|---|---|
| `date` | datetime UTC | no | |
| `lap_number` | Int64 | yes | leader's lap; 0 for pre-race notices (2026 Australia) |
| `category` | str | no | `Flag`, `Other`, `SafetyCar`, `SessionStatus`, `CarEvent`, `Drs` |
| `flag` | str | yes | `GREEN`, `YELLOW`, `DOUBLE YELLOW`, `CLEAR`, `RED`, `BLUE`, `BLACK AND WHITE`, `CHEQUERED` |
| `scope` | str | yes | `Track`, `Sector`, `Driver` |
| `sector` | Int64 | yes | mini-sector number (1–20ish) for `Sector` scope |
| `driver_number` | Int64 | yes | for `Driver` scope and car events |
| `message` | str | no | free text, see below |

Message patterns the cleaner relies on (exact text observed):

| Event | Messages |
|---|---|
| Safety Car | `SAFETY CAR DEPLOYED` → `SAFETY CAR IN THIS LAP` → `TRACK CLEAR` (scope Track, flag CLEAR) |
| Virtual Safety Car | 2024–2025: `VIRTUAL SAFETY CAR DEPLOYED` → `VIRTUAL SAFETY CAR ENDING` → `TRACK CLEAR`. **2026: `VSC DEPLOYED` → `VSC ENDING` → `TRACK CLEAR`** (every 2026 VSC; checked 2026-11-24 on all 21 ingested races). Both wordings are classified as VSC. |
| Red flag | 2024–2025: `RED FLAG` (flag RED) → `TRACK CLEAR` → `SESSION STARTED`. **2026: no flag RED at all**; category `Other` `RED FLAG - RACE SUSPENDED` next to SessionStatus `SESSION ABORTED` (all four 2026 red flags: Monaco, Zandvoort, Monza, Mexico City). A message starting `RED FLAG`, flag RED, or `SESSION ABORTED` opens a red-flag window; notes that merely mention one (`... NOTED - RED FLAG INFRINGEMENT`) don't. |
| Restart | `STANDING START` / `ROLLING START` (category `Other`) at the moment a race restarts. `RACE WILL RESUME AT 15:44 - STANDING START PROCEDURE` is an announcement sent while the cars are stopped. |
| Local yellow | `YELLOW IN TRACK SECTOR 4` / `DOUBLE YELLOW IN TRACK SECTOR 4` → `CLEAR IN TRACK SECTOR 4` |
| Deleted lap | `CAR 4 (NOR) TIME 1:37.787 DELETED - TRACK LIMITS AT TURN 15 LAP 3 18:08:35`, or `... AT TURN 15 (NEXT LAP)` (no lap number) |

**Typed neutralisations** (`data/clean.py: neutralisations`). Each SC / VSC / red-flag window from
the table above gets a kind and race control's `lap_number` (the leader's lap) at its opening and
closing messages. A period that escalates takes its most severe kind (VSC → SC counts as SC,
SC → red as RED). Counts over all ingested races, wet ones included:

| Season | SC | VSC | Red |
|---|---|---|---|
| 2024 | 12 | 7 | 3 |
| 2025 | 14 | 13 | 0 |
| 2026 | 12 | 24 | 4 |

### `weather.parquet`

| Column | dtype | Null? | Notes |
|---|---|---|---|
| `date` | datetime UTC | no | every minute, starting before the race |
| `rainfall` | bool | no | OpenF1 sends 0/1 |
| `air_temperature` | float | yes | °C |
| `track_temperature` | float | yes | °C |

### `results.parquet` (Jolpica, auxiliary)

The official classification, used to pick the top-10 finishers in the strategy backtest. It is
**auxiliary**: a round is complete with the six OpenF1 tables, and older rounds get this file from
`tyresim ingest --season S --results-only`. Ingest writes it when Jolpica has published it (a few
hours after the race); if not, the round is written without it and a warning is logged.

Observed on 2024 R1 (Bahrain), 2024 R21 (São Paulo) and 2026 R7 (Barcelona), 2026-11-27:

| Column | dtype | Null? | Notes |
|---|---|---|---|
| `driver_number` | int | no | Jolpica `number`: the car number **raced**, equal to OpenF1 `driver_number` for every car in all three races. Not `Driver.permanentNumber`, which disagrees for some cars: in the 2024 rows car 1 has permanentNumber 3, car 4 has 1, and car 50 (São Paulo) has 87. |
| `position` | int | no | Every car has one, retirements included (São Paulo 2024: positions 16–20 were R, D, W) |
| `position_text` | str | no | A number for a classified car; `R` retired, `D` disqualified, `W` did not start, `N` not classified, `E` excluded, `F` failed to qualify |
| `status` | str | no | `Finished`, `Lapped`, `Retired`, `Disqualified`, `Did not start`, ... |
| `laps` | int | no | Laps completed. Equal to OpenF1's lap count for every classified car; a retirement is one lower in Jolpica (OpenF1 counts the lap it stopped on), and a car that didn't start has 0 Jolpica laps and no OpenF1 laps |
| `grid` | int | no | 0 = pit-lane start |

**Check at ingest:** every car with OpenF1 laps must appear in the results, and each classified
car's lap count must agree with its OpenF1 laps within `RESULTS_LAPS_TOLERANCE` (1 lap), or the
round's results are refused (that would mean the two sources number cars differently and positions
would be joined to the wrong cars). All 68 races of 2024–2026 passed both checks.

### `manifest.json` (`data/raw/{season}/manifest.json`)

Provenance for one season, rewritten after every ingest:

| Field | Meaning |
|---|---|
| `schema_version` | Manifest format version (2). Older manifests are refused; re-run ingest. |
| `season`, `tyresim_version`, `git_sha`, `config_hash` | What produced the data |
| `jolpica_base_url`, `openf1_base_url` | Sources |
| `updated_at` | Last ingest (UTC) |
| `rounds[]` | Per round: `round`, `race_name`, `status` (`ok` / `failed` / `skipped`), `reason`, `session_key`, `attempted_at`, and `last_error` / `last_error_at`. Merged across runs, so a partial ingest keeps other rounds. If re-ingesting an `ok` round fails, nothing new is written, so the round stays `ok` and the failure is recorded in `last_error`. |
| `files[]` | Every raw parquet file **currently on disk**: `path`, `sha256`, `rows` |
| `content_hash` | First 16 hex chars of SHA-256 over all files' paths and hashes |

## 4. Clean layer: `data/clean/{season}/r{NN}/laps.parquet`

All raw `laps` columns, unchanged, plus:

| Column | dtype | Meaning |
|---|---|---|
| `stint` | Int64 | From `stints`; null if no stint covers the lap |
| `compound` | str | From `stints`; null if unknown |
| `flag_inlap` | bool | `/pit` lap, or the lap before an out-lap |
| `flag_outlap` | bool | `is_pit_out_lap`, or the lap after a `/pit` lap |
| `flag_lap1` | bool | Standing start |
| `flag_track_status` | bool | Lap overlaps a Safety Car, VSC, red-flag or (by default) local yellow window, is a driver's first lap after a SC/VSC/red period ends, or is the lap in progress when a `STANDING START` / `ROLLING START` restart begins (after a red flag the field can do a formation lap first, so the start is a lap later: 2026 Monaco) |
| `flag_deleted` | bool | Lap time deleted by the stewards (one lap per message: matched by lap time; ties broken by the stated "LAP n", else the latest lap before the message) |
| `flag_missing_data` | bool | No lap time, no start time, or no known compound |
| `flag_traffic` | bool | Mean gap to the car ahead over the lap < `traffic_gap_threshold_s` (1.5 s). Gaps of 0 (leader), null and `"+1 LAP"` mean no car close ahead |
| `flag_non_dry` | bool | Whole race: any wet/inter lap, or rainfall in ≥ `rain_min_samples` (3) weather samples during the race |
| `flag_outlier` | bool | Robust *slow* outlier within its driver-stint (see methodology) |
| `race_excluded` | bool | More than `max_lap_removal_fraction` (50 %) of the race's laps carry a **disruption** flag (`flag_track_status`, `flag_missing_data`, `flag_non_dry`). See ADR 0002 |
| `is_clean` | bool | No flag set and race not excluded. Use `laps[laps.is_clean]` for fitting. |

Each flag says whether its own rule applies, independently of the others, with one exception:
`flag_outlier` is only evaluated on laps that no other rule flagged. The schema checks that
`is_clean` always equals "no flag and not excluded".

### `cleaning_report.json` (`data/clean/{season}/cleaning_report.json`)

Per race: total laps, `removed_counts` (laps each rule flags; a lap can count more than once),
`first_rule_counts` (each removed lap counted once, under the first rule in the order above, which is
the "share removed per rule"), `disruption_pct` (what decides exclusion), `race_excluded`, and
data-quality `diagnostics`. Also the season's
`config_hash`, the raw manifest's `content_hash`, and any rounds that failed to clean. It contains no
timestamps, so re-running on the same data and config gives identical bytes.

## 5. What cleaning removes on the committed fixtures

From `tyresim clean --season 2024` (default config) on the three fixture races. Shares are of all
laps, with each lap counted under the first rule that removed it:

| Race | Laps | In/out | Lap 1 | Track status | Deleted | Missing | Traffic | Non-dry | Outlier | Removed | Disrupted | Result | Clean laps |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Bahrain (dry, green) | 1,129 | 7.6 % | 1.7 % | 1.6 % | 1.6 % | 0 | 23.1 % | 0 | 1.6 % | 37.2 % | 3.7 % | kept | 709 |
| Saudi Arabia (dry, SC) | 902 | 4.2 % | 2.2 % | 6.5 % | 1.6 % | 0.2 % | 36.1 % | 0 | 1.7 % | 52.5 % | 9.9 % | kept | 428 |
| São Paulo (wet) | 1,137 | 6.0 % | 1.7 % | 23.9 % | 0.9 % | 0.2 % | 26.3 % | 41.1 % | 0 | 100 % | 100 % | excluded | 0 |

On the full 2024 season (24 races) this keeps 21 races and excludes exactly the three wet ones
(Canada, Britain, São Paulo). Traffic is the largest rule on dry races (15–42 %).

## 5a. Features layer: `data/features/{season}/r{NN}/laps.parquet`

Written by `tyresim fit` from the clean layer plus raw `stints` and
`configs/compound_nominations.yaml`. One row per clean-layer lap (nothing dropped); validated by
`FeatureLapsSchema`.

| Column | Type | Null | Meaning |
|---|---|---|---|
| `season`, `round`, `race_name`, `driver_number`, `lap_number` | | no | keys; `lap_number` is the race lap n (drives the fuel/track term) |
| `lap_time_s` | float | yes | as in the clean layer |
| `stint` | Int64 | yes | from `stints`; null when no stint covers the lap |
| `stint_id` | str | yes | `"{driver_number}-{stint}"`: the bootstrap/CV block |
| `compound` | str | yes | SOFT/MEDIUM/HARD/INTER/WET |
| `c_number` | Int64 | yes | Pirelli C-number (1 = hardest); null if the race isn't in the nominations file or the tyre isn't dry |
| `laps_in_stint` | Int64 | yes | `lap_number - lap_start` (0 = the stint's first lap) |
| `tyre_age` | Int64 | yes | `tyre_age_at_start + laps_in_stint`: laps on the set (used qualifying sets start > 0) |
| `is_clean` | bool | no | from the clean layer |
| `model_ready` | bool | no | clean, dry, and every model input present: the laps the degradation model fits |

## 5b. Strategy artifacts (`tyresim fit --models race,pit`)

Saved with a JSON provenance sidecar like the degradation artifacts (`models/registry.py`).

| Artifact | Path | What it holds |
|---|---|---|
| Race facts | `artifacts/race/{season}/rNN.joblib` | Every ingested race, wet ones too: race distance (leader's laps), dry or not, venue, every driver's real strategy (stints after merging continued sets and snapping boundaries to the out-lap marker; each stop marked confirmed or not), the baseline (most common all-dry two-compound plan among finishers, median pit laps), stint caps per compound, the SC/VSC/red periods in leader laps, green exposure laps, and the neutralised-lap time ratios. Sidecar data hash = raw manifest + circuits file. |
| Pit loss | `artifacts/pit/{season}/rNN.joblib` | Races with a degradation model: every measured stop (driver, in-lap, kind GREEN/VSC/SC, loss, compounds, OpenF1 lane time) and why the others were left out. Sidecar data hash = raw manifest + the degradation artifact used. |

Season-level numbers (slow-stop tail, SC/VSC pit multipliers, Safety Car hazard) are not saved:
they are recomputed from these per-race artifacts whenever a race is simulated, so they can always
leave that race out. `reports/strategy_inputs/{season}/report.{md,json}` shows them.

## 6. Known gaps

- `segments_sector_*`, `i1_speed`, `i2_speed` are not stored.
- OpenF1 `position`, `car_data` (telemetry) and `team_radio` are not used.
- Pirelli C-numbers are not in any API used; they come from the hand-curated, sourced
  `configs/compound_nominations.yaml` (ADR 0005).
- `laps.date_start` is approximate, so lap time windows can be off by a fraction of a second.
  `track_status_end_pad_s` can widen windows if needed.
- **2025 Australian GP is not ingested (source defect, deliberately left failing).** OpenF1's
  stints for car 30 contradict each other:
  - stints 2 and 4 both cover lap 2;
  - stint 3 runs from lap 3 back to lap 1;
  - stints 3 and 5 both start on lap 3.

  Repairing them would mean guessing which record is true. The race was run largely on
  intermediates, so cleaning would exclude it from fitting anyway. The `stint_bounds` check stays
  strict so such records can't slip into the data.
