# Real OpenF1 responses: 2024 São Paulo GP (session_key 9636)

Exactly what `api.openf1.org/v1/<endpoint>?session_key=9636` returned on 2026-11-22,
trimmed to keep the fixture small:

- `laps`: drivers 1, 4, 63, laps 1–35, plus every lap of any driver with no `lap_duration` or
  no `date_start`; the unused `segments_sector_*` lists removed
- `stints`, `pit`: drivers 1, 4, 63
- `intervals`: drivers 1, 4, 63 from 15:49 to 15:58 UTC, plus every non-numeric (`"+1 LAP"`) sample
- `race_control`, `weather`: complete

Used by `tests/unit/test_openf1_payloads.py` to run the ingest builders on real payloads and
check the result equals the committed parquet in `tests/fixtures/raw/2024/r21/`.
