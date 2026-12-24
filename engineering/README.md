# Phase 1 • Race data engineering

[Release evidence](replay.json) · [Unresolved historical entries](unresolved.csv) · [Warehouse schema](warehouse.sql) · [Validation workflow](../.github/workflows/grid-lab.yml)

The identity layer spans the 1950–2026 archive. The end-to-end warehouse acceptance case is the 2026 Abu Dhabi weekend, round 23, Yas Marina layout 2. The replay checks all five sessions against the retained inputs. It runs offline, separately from the 2027 race clock. A new venue needs a reviewed event mapping and expected roster before release.

## What the replay includes

| Session | Entries | Lap rows | Stints | Pit visits | Weather | Control |
|---|---:|---:|---:|---:|---:|---:|
| Practice 1 | 22 | 533 | 103 | 103 | 79 | 52 |
| Practice 2 | 22 | 635 | 95 | 95 | 84 | 119 |
| Practice 3 | 22 | 396 | 91 | 91 | 82 | 65 |
| Qualifying | 22 | 305 | 104 | 104 | 82 | 50 |
| Race | 22 | 1,157 | 58 | 36 | 151 | 163 |

The race has **1,154 completed laps**. Three additional lap records have no time. They remain visible and contribute no milliseconds. The completed counts agree for every car. A practice pit visit can be a return to the garage. The figures do not imply 429 race tyre changes.

### Identity and lineage

The [SQLite crosswalk](crosswalk.sql) links 28,149 of 28,409 F1DB race and Sprint result rows with a unique Jolpica match using season, round, session type, date tolerance, car and driver birth date. The remaining 260 entries stay in the source with no inferred counterpart. All 127 shared-drive rows survive. Preserve the constructor identity in that season, and use the source constructors_chronology table when studying later names. A link is a candidate identity subject to source revisions.

Use the provider event ID, circuit layout, UTC session start and session-specific entry list together. Four FP1 substitutes demonstrate why a Sunday roster cannot identify every Friday driver. The replay checks car number, driver code and constructor alias for each session. A timestamp that represents the same instant in another zone is accepted. A changed instant or revised field is held for review.

[weekend.zip](weekend.zip) contains 39 hashed receipts, including the original JSON bytes, source URL, retrieval time and a manifest. Retrieval is the local capture timestamp. Unknown publication times remain null. Track original occurrences separately from revisions. An identical response reuses its content address. A changed response gets a new one. A release hashes the receipts, mappings, official metadata, prediction file and typed records. The PostgreSQL loader stores each raw response once and appends a complete typed snapshot per new revision. Existing revisions are never truncated.

### Provider decisions

| Feed | Field and units | Unavailable or conflicting |
|---|---|---|
| [OpenF1](https://openf1.org/docs/) | Session times in UTC, seconds for laps, sectors and pit visits, tyres in laps, temperatures in °C, rain flag | Withhold the full release if session timing is missing. Never derive a complete weekend from finishing order. |
| [FastF1](https://docs.fastf1.dev/) | Optional lap and sector seconds, compound and age | Its 3.10.0 reader returned no usable Abu Dhabi laps here. OpenF1 supplied timing. The adapter has a fixture test. When provided, overlapping values must agree within 5 ms and assigned compounds must match. Both feeds can share F1 timing upstream. |
| [F1DB](https://github.com/f1db/f1db) | Layout, session rosters, classification and constructor history | Withhold release without the pinned identity reference. |
| [Jolpica](https://github.com/jolpica/jolpica-f1) | Grid, result order, driver ID and completed laps | A missing current results endpoint leaves F1DB and OpenF1 comparisons. The frozen historical archive remains available. Contradictory results block publication. |
| [Open-Meteo](https://open-meteo.com/en/docs/historical-forecast-api) | Separate historical and archived forecast products, hourly UTC, 2 m °C, precipitation mm and wind km/h | Retain track sensors only when unavailable. The archived series lacks verifiable issue times. Exclude it from pre-race inputs. Regional air temperature cannot substitute for track temperature. |
| [FIA](fia.json) | Reviewed sporting regulation edition B05, directive 31 and penalty 49, including the five-second decision for car 10 | Withhold official annotations when unavailable. Local PDF refresh checks fingerprints. Changed editions require human review. The sample is not a complete legal history. |

The archive is for noncommercial research. [F1DB](https://github.com/f1db/f1db) and [Open-Meteo data](https://open-meteo.com/en/terms) require attribution. Respect [Jolpica access tiers](https://github.com/jolpica/jolpica-f1/blob/main/docs/database_dumps.md), [OpenF1 access conditions](https://openf1.org/), FastF1 software and upstream timing rights, and FIA publication rights. FIA PDFs remain with the publisher. Only citations, checksums and reviewed factual metadata are distributed.

### Reproduce and validate

Use Python 3.12 from the repository root and a new SQLite filename. DATABASE_URL should point at a writable PostgreSQL 16 test database.

```bash
python -m pip install -r backtest/requirements.txt
python -m backtest.history history.sqlite
python -m unittest engineering.test_phase1
python -m engineering.validate history.sqlite --postgres --output .race-cache/replay.json
```

Create the output directory first if needed. Omit --postgres to run only the local reconciliation. CI compares the regenerated report and exception file to the committed versions. The SQL test loads twice, compares all table counts, checks each session's raw counts and sums against Python and PostgreSQL, then changes one sensor reading inside a transaction, verifies its parent revision and rolls it back. Duplicate laps, partial rosters, UTC disagreements, bad units, missing sectors in the schema, invalid rain flags and contradictory grids must all be rejected.

```sql
SELECT * FROM race_ingest.session_audit_v1 ORDER BY rev, sid;
SELECT * FROM race_ingest.stint_pace_v1 WHERE sid='2026-23-race' AND car=3;
```

### Refresh a candidate

Use a separate folder. The network adapter fetches the reference weekend again, preserving previously recorded versions. Use the manifest filename produced by refresh. Optional FastF1 collection requires its own package and authorized access. If successful, use the new manifest containing the FastF1 export. Review any source changes before loading.

```bash
python -m engineering.providers refresh .race-cache/weekend
python -m engineering.providers fia .race-cache/weekend
python -m pip install fastf1==3.10.0
python -m engineering.providers fast .race-cache/weekend "$MANIFEST"
python -m engineering.validate history.sqlite --manifest "$MANIFEST" --parent "$PREVIOUS_REVISION" --postgres
```

For a corrected release, supply the previously loaded revision as parent. Failed candidate manifests get a rejection reason under quarantine. Retain the raw bytes, investigate the disagreement and submit a separate revision. Forecasts in this replay are retrospective, with no invented issue times. No published 2027 prediction is modified.
