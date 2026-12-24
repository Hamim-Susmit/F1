# Historical archive and scheduled forecasting

[Season explorer (save and open offline)](https://raw.githubusercontent.com/Hamim-Susmit/F1/main/docs/seasons.html) · [Race index](events.csv) · [Table inventory](coverage.json) · [Annual scores with intervals](intervals.csv) · [Individual predictions](annual-picks.csv)

## Source snapshots through December 2026

| Source | Included | Treatment |
|---|---|---|
| [F1DB v2026.23.0](https://github.com/f1db/f1db/releases/tag/v2026.23.0) | 47 CSV tables covering 1950–2026, 1,172 races, 27,797 result rows | Original f1db-csv.zip renamed for versioning. F1DB contributors, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The race index and research outputs are derived works. |
| [Jolpica delayed dump](https://github.com/jolpica/jolpica-f1/blob/main/docs/database_dumps.md) | 18 CSV tables from the 7 December 2026 export, including 754,806 lap records | Original bytes split into three ordered pieces. Noncommercial research use. Check provider terms before reuse. |
| [OpenF1](https://openf1.org/docs/) | Provisional sessions, qualifying weather, future race feeds | Calendar updates and forecasts are separate from the frozen historical samples. |

The archive includes practice, qualifying, warm-ups, starting grids, Sprints, classifications, circuits and layouts, chassis, engines, tyres, pit stops and standings where recorded. Missing rows can mean missing coverage. Neither source provides complete historical car telemetry, fuel, detailed tyre wear or team strategy. The lap view spans 1994–2026 across session types. Race timing coverage used in the study begins in 1996. Never add counts from the two feeds as if their entries were independent.

### Rebuild

Use Python 3.12 with backtest/requirements.txt from the repository root. Supply a new SQLite filename. The importer checks the SHA-256 of both original archives before reading them. The three Jolpica parts are reassembled in memory in numerical order.

```bash
python -m backtest.history history.sqlite
python -m backtest.eras history.sqlite
python -m backtest.trends
python -m unittest backtest.test_archive
```

The archive database uses source strings for fidelity. Cast when aggregating. The existing PostgreSQL mart remains scoped to the modern replay.

```sql
SELECT year, round, driver, CAST(lap AS INTEGER) AS lap_number, position, time
FROM lap_history
WHERE year='2026' AND round='23' AND type='R' AND is_deleted='f'
ORDER BY driver, lap_number;
```

## Next-season test

1950 supplies initial training. Each fold fits on the preceding one to ten whole seasons and scores the next year once, from 1951 through 2026. Model coefficients stay fixed within that year. Prior form can update after each race. There are 25,616 eligible driver predictions across 1,165 test races.

The annual study uses positive numeric grid positions, excludes shared cars, explicit nonqualifiers, nonparticipants and exclusions, and keeps one row per race and driver. It keeps numeric-grid retirements, DNS and disqualifications. Order follows the source display order within that subset. The original modern replay uses a different field and source. **Compare models within each study only.** Field sizes, sporting rules and data quality change over time.

| Model | Information available at forecast time |
|---|---|
| Grid | Eligible starters in grid order |
| Core | Field-relative grid and qualifying ranks, six prior finishes per driver and team, eight prior reliability observations per team and engine, five prior races of circuit position movement interacting with grid |
| Rich without laps | Core plus practice 1 rank and previous six team pit-stop counts |
| Rich | Adds driver pace and lap variability from the previous six events |
| Selected | Chooses the smallest mean annual error from up to three previous seasons, starting with grid |

Lap joins require year, round, car number and driver birth date. Exclude deleted, invalid and opening laps. For each driver, calculate lap time relative to the median for that lap and session. Retain median relative pace and standard deviation with at least five observations. Stops, yellow flags and adverse weather can still affect these features. Only shifted aggregates enter the model. Team-level aggregates collapse teammates before shifting. Current race laps, result, retirement, stops and fastest lap are excluded from predictors.

Ridge regression uses a fixed penalty of 25 and normalized finishing position. Features require at least 40 training observations and nonzero variance. Training-only means and standard deviations standardize inputs, clipped at four standard deviations. Missing features receive the training mean plus an availability indicator. Predicted scores become unique ranks. Each race contributes equally to annual mean absolute error. Positive gain means fewer positions missed. The 95% intervals resample paired race differences 5,000 times within each season. The intervals assume independent races and do not adjust for multiple comparisons. These are exploratory estimates. The inputs use historical revisions, so these tests cannot certify pre-race availability to the minute.

### What changed across eras?

| Test seasons | Grid MAE | Rich MAE | Gain from adding lap features |
|---|---:|---:|---:|
| 1951–1985 | 6.001 | 5.911 | unavailable |
| 1986–1995 | 6.632 | 6.501 | unavailable |
| 1996–2013 | 4.463 | 4.351 | +0.013 |
| 2014–2021 | 3.549 | 3.395 | −0.003 |
| 2022–2026 | 3.329 | 3.112 | +0.019 |

Each year counts equally here. Across 1997–2026 lap features improved 21 seasons, tied one and hurt eight. Only three annual intervals for lap gain lie entirely above zero. Detailed timing helps selectively. It cannot explain changes in predictability across decades by itself.

## Automatic race log

[Race clock](../.github/workflows/race-clock.yml) checks OpenF1 every two hours at minute 17 UTC, subject to GitHub runner availability. It also accepts a manual workflow dispatch on main. It runs for 2027 onward. It retains changed and monthly calendar snapshots and skips cancelled sessions. Calendar keys and start times can change.

- Starting 48 hours before each Grand Prix or Sprint, the clock waits for the corresponding qualifying session to end. It records the available grid or a provisional order from qualifying, then adds a separate grid forecast if a complete numbered grid arrives. The last ten minutes are excluded. A partially reported field, rescheduling, unavailable feeds or a delayed runner can prevent a forecast. Existing picks are never overwritten.
- Each archive/live/YEAR/SESSION folder preserves model inputs and ranks. Missing qualifying ranks sort behind known ranks. Missing weather uses the form model. Full and form forecasts retrain on earlier years. The adaptive blend uses up to ten earlier evaluations. The seasonal ridge challenger uses the latest ten years and updates prior driver, constructor, circuit and timing features from completed Grands Prix. Live engine identity is left unknown. OpenF1 names are normalized heuristically and substitutions may need reconciliation. Historical podium counts by grid fifth are descriptive context only.
- Sprints use Grand Prix models experimentally. Only complete Grand Prix matches feed later form. Score files are written once from available results at least three hours after scheduled end. Unranked entries follow classified finishers by completed laps then feed order. Changed entrant sets remain flagged with no error estimate. The first score can differ from later official revisions. Each score preserves the hash of its forecast.
- The clock also requests race laps, stints, pit stops, weather, race control and drivers. It retries missing race records for up to 30 days. The workflow commits only new files in the live and calendar folders. Branch protections, disabled Actions, API restrictions or write-token policy can interrupt publication. Check the Actions logs and Git commit time before treating a pick as prospective. An unavailable forecast is never reconstructed after the start.

The 1950–2026 benchmark is frozen. Future live records accrue separately. To extend the historical benchmark, version new provider snapshots, reconcile identifiers, update date bounds and rerun the study without replacing the old source bytes.
