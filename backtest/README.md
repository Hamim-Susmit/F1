# Study design

## Data lineage

[The normalized snapshot](races.csv) joins [Jolpica](https://github.com/jolpica/jolpica-f1) race classifications and qualifying ranks by season, round and driver. [OpenF1](https://openf1.org/docs/) supplies session IDs and qualifying weather. The session must end within four days before the scheduled race. Cancelled sessions are excluded. Track temperature is the mean of available in-session readings in °C. Wet means at least one rain flag. Neither variable describes race-day weather.

Run `python -m backtest.ingest` to rebuild from the feeds. Move .race-cache aside for a fresh pull. The importer checks pagination, expected rounds, driver uniqueness and finishing order before replacing the CSV. The 2024 Las Vegas date correction uses [OpenF1's UTC race session](https://api.openf1.org/v1/sessions?year=2024&session_name=Race). The 2026 Bahrain GP took place at [Sepang](https://www.formula1.com/en/results/2026/races/1308/bahrain/race-result). All 23 winners were checked against the [2026 results index](https://www.formula1.com/en/results/2026/races). Historical feeds may contain post-event corrections. The retrospective study cannot reconstruct the exact publication time of every grid revision.

## Forecast target and controls

The target is each listed entrant's final numeric classification, including withdrawals, disqualifications and retirements. The entrant list comes from historical results, a limitation for late substitutions. The baseline orders starters by grid, placing zero codes last and breaking ties by driver ID. Missing qualifying positions use the grid. Scores become a permutation of the field, with ties resolved by grid order. Status and finish influence only future features.

- Train on 2023 for 2024, then expand the training set by a season each January. Within a season, update form after each race while keeping fitted models fixed.
- Form uses grid, qualifying, mean driver finish over six prior starts and mean team finish over six prior events. A team race is averaged before shifting. Cold starts use 10.5.
- Full adds mean grid positions gained by the driver on this circuit over up to three prior visits, prior ten-event team share outside finished or lapped statuses, and qualifying weather. Defaults are zero gain and 12% historical risk. Team identity follows the source ID. A renamed team may start cold.
- Both forests use 160 trees, minimum leaf size 20 and seed 42. Feature importance measures the change in test MAE after refitting without each group. Effects are predictive associations. Weather has limited independent variation within a race.
- Adaptive ranks combine grid and full-model ranks at 0, 25, 50, 75 or 100% model weight. Pick the lowest mean error over up to ten earlier test races. Start with grid and resolve ties toward grid. This rule was developed during the retrospective analysis.

## Uncertainty and simulation

Each earlier training race contributes one vector of finish minus grid rank. Interpolate by relative grid slot, scale to field size and center each slot across races. Add each entire vector to expected finishing scores or grid ranks and rerank. This preserves shared historical disturbances. Podium frequencies and 10th–90th percentiles describe these scenarios. They do not simulate tyre physics, pit calls or individual mechanical failures. The full-model band covered 82.8% of evaluated entries.

The confidence interval resamples 10,000 sets of paired race-level error differences with replacement. It treats races as independent and may understate serial dependence. Brier scores weight entries equally. SQL reports a separate race-weighted Brier mean. Calibration bins break at 10%, 25%, 50% and 75%.

Related work includes [multilevel F1 rankings](https://arxiv.org/abs/2203.08489), [driver and constructor decomposition](https://arxiv.org/abs/2508.00200) and [TUM's race simulation](https://github.com/TUMFTM/race-simulation). Here the practical question is whether extra information beats grid order under rolling evaluation. The simulation is empirical and does not estimate isolated driver skill.

## PostgreSQL

Set DATABASE_URL to a dedicated writable PostgreSQL database, then run `python -m backtest.load`. The transaction replaces the three race_lab tables and checks the aggregate score against Python. The original API tables remain separate.

```sql
SELECT * FROM race_lab.scorecard ORDER BY season;
SELECT circuit, wet, count(DISTINCT raced_on) AS races,
       round(avg(grid_error-error), 3) AS gain
FROM race_lab.errors
GROUP BY circuit, wet ORDER BY gain DESC;
SELECT * FROM race_lab.form_guide ORDER BY raced_on DESC, team_rank;
```

## 2027 race weekend

The [scheduled clock](../archive/README.md#automatic-race-log) is the default. The procedure below is an independent manual fallback.

1. After qualifying, run `python -m backtest.season prepare 1` for round one. Review grid-01.csv against the official final grid. Supply unique grid ranks 1 through N after penalties and pit-lane starts. Correct any changed drivers, verify team IDs, UTC start and circuit ID. The template leaves grid blank deliberately. Missing qualifying ranks fall back to grid.
2. Before lights out, use the confirmed values in `python -m backtest.season freeze grid-01.csv "$START_UTC" 1 "$CIRCUIT_ID"`. START_UTC must include date, time and UTC offset. Commit forecasts/2027-01.json before the race for an independently visible timestamp. Local clocks and files alone cannot prove when a pick was made.
3. After classification, run `python -m backtest.season score forecasts/2027-01.json`. This refreshes Jolpica results, checks the field, and writes a separate score file. Preserve both files. A changed field requires explicit reconciliation. Do not replace an earlier pick with a hindsight prediction.
4. Repeat in round order. The model trains through 2026. Scored races update rolling form. A missed round blocks the next freeze until its history is reconciled. Forecasts and scores are separate from the historical dashboard.

The manual path requires a confirmed start time and grid. The feed adapters depend on continued API availability. A two-round offline rehearsal exercises the log. The first live event remains unverified.
