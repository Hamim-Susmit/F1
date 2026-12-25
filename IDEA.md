# Grid Lab ideas and validation plan

**Goal** — Find out which information improves F1 forecasts, when it becomes useful and how often the system can deliver a prediction before the start.

**Next task** — Phase 3. Compare adaptive combinations with fixed weights on identical fields. Update weights only after each completed race. Evaluate podium calibration separately from finishing order.

**Open Phase 2 work** — Verify stint boundaries and tyre ages, align flag and safety-car windows with timed laps, then rerun [driver and constructor comparisons](intelligence/README.md) with and without those windows.

This plan starts from [the December 2026 implementation](https://github.com/Hamim-Susmit/F1/tree/5b2b5f6853c4f69ad1205ee9a0972ed9d224ff4a). Checked items link to existing evidence. Open items are proposals. When a test fails, record the failure and keep its task open. A research question can close with a negative result.

| Phase | Next deliverable | Completion evidence |
|---|---|---|
| [1. Data engineering](#phase-1) | Reconciled event records | Failover tests and database reconciliation |
| [2. Motorsport intelligence](#phase-2) | Driver, team and strategy features | Audited race replays and feature availability |
| [3. Predictive models](#phase-3) | Independent model comparison | Held-out scores and promotion decision |
| [4. Weekend forecasts](#phase-4) | Versioned forecasts at each stage | Timestamp audit and paired stage comparisons |
| [5. Production infrastructure](#phase-5) | Monitored deployment | Recovery, load and rollback tests |
| [6. Dashboard](#phase-6) | Unified public application | Data parity, accessibility and browser tests |
| [7. Research](#phase-7) | Reproducible research package | Independent reproduction and limitations review |
| [8. Live operation](#phase-8) | 2027 race ledger | Season audit including missed events |

Work through 1–4 in order. Start infrastructure testing alongside Phase 1. Keep the existing race clock running while evaluating new models separately. Freeze Phase 7 hypotheses before scoring the corresponding 2027 outcomes.

<a id="phase-1"></a>

## Phase 1 — Data engineering

- [x] Preserve [F1DB and Jolpica snapshots](archive/README.md), [OpenF1 context](pitlab/snapshot.py) and a [PostgreSQL race mart](backtest/warehouse.sql).
- [x] Map source IDs to season, event, session, driver, team and circuit layout. Handle substitutions, team renames, shared drives, calendar revisions and UTC date changes. Keep race and Sprint identities separate.
- [x] Add FastF1 lap, sector and tyre inputs, Open-Meteo historical weather and archived forecasts, and FIA publications for regulations, penalties and directives. Record access terms, units, observation time, publication time and retrieval time.
- [x] Retain immutable raw responses, typed cleaned tables and versioned analytical views. Load incrementally. Check unique keys, missing values, valid ranges, units and schema changes. Quarantine conflicts with their source records.
- [x] Define precedence and fallback by field. Flag feeds with a shared upstream source. Preserve corrections as new versions. Expand PostgreSQL to sessions, laps, stints, stops, weather, race control, penalties and forecast versions.

**Acceptance evidence** — [Weekend replay](engineering/replay.json) · [Identity exceptions](engineering/unresolved.csv) · [SQL checks](engineering/validate.py). FastF1 timing was unavailable in the reference run. The fallback and adapter tests are separate from live verification.

**Pass when** replaying identical inputs twice produces identical counts and checksums. A corrected record adds a traceable revision. Simulated outages, duplicates, partial grids and conflicting timestamps produce an explicit fallback or withheld forecast. Compare per-session counts and key totals between raw data, Python and SQL. Require zero unexplained differences for released events.

<a id="phase-2"></a>

## Phase 2 — Motorsport intelligence

- [x] Measure [relative pace, teammate comparisons, time cost and position changes](pitlab/README.md) around pit visits. Preserve excluded visits and missing measurements.
- [x] Compare [qualifying, starts, paired pace, field pace and service variability](intelligence/README.md) across 93 Grands Prix and 24 Sprints with explicit missing data and a sensitivity check.
- [ ] **Drivers** — Measure qualifying consistency, first-lap gains, overtaking opportunities and success, wet-weather pace, tyre management and development over time. Define pressure using observable gaps, laps remaining and nearby rivals. Separate passes from pit cycles, retirements and penalties.
- [ ] **Constructors** — Estimate circuit-specific competitiveness, development trends, mechanical failures, engine reliability, pit crew variability and strategy outcomes. Record documented upgrades by car and date. Separate driver changes and manufacturer changes.
- [ ] **Race conditions** — Compare sectors, clean air versus traffic, stint age, degradation, estimated fuel effects, weather transitions, safety cars and red flags. Report the assumed fuel range and test sensitivity. Leave private setup changes unknown without evidence.
- [ ] **Strategy** — Replay stopping earlier or later, staying out, changing compounds, varying service time and responding to neutralization. Model undercuts, overcuts and pit windows. Report distributions for time, finishing position and points, respecting available tyres and applicable rules.
- [ ] **Regulations** — Version technical, aerodynamic, engine, tyre, scoring, Sprint and testing rules by effective date. Link each change to its source and mark unavailable dates.

**Pass when** a reviewer can reconstruct a dry race, a wet race, a Sprint and a disrupted weekend from source rows. Check lap boundaries and tyre ages against timing data. Show feature coverage by era and rerun comparisons with and without incident windows. Validate a simulator on observed strategies before publishing alternatives. Label alternative outcomes as estimates and report confounding.

<a id="phase-3"></a>

## Phase 3 — Models and promotion

- [x] Run the [modern model screen](comparison/README.md) with ridge, boosting, ranking, Elo, grid, form and forest. Check outcome leakage, calibration, paired uncertainty, weather removal and unseen circuits. No challenger passed.

- [x] Establish [76 next-season tests](archive/intervals.csv), [modern forest and adaptive comparisons](backtest/metrics.json), empirical simulations and race-level uncertainty.
- [x] Test [Bayesian driver and constructor estimates and competing retirement risks](reliability/README.md), including an exploratory in-season update. Retain the existing forecast.
- [x] Run [joint Monte Carlo forecasts](simulation/README.md) and compare individual, common and zero retirement risks. No promotion.
- [ ] Test adaptive model combinations against fixed weights.
- [ ] Use rolling season splits, regulation-era tests, unseen-circuit holdouts and feature removal. Tune only on earlier folds. Use identical entrants, cutoffs and targets for paired comparisons. Keep the annual and modern studies separate.
- [ ] Report race-weighted finishing-position MAE, ranking accuracy, podium Brier score and calibration, retirement risk and interval coverage. Show missing predictions, paired race bootstrap intervals, multiple-testing adjustments and performance drift by era.
- [ ] Test leakage by changing current and future outcomes and checking that prior forecasts remain identical. Exclude full-race and post-race features from all earlier stages.

**[Promotion protocol for the modern screen](comparison/protocol.md)** — Before looking at a new holdout, record the primary metric, required practical gain, allowable calibration loss and sample size. Promote only after the candidate clears those thresholds against the deployed model and relevant baseline, with a paired 95% interval supporting improvement. Otherwise retain the incumbent and record the result. Keep the prior model deployable.

<a id="phase-4"></a>

## Phase 4 — Measure what each weekend session adds

- [x] Preserve [qualifying and available starting-grid forecasts](backtest/automatic.py) separately from post-race scoring.
- [ ] Store the following stages as separate records with UTC issue time, forecast horizon, source snapshot hashes, model version, expected entrants and reason for missing data.

| Forecast stage | Information allowed at issue time |
|---|---|
| Preseason | Confirmed lineups, rules and historical form |
| Seven days before | Circuit history and the forecast issued by then |
| After FP1 | Initial pace and valid sector observations |
| After FP2 | Long runs and tyre degradation |
| After FP3 | Final practice and qualifying pace estimates |
| After qualifying or Sprint qualifying | Published session results |
| Official grid | Confirmed penalties, replacements and pit-lane starts |
| Before lights out | Latest verified conditions before the safety cutoff |
| During the race | Observations through the last completed lap only |
| After classification | Outcomes, errors and analysis stored separately |

- [ ] Support Sprint schedules, cancelled sessions, delayed starts and late grid changes. Record an unavailable stage without backfilling it. Use a lower-latency service for in-race updates if access and cost permit.

**Pass when** one conventional and one Sprint weekend replay in publication order, a late grid revision preserves the earlier forecast, and no pre-start forecast can be issued after cutoff. Compare adjacent stages on the same races and drivers. Report coverage and paired uncertainty alongside each incremental gain.

<a id="phase-5"></a>

## Phase 5 — Production infrastructure

- [x] Maintain [automated rebuilds, database reloads and browser regression checks](.github/workflows/grid-lab.yml).
- [ ] Package the API, scheduler and workers in reproducible containers. Separate development and production configurations. Add health checks, structured logs, least-privilege access, secret handling, dependency checks and rate limits.
- [ ] Track runs, data hashes, model artifacts, promotions and rollback versions. Monitor freshness, failed joins, drift, unavailable feeds, approaching cutoffs and missed forecasts. Define the alert recipient and escalation procedure.
- [ ] Test database backups, clean restores, retry limits, idempotent writes, concurrent runs, partial provider failures, load and rollback. Set latency, recovery-time and allowable data-loss targets before testing.

**Pass when** a clean deployment can restore the last verified snapshot, reproduce a prior prediction and roll back a failed release. Inject an outage and demonstrate detection, alert delivery and recovery without duplicate or late records. Attach timing and load-test results.

**Technology choices** — Keep Python, pandas, PostgreSQL, FastAPI, Docker, GitHub Actions and Playwright where they work. Benchmark Polars, DuckDB, dbt, Pandera or Great Expectations against measured needs. Evaluate MLflow for tracking, Prometheus and Grafana for monitoring, and React, Next.js and Plotly for the interface. Record maintenance cost and obtain approval before paid services.

<a id="phase-6"></a>

## Phase 6 — Interactive dashboard

- [x] Deliver offline [race replay](docs/index.html), [season comparison](docs/seasons.html) and [pit stop explorer](docs/stops.html).
- [ ] Build a shared event selector, data freshness indicator, model version label, accessible charts and downloadable tables. Publish a read-only demonstration.
- [ ] Connect Race Control, Driver Intelligence, Constructor Intelligence, Circuit Intelligence and Race Strategy. Show schedules, driver and team comparisons, track layouts, tyre histories and strategy scenarios.
- [ ] Connect Telemetry Lab, Historical Explorer, Prediction Center, Model Laboratory and Data Health. Cover speed, braking, throttle, sectors, historical coverage, forecast probabilities, calibration, feature importance and feed failures.

**Pass when** dashboard values match source queries for representative races. Test desktop, mobile, keyboard navigation, accessible labels, missing telemetry, stale feeds and empty selections. Verify the hosted URL in a fresh browser without credentials.

<a id="phase-7"></a>

## Phase 7 — Research and publication

Proposed title — *Longitudinal and Adaptive Machine Learning for Formula 1 Race Forecasting Under Changing Data Availability and Technical Regulations, 1950–2027*.

- [ ] Register the hypotheses, primary endpoints, exclusions and train/test windows before prospective evaluation.

| Research question | Validation design |
|---|---|
| Does richer data help? | Add feature groups on a common field and report coverage and error by era. |
| How much is attributable to drivers and constructors? | Compare teammate and transfer evidence with hierarchical estimates and uncertainty. |
| Do rule changes affect generalization? | Compare forecasts across dated regulation boundaries with within-era tests. |
| Which sessions add the most information? | Compare paired errors at successive weekend cutoffs. |
| Does probabilistic simulation beat ranking alone? | Compare against a probabilistic grid baseline using Brier score and calibration, then compare rank MAE separately. |

- [ ] Publish a reproducible report with methods, licensing notes, dataset versions, seeds, figures, null results, failure cases and limitations. Distinguish historical exploration from prospective evaluation.

**Pass when** an independent rerun from a tagged commit reproduces every reported table within documented tolerances. Record deviations, review feedback and corrections. Claim publication only after acceptance.

<a id="phase-8"></a>

## Phase 8 — 2027 operation and continuous validation

- [x] Configure the [two-hour race clock](.github/workflows/race-clock.yml) and [post-race pit analysis](pitlab/live.py). Live publication still needs race-weekend evidence.
- [ ] **Before the season** — Verify provider access, workflow permissions, schedule discovery and alerts. Rehearse normal, Sprint, delayed and cancelled weekends, an unavailable provider and a changed driver lineup.
- [ ] **Every weekend** — Collect and reconcile inputs, preserve each forecast before its deadline, publish current status and retain the commit timestamp. Record failures and skipped stages. Never substitute a retrospective forecast for a missed pick.
- [ ] **After each event** — Archive results, corrections, laps, stints, weather and race control. Score all eligible methods. Generate driver, team and strategy reports. Refresh dashboards and review performance drift.
- [ ] **Monthly and at season close** — Audit deadlines, completeness, prediction failures and calibration. Compare candidate models, document promotion or rollback decisions, and preserve the old snapshots when adding another season.

**Pass when** every scheduled Grand Prix and Sprint has an auditable outcome, including cancellations and missed forecasts. Publish on-time coverage over eligible events, scoring coverage, corrections, error by stage and model, and incident resolution times. The target is an on-time forecast for every eligible race. Report the actual fraction even if it falls short.

## Validation log

For each milestone, append a row with the evidence before checking the box. Use the exact commit and data version. Record failed attempts as well as successful releases.

| Date | Phase | Scope and version | Expected check | Observed result | Decision and evidence |
|---|---|---|---|---|---|
| 2026-12-24 | 1 | Abu Dhabi 2026 · [4d83760f](engineering/replay.json) | Repeat loads, source outages, revisions and totals | 5 sessions, 3,026 lap rows. FastF1 returned no laps. | [Use OpenF1 timing and retain historical exceptions](engineering/README.md). |
| 2026-12-24 | 2 | [Pit study baseline](https://github.com/Hamim-Susmit/F1/pull/24) | Retain every visit and distinguish comparison coverage | 13,303 visits, 6,792 matched Grand Prix stops | [Passed rebuild](https://github.com/Hamim-Susmit/F1/actions/runs/51547473828). Observational results only. |

### Local verification

Run from a clean checkout with Python 3.12 and a new SQLite filename. These commands exercise the existing research pipeline. The release checks above also require live evidence.

```bash
python -m pip install -r backtest/requirements.txt
python -m backtest.history history.sqlite
python -m backtest.eras history.sqlite
python -m backtest.trends
python -m backtest.run
python -m pitlab.report history.sqlite
python -m pitlab.factors
python -m pitlab.explorer
python -m unittest backtest.test_lab backtest.test_archive pitlab.test_study
```

[Grid Lab CI](.github/workflows/grid-lab.yml) also checks Chrome, PostgreSQL and saved output differences. Keep this roadmap current in the same pull request as each milestone.
