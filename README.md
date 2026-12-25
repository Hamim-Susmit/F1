# Grid Lab · Formula 1 forecasting

[Eight-phase roadmap and validation checklist](IDEA.md) · [Phase 1 data engineering and outage report](engineering/README.md) · [Phase 2 driver and constructor comparisons](intelligence/README.md)

**Does more data make a better race prediction?** Grid Lab preserves 77 seasons of Formula 1 records and tests that question one year at a time.

[Explore 76 annual tests](https://raw.githubusercontent.com/Hamim-Susmit/F1/main/docs/seasons.html) · [Browse 1,172 races](archive/events.csv) · [Archive and methods](archive/README.md) · [Race clock](https://github.com/Hamim-Susmit/F1/actions/workflows/race-clock.yml)

Save the explorer as HTML to use it offline. Select a year and switch between overall improvement and the contribution of lap data.

- **1951–2026** · The richer model beat grid order in 58 of 76 seasons. Each test year trains on earlier seasons only.
- **2026** · Grid MAE was 3.369 positions. The richer model scored 3.108, a gain of 0.261 positions per entry (95% paired interval 0.015 to 0.562). Adding lap features alone contributed 0.036 positions, with an interval spanning zero.
- **2027 onward** · A scheduled workflow checks for Grands Prix and Sprints, records pre-race forecasts, and scores them after results arrive. Publication depends on data and runner availability. No 2027 predictions have been scored yet.

## Should the race model change?

[Phase 3 model comparison](comparison/README.md) · Across 71 Grands Prix in 2024–26, ridge regression had the lowest mean absolute error at 3.144 positions. Its gain over the forest was 0.092, below the required 0.10. No model qualified for promotion. This comparison uses the modern dataset separately from the 76 annual tests.

[Retirement risk and driver effects](reliability/README.md) · In 2026 the annual model estimated 12.8% retirements against 17.9% observed. Updating after earlier rounds raised the estimate to 15.6%. Adding driver effects to the team model did not improve average finishing-order accuracy.

[Monte Carlo race simulation](simulation/README.md) · In 710,000 simulated races, driver-specific retirement risk produced 3.204 positions of mean absolute error against 3.236 for the forest. A common retirement rate scored 3.177. The small differences remain uncertain across races.

## What changed after a pit stop?

[Interactive pit stop explorer](https://raw.githubusercontent.com/Hamim-Susmit/F1/main/docs/stops.html) · [Methods and source coverage](pitlab/README.md) · [Team and driver comparisons](pitlab/summary.csv) · [Adjusted estimates](pitlab/factors.csv)

Across 6,792 matched Grand Prix stops from 2011–2026, drivers gained a median **1.069 seconds per lap** relative to nearby rivals who stayed out. By the end of the fifth lap after the stop they still carried a median **16.59-second cost** relative to continuing at their prior pace difference. The median change was two places lost. These are short-term comparisons. Later stops by rivals can change the result.

In the 2026 Abu Dhabi replay, car 3 switched from soft to medium on lap 14. Its 2.50 seconds stationary and 21.46 seconds in the lane were different from its estimated 16.36-second cost after six laps. It improved by 0.93 seconds per lap relative to two rivals but fell from P2 to P5 over that window.

Open the HTML locally. The explorer retains all 13,303 visits including 174 in Sprints. It labels missing data and separates measured changes from statistical associations. The race clock also analyzes new stops after classification when timing data is available.

## Separate modern replay · 2023–2026

**When should you trust the starting grid?** I tested four ways to rank a field across 71 Grands Prix. A model using recent form beat the grid in 2026, but lost to it in both earlier test seasons. The 2027 experiment records picks before each race so we can see whether that advantage lasts.

[Download the interactive replay](https://raw.githubusercontent.com/Hamim-Susmit/F1/main/docs/index.html) · [2027 race procedure](backtest/README.md#2027-race-weekend) · [Driver predictions](backtest/predictions.csv) · [Metrics](backtest/metrics.json) · [SQL](backtest/warehouse.sql)

Save the HTML file and open it in a browser. Choose **Blind race replay**, set the weight you give the model, and reveal the result. The dashboard runs offline. It has no login or API dependencies.

## How many positions did each method miss?

Mean absolute error in finishing positions, averaged equally across races. Lower is better.

| Test season | Races | Grid | Form | Full model | Adaptive blend |
|---|---:|---:|---:|---:|---:|
| 2024 | 24 | 2.896 | 2.930 | 2.930 | **2.846** |
| 2025 | 24 | **3.344** | 3.399 | 3.386 | 3.365 |
| 2026 | 23 | 3.530 | **3.344** | 3.399 | 3.407 |
| All | 71 | 3.253 | 3.223 | 3.236 | **3.203** |

- **2026** · Form reduced average error by 5.3% against grid order. The full model won 10 races, tied one and lost 12 on error. A few larger wins can outweigh more frequent small losses.
- **Uncertainty** · Across all tests the full model gained 0.016 positions per driver. The paired 95% race bootstrap interval runs from −0.125 to +0.163. The evidence leaves room for either method to win.
- **Podiums** · Replaying historical shocks on top of the grid produced a better overall Brier score (0.0666) than using full-model scores (0.0746). Lower means better probability forecasts.
- **Feature audit** · Removing driver form improved full-model error in all three seasons. Constructor changes, retirements and correlated features complicate interpretation. This is a hypothesis for future testing.
- **2027** · No live results yet. The blend was designed after examining earlier races. Its pooled score is exploratory. The prospective log tracks all four methods separately.

### How much did one race matter?

At Interlagos on 8 November 2026 the grid missed by 5.455 places and the full model by 3.273. That single race accounts for **73% of the net 2026 improvement**. With it excluded, the advantage falls from 0.130 to 0.037 positions. In Miami the same model lost by 0.818 positions. Use the replay to inspect both fields. This sensitivity check keeps the original trained models and removes one race only from scoring.

| Comparison against grid | Mean gain | Paired 95% interval |
|---|---:|---:|
| 2026 form | +0.186 | −0.059 to +0.458 |
| 2026 full | +0.130 | −0.103 to +0.395 |
| All tests, adaptive | +0.049 | −0.029 to +0.133 |

The intervals use the same race bootstrap as the dashboard. All include zero. Keep grid order as the benchmark for the next season.

## Reproduce the study

Use a dedicated Python 3.12 environment from the repository root.

```bash
python -m pip install -r backtest/requirements.txt
python -m backtest.run
python -m unittest backtest.test_lab
python -m http.server 8080 --directory docs --bind 127.0.0.1
```

Visit [the local dashboard](http://127.0.0.1:8080). The snapshot contains 1,904 entries from 93 races in 2023–2026. The first 22 races supply initial training history. [Methods, source notes and limitations](backtest/README.md) explain what is known at prediction time.

The [Grid Lab workflow](.github/workflows/grid-lab.yml) rebuilds the analysis, tests the dashboard and reloads PostgreSQL twice. Monthly and manual builds fetch fresh historical data and flag revisions for review. The original service below runs separately. Its trained artifacts are outside this evaluation.

---

## Original 2026 API and application

### Test the API locally

Use Python 3.11 in a fresh virtual environment. The tests use temporary SQLite data and mocked weather responses. They cover API behavior, feature extraction and input handling. They do not validate season predictions or deployment.

```bash
python -m pip install -r requirements-api-test.txt
python -m pytest -q tests
```

## Installation
```bash
bash setup.sh
```

Or install directly:
```bash
pip install -r requirements.txt
```

## Quick Start
1. Copy the environment template:
   ```bash
   cp .env.example .env
   ```
2. Set `DB_PASSWORD` and `API_KEY` in `.env` before starting the services. The API skips key checks when the key is empty. Predictions require populated database tables and trained model files in `models/`.

   Start the services:
   ```bash
   docker-compose up --build
   ```
3. Open the API:
   - http://localhost:8000/health
4. Open the dashboard:
   - http://localhost:8501

## API Documentation
Base URL: `http://localhost:8000`

| Endpoint | Method | Description | Auth |
| --- | --- | --- | --- |
| `/` | GET | Service info | No |
| `/health` | GET | Health check | No |
| `/metrics` | GET | Prometheus metrics | No |
| `/predict` | POST | Generate predictions | `X-API-Key` |
| `/races/upcoming` | GET | Upcoming races | `X-API-Key` |
| `/model/performance` | GET | Model performance | `X-API-Key` |
| `/drivers` | GET | Driver list | `X-API-Key` |
| `/teams` | GET | Team list | `X-API-Key` |
| `/scenarios/simulate` | POST | Scenario comparison | `X-API-Key` |
| `/update/qualifying` | POST | Update grid | `X-API-Key` |

### Example request
```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -H "X-API-Key: ${API_KEY}" \
  -d '{"race_id": 202601}'
```

## Configuration
Environment variables (see `.env.example`):
- `DATABASE_URL` - PostgreSQL connection string
- `DB_PASSWORD` - database password
- `MODEL_DIR` - directory containing model artifacts
- `FASTF1_CACHE` - FastF1 cache directory
- `OPENWEATHER_API_KEY` - weather API key
- `WEATHER_BASE_URL` - weather API base URL
- `API_KEY` - API authentication key
- `ALLOWED_ORIGINS` - CORS configuration
- `REDIS_URL` - Redis connection string

## Troubleshooting
- **Missing models**: ensure model files are in `MODEL_DIR` (e.g. `xgb_position.joblib`).
- **Database connection errors**: verify `DATABASE_URL` and that PostgreSQL is running.
- **API unauthorized**: set `API_KEY` and include `X-API-Key` in requests.

## Contributing
1. Create a feature branch.
2. Run tests (`pytest`).
3. Submit a pull request with a clear description of changes.
