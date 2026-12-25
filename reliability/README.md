# Can earlier races explain retirements and finishing order?

**Keep the current forecast.** Two separate studies replay 71 Grands Prix from 2024 through 2026. The retirement study needs detailed results from F1DB. The finishing-order study matches every entry from the [modern comparison](../comparison/README.md). Neither changes live predictions.

## How often do drivers retire?

| Year | Eligible entries | Recorded exits | Observed | Annual pooled forecast | Updated each round |
|---|---:|---:|---:|---:|---:|
| 2024 | 474 | 50 | 10.55% | 14.33% | 12.20% |
| 2025 | 470 | 51 | 10.85% | 13.36% | 12.50% |
| 2026 | 497 | 89 | 17.91% | 12.78% | 15.64% |

[Distance checkpoints](checkpoints.csv) · [Individual risks and observed reasons](retirements.csv) · [Paired comparisons](scores.csv)

The pooled model reduced race-weighted Brier loss from 0.113844 to 0.113197 versus the field rate. Updating after completed rounds lowered it to 0.112667. The extra gain of 0.000530 had a nominal 95% interval of −0.000286 to +0.001352. Technical risk improved with updates while incident forecasts got slightly worse. We added this variant after seeing 2026 drift. It requires independent testing.

### What counts as an exit?

The [pinned F1DB archive](../backtest/history.py) records 190 exits across 1,441 eligible results. The [reason mapping](models.py) assigns 87 technical, 90 incident and 13 other exits. Include classified drivers with a recorded retirement reason and any DNF. NC alone does not establish a retirement. Exclude DNS, DNP and DSQ. A formation-lap accident coded DNF remains a zero-lap exit. These categories describe recorded reasons. A damaged component can have an underlying cause outside its label.

This is a retrospective eligible-result cohort. The exclusions depend on final status, so these probabilities cannot be applied directly to an announced grid. A car with no recorded exit is treated as surviving to the end, including lapped finishers.

### How the five intervals work

- Fit each year on the previous five completed seasons, starting with 2019–23. Assign exits to fifths of actual winner distance using completed laps. An exit exactly on a boundary enters the next bin, capped at the last. Actual distances are used only to label outcomes. This is an approximation to failure time.
- In each interval count only cars still at risk. The field model adds half a count to each of four outcomes including survival. The pooled model averages driver, constructor and engine supplier estimates, each shrunk toward field rates with 40 prior exposures. New identities fall back to field rates.
- The exploratory update blends each pooled conditional distribution with earlier rounds from the same year using 200 prior exposures. Multiply survival by each conditional exit probability before accumulating cause probabilities. The three cause probabilities plus final survival sum to one. Columns s20 through s100 give survival at each checkpoint. Stage 5 denotes no recorded exit.
- Annual percentages weight entries equally. Brier scores and position errors weight races equally. Resample paired races 20,000 times with seed 42. Intervals are exploratory, unadjusted for multiple tests and may understate dependence within seasons.

## Does adding a driver effect improve finishing order?

| Model | Mean absolute error in places |
|---|---:|
| Ridge benchmark | 3.144 |
| Grid + constructor + constructor-season | 3.227 |
| Existing random forest | 3.236 |
| Grid order | 3.253 |
| Same constructor model + driver | 3.254 |

Adding a driver effect cost 0.028 places on average. The paired interval for improvement spans −0.078 to +0.020. This result concerns predictive value conditional on grid and team. It cannot establish how much of a result a driver caused.

[All 1,464 orders](orders.csv) · [Pre-race coefficient means and standard deviations](effects.csv)

Refit before every GP with completed modern races from 2023 onward. Use the existing grid convention, center at 10.5 and divide by 10. Model finish position with Gaussian noise of fixed SD 5. Independent zero-centered Gaussian priors have SD 10 for intercept and grid slope, and 1.5 positions for driver, constructor and constructor-season effects. Compute the exact Gaussian posterior with a Cholesky solve and rank posterior mean predictions. New effects retain their prior. Negative effects correspond to earlier predicted finishes.

The car term is a constructor-season proxy. It cannot separate upgrades, reliability, driver selection or strategy. The model approximates bounded ranks with continuous outcomes. Its fit updates more often than the frozen annual benchmarks. The paired team-only comparison uses the same update schedule. No hyperparameters were tuned.

## Reproduce

Run from the repository root with the committed comparison predictions and archive.

```sh
python -m pip install -r backtest/requirements.txt
OPENBLAS_NUM_THREADS=1 python -m reliability.models
python -m unittest reliability.test_models
git diff --exit-code -- reliability/*.csv
```
