# Does adding retirement risk improve race forecasts?

**Keep the current forest.** The joint simulator averaged 3.204 positions of error across 71 Grands Prix, a gain of 0.032 over the forest. The [analysis plan](protocol.md) required at least 0.10 and a positive adjusted lower bound. A simpler simulator giving every driver the field retirement rate scored 3.177. Ridge remained the best finishing-order benchmark.

| Method | Position MAE ↓ | Podium Brier ↓ | Calibration error ↓ | 80% coverage | Mean width |
|---|---:|---:|---:|---:|---:|
| Ridge | 3.144 | .06990 | .0116 | 83.0% | 10.05 |
| Common exit risk | 3.177 | .06874 | .0174 | 86.3% | 12.30 |
| Individual exit risk | 3.204 | .06878 | .0132 | 85.2% | 11.87 |
| No exits | 3.211 | .07090 | .0260 | 73.7% | 6.58 |
| Current forest | 3.236 | .07478 | .0197 | 82.8% | 10.20 |
| Grid replay | 3.253 | .06639 | .0177 | 78.8% | 8.34 |

[Predictions for every entrant](predictions.csv) · [Metrics](metrics.csv) · [Calibration](calibration.csv) · [Race scores](races.csv) · [Annual results](annual.csv)

## What changed?

- Adding individual risk to the no-exit simulator improved MAE by 0.007 places. Its adjusted 95% interval spans −0.031 to +0.046. Interval coverage moved closer to 80% but required much wider ranges.
- Compared with common risk, individual risk cost 0.027 places. The adjusted gain interval spans −0.064 to +0.012. These data cannot establish an advantage for customization.
- Against the forest the adjusted MAE gain interval spans −0.095 to +0.160. In 2026 the joint model scored 3.403 versus 3.399 for the forest. The pooled result does not generalize uniformly across years.
- Podium Brier improved by 0.006 versus the forest, with an adjusted interval from −0.0015 to +0.0144. Grid replay still scored better.

The [plan recorded before the run](https://github.com/Hamim-Susmit/F1/commit/85beb1acb0f876c0f3607472dd5d2b177941df0c) uses the same 1,464 evaluation entries as the [modern screen](../comparison/README.md). Weights are equal per race. [Paired intervals](paired.csv) use 20,000 whole-race resamples and Bonferroni adjustment over ten contrasts. Positive gains favor individual risks. Races within a season can be dependent. The retrospective sample remains 71 races regardless of simulation volume.

## How the simulation counts each retirement once

1. Link only identity fields from the [entry crosswalk](../intelligence/entries.csv). Preserve all GP entrants for scoring, including subsequent disqualifications and non-starts. Do not use race results to decide who is in the simulated field. Archived entry lists and grids may include later corrections.
2. Fit pace before every race using earlier GPs from 2023 onward. Require both a finished or lapped status and no F1DB retirement. Drop exits **before** recomputing grid and finish ranks within survivors, then map both ranks to a 1–20 scale. This removes position gains caused solely by others retiring. Historical penalties, traffic and incidents can still affect the remaining order.
3. Estimate partially pooled driver, constructor and constructor-season effects with a grid slope. Use Gaussian prior SD 1.5 for group effects, SD 10 for intercept and scaled slope and a working noise SD of 3. Keep fitted means fixed. Sample one centered historical residual profile per scenario, interpolated by relative grid slot. This preserves shared variation among finishers. No all-entrant finish shocks enter this model.
4. Use the [previous five seasons of reliability data](../reliability/README.md) to form five survival checkpoints per entrant. A single uniform draw determines survival or one exit interval. Each arm shares the same underlying random numbers. Recompute grid slots among simulated survivors, rank them by conditional pace and append exits by descending distance with random ties within each fifth. This simplifies late classified retirements. Exits are sampled independently across cars, so multi-car collisions are not explicitly modeled.
5. Run 10,000 scenarios per GP per arm. Rank by mean finishing position. Report win, podium and top-ten probabilities and 10th–90th percentile positions. The risk column is the input exit probability and exit_share is its realized simulation frequency. The three arms differ only in their hazard curves. The primary seed is 42. [Additional seeds](stability.csv) diagnose Monte Carlo variation separately from race sampling uncertainty.

The risk estimates come from an eligible-result cohort that excludes DNS and DSQ. The simulator forecasts conditional on attempted participation and cannot forecast administrative exclusions. These results are research only.

## Reproduce from the repository root

Use Python 3.12 with the committed inputs. Continuous integration regenerates the primary replay and tests probability conservation, order, single exits and outcome isolation. The optional stability command repeats the study with three seeds.

```sh
python -m pip install -r comparison/requirements.txt
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m simulation.replay
python -m unittest simulation.test_replay
python -m simulation.stability
git diff --exit-code -- simulation/*.csv
```
