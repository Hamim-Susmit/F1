# Which model should forecast the next Grand Prix?

**Keep the current forest.** Ridge won on average error, but the gain was too small and uncertain to clear the [decision rules](protocol.md) recorded [before this run](https://github.com/Hamim-Susmit/F1/commit/ed1010a0f2400a8d7b36243e8de5c717230c45b6). None of the four candidates qualified for prospective validation.

| Model | MAE, places ↓ | Pairs ordered correctly ↑ | Podium Brier ↓ | Calibration error ↓ | 80% coverage |
|---|---:|---:|---:|---:|---:|
| Ridge | 3.144 | 78.83% | .0699 | .0116 | 82.99% |
| Current forest | 3.236 | 78.28% | .0748 | .0197 | 82.79% |
| Forest without qualifying weather | 3.242 | 78.25% | .0755 | .0196 | 82.72% |
| XGBoost | 3.244 | 78.16% | .0767 | .0152 | 83.04% |
| Grid order | 3.253 | 77.36% | .0664 | .0177 | 78.77% |
| XGBoost pairwise | 3.283 | 77.64% | .0733 | .0184 | 76.42% |
| LightGBM | 3.290 | 78.04% | .0770 | .0208 | 82.68% |
| Recent driver form | 3.902 | 73.20% | .0954 | .0483 | 75.29% |
| Driver Elo | 4.010 | 72.28% | .0928 | .0462 | 66.92% |

[All metrics and widths](metrics.csv) · [Calibration bins](calibration.csv) · [Race scores](races.csv) · [Driver predictions](predictions.csv)

## What would change the decision?

Ridge saved 0.092 positions versus the forest. The nominal paired 95% interval was +0.018 to +0.165. After allowing for eight comparisons it widened to −0.011 to +0.194. Against grid the gain was 0.108 with an adjusted interval of −0.075 to +0.301. Each comparison needs a gain of at least 0.10 and a positive adjusted lower bound. Grid replay also had the best podium Brier score. Better ordering alone does not guarantee better probabilities.

| Season | Races | Ridge MAE | Forest MAE | Grid MAE |
|---|---:|---:|---:|---:|
| 2024 | 24 | 2.752 | 2.930 | 2.896 |
| 2025 | 24 | 3.358 | 3.386 | 3.344 |
| 2026 | 23 | 3.332 | 3.399 | 3.530 |

The ridge advantage over the forest was largest in 2024. Four races had circuits absent from prior training seasons in this archive. Ridge scored 2.532 there versus 2.820 for the forest. Four observations cannot establish transfer to new tracks. The 2026 split describes time drift and cannot isolate regulation effects.

[Annual results](annual.csv) · [Circuit and period splits](subsets.csv) · [Paired tests](screen.csv)

## Audit the comparison

1. Use the [modern GP snapshot](../backtest/races.csv) only. Fit on 2023 for 2024, then expand training annually through 2025 for 2026. All nine methods cover the same 1,464 driver entries across 71 races with zero missing predictions. This is a retrospective replay using final archived grids. Historical publication timestamps remain unverified.
2. Reuse the [existing pre-race features](../backtest/run.py). Qualifying weather, starting grid and qualifying rank are available to the full models. Driver and team form, circuit gains and team incident frequency update only after earlier races. Recent form uses the last six finishes. Elo starts at 1500 and updates simultaneously against the field with K of 32. The ranker groups by GP. Parameters are fixed. No Phase 2 post-race features enter training for that event.
3. Score provider finish order including retirements. Average errors, concordance, Brier and coverage equally across races. Apply historical grid-slot shocks from training races to raw position scores, or ordinal ranks for Elo and the pairwise model. Use the share of simulated top-three finishes and inclusive 10th–90th percentile ranks. Calibration error weights absolute observed versus predicted differences in five equal-width probability bins by race-balanced bin mass.
4. Bootstrap whole races in matched pairs 20,000 times with seed 42. Use percentile intervals and Bonferroni correction across four candidates and two references. Positive gain favors the challenger. Resampling assumes independent races and may understate season-level dependence.
5. Compare every forest ranking with the existing predictions. Reverse finishing orders and replace statuses from one 2025 cutoff forward, then require identical features and forecasts through that cutoff. This checks outcome leakage in the replay. It cannot detect later source revisions.

## Reproduce on Linux x86-64 with Python 3.12

Run from the repository root.

```sh
python -m pip install -r comparison/requirements.txt
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -m comparison.study
python -m unittest comparison.test_study
git diff --exit-code -- comparison/*.csv
```

Open research includes retirement survival probabilities, hierarchical estimates and prospective testing. No live forecast logic changed.
