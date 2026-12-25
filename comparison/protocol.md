# Model selection protocol · 24 December 2026

Freeze these criteria before running the new candidates. The existing 2024–26 GP results are public and have already been studied. Use those seasons for retrospective screening only. Start with 2023 training data, expand annually, update historical features after each completed GP and use qualifying weather and starting order. Use identical entrants and provider finishing order including retirements.

Primary candidate family — standardized ridge, XGBoost regression, LightGBM regression and a pairwise XGBoost ranker. No tuning on evaluation races. Compare against both starting order and the existing full random forest. Recent form, driver Elo and feature removal are diagnostics.

- Primary score is mean absolute finishing position error averaged equally across races. Require a reduction of at least 0.10 places against each reference and positive lower bounds from paired race resampling. Show nominal 95% and Bonferroni simultaneous 95% intervals across eight contrasts.
- Require complete paired predictions, at least 60 races, and no increase above 0.005 in podium Brier score or 0.01 in five-bin expected calibration error relative to the forest. Choose the lowest eligible MAE. Report pair ordering accuracy and empirical 80% interval coverage separately.
- Retain the forest unless a screened candidate subsequently passes the same thresholds on at least 40 new, timestamped GP forecasts starting no earlier than 2027. Freeze one candidate before collecting that sample. Review missing events and material regulation changes manually. No automated deployment.
