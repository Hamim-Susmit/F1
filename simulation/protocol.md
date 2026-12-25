# Joint race replay · analysis plan

Record before running the simulation. This is exploratory research on previously studied outcomes. Keep the deployed model unchanged.

- Freeze the modern benchmark cohort, 2024–26, starting with 2023 order history. Use the previous five seasons of F1DB for retirement hazards as in the annual reliability model. No same-event results in inputs.
- Draw 10,000 scenarios per GP. Estimate driver, constructor and constructor-season effects on order among finishers. Resample whole finisher residual profiles. Sample at most one exit per entrant from the five-stage survival curve. Rank simulated survivors first and exits by distance. Predict by mean simulated rank.
- Compare individual hazards with field-average hazards and zero hazards on common random draws. Compare all three against the saved grid, forest and ridge predictions. Primary metric is race-weighted finish MAE. Report podium Brier, calibration, pair accuracy, empirical 80% interval coverage and width.
- Use 20,000 paired race resamples. Report 95% nominal and simultaneous Bonferroni intervals over five references and two losses. Require a 0.10-position gain with positive adjusted lower bounds against grid and forest to consider further evaluation. Apply the existing calibration safeguards. No retrospective result authorizes promotion.
