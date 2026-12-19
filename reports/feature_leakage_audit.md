# Feature leakage audit

- `id` and targets are excluded from all model inputs.
- No test rows are used for fitting, tuning, feature selection, or evaluation.
- Imputation, scaling, and category encoding are inside each sklearn pipeline and are fit within each CV fold.
- Time, weekend, traffic-weather, peak-hour, and distance-band features are deterministic functions of provided inputs.
- Potential timing risk: traffic, weather, rider rating/experience, and restaurant rating availability at checkout should be confirmed operationally.
- Dataset is randomly split for CV; if rows contain time or rider/customer groups, future validation should use chronological/grouped folds.
