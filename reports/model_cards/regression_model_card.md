# DeliverIQ Regression model card

- Purpose: checkout-time delivery-time estimation.
- Target: `delivery_min`.
- Training rows: 4000.
- Selected model: ANN (TensorFlow Keras).
- Inputs: city, weekday, weather, traffic, vehicle, distance_km, restaurant_prep_min, items, order_hour, rider_rating, rider_experience_months, festival_day, multiple_deliveries, restaurant_rating; identifier and both targets are excluded.
- Preprocessing: fold-local median/mode imputation, one-hot encoding, deterministic calendar and distance features; scaling for neural/linear estimators.
- Evaluation: shuffled five-fold CV on training data. The reported leaderboard score is an estimate, not a test result.
- Limitations: small dataset, missing feature values, uncertain feature availability at prediction time; model associations are not causal.
- Monitoring: track error and calibration by city, traffic, and weather; retrain on recent labeled outcomes.
- Explainability: separate training holdout permutation importance.

## Additional regression experiments

Polynomial regression experiments were added using degree-2 and degree-3 numeric polynomial terms, while categorical one-hot features remain unexpanded. Raw `delivery_min` and `log1p(delivery_min)` target variants are compared with five-fold shuffled KFold. Log-target predictions are inverse-transformed with `expm1` before R², RMSE, and MAE are calculated, so metrics remain in original minutes.

Detailed results: `reports/model_comparison/regression_target_scale_comparison.csv`. Coefficients from raw-target linear, Ridge, polynomial, and polynomial Ridge pipelines are in `reports/model_comparison/regression_coefficients.csv`; interpretation and scaling caveats are in `reports/regression_coefficient_analysis.md`.

These are supplemental experiments. They do not replace the previously selected production model without separate validation and model review.

In this supplemental comparison, degree-2 Polynomial Regression with a `log1p` target achieved mean five-fold R² 0.9356, RMSE 6.08 minutes, and MAE 4.36 minutes after inverse-transforming predictions to original minutes. The raw-target Linear Regression comparison achieved R² 0.9023, RMSE 7.48 minutes, and MAE 5.30 minutes. The previously selected production regression pipeline remains unchanged.
