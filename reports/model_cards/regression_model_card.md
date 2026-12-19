# DeliverIQ Regression model card

- Purpose: checkout-time delivery estimate / low-rating probability.
- Target: `delivery_min`.
- Training rows: 4000.
- Selected model: ANN (TensorFlow Keras).
- Inputs: city, weekday, weather, traffic, vehicle, distance_km, restaurant_prep_min, items, order_hour, rider_rating, rider_experience_months, festival_day, multiple_deliveries, restaurant_rating; identifier and both targets are excluded.
- Preprocessing: fold-local median/mode imputation, one-hot encoding, deterministic calendar and distance features; scaling for neural/linear estimators.
- Evaluation: shuffled five-fold CV on training data. The reported leaderboard score is an estimate, not a test result.
- Limitations: small dataset, missing feature values, uncertain feature availability at prediction time; model associations are not causal.
- Monitoring: track error and calibration by city, traffic, and weather; retrain on recent labeled outcomes.
- Explainability: separate training holdout permutation importance.
