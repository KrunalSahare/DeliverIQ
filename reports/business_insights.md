# Business insights

The five-fold cross-validation score estimate is **79.327** (R² 0.9582; ROC-AUC 0.8142). This is a training-only estimate, not a test or private leaderboard result.

Use prediction uncertainty and operational buffers when promising delivery times. Review errors and low-rating rates by city, traffic, and weather before operational use. Permutation importance describes predictive association, not causation.

## Training cities

| city      | n   | delivery_mean | low_rating_rate |
| --------- | --- | ------------- | --------------- |
| Bengaluru | 766 | 54.6          | 0.39            |
| Delhi     | 811 | 53.57         | 0.38            |
| Hyderabad | 832 | 50.32         | 0.31            |
| Mumbai    | 811 | 53.65         | 0.41            |
| Pune      | 780 | 49.28         | 0.31            |

## Holdout errors

Regression residuals and classification errors are in the accompanying CSVs; diagnostic figures use a separate training-only holdout.
