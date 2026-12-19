# DeliverIQ Promise Engine reliability report

## Business motivation and quantile regression

The point regression estimates typical duration. Checkout promises use q90 quantile regression, trained with pinball loss, which penalizes underprediction more heavily. GradientBoostingRegressor, dense HistGradientBoostingRegressor, and linear QuantileRegressor use fold-local preprocessing.

## Calibration methodology audit

- Every development fold separates proper training rows, calibration rows, and outer prediction rows. The final quantile estimator is fit on development proper-training rows, calibrated on separate development rows, and evaluated on an untouched 20% holdout.
- Model and calibration-strategy selection use development-only cross-fitted predictions. The holdout is not used to fit, calibrate, or select.
- Residuals are `actual - predicted_q90`; the finite-sample correction is the one-indexed kth residual where `k=ceil((n_calibration+1)*target)`, capped at n. Group corrections apply the same rule within each sufficiently large group.
- The serialized quantile model is unchanged after calibration. The separate calibration artifact stores global fallback, scope, target, and group offsets. Unseen or undersized groups fall back globally.
- Split conformal assumes calibration and future orders are exchangeable. Coverage is marginal under that assumption, not a guarantee for an individual order or subgroup.
- The serving policy is selected using development-only cross-fitting: among variants estimated to meet 90%, choose the shortest average promise, then lower q90 pinball loss. The holdout is reserved for independent reporting.

## Previous result

The previous selected QuantileRegressor/global result was 90.0% on 4,000 cross-fitted rows (3,600 within, 400 late), average/median promise 61.77/57.35 minutes, average buffer 11.14 minutes, and Wilson 95% interval 89.0%-90.9%. Its Jam segment was 79.8%, and Bengaluru and Mumbai were below 90%. Since these outcomes also informed strategy selection, that result had selection-optimism risk. It is retained as historical comparison, not independent evidence.

## Independent holdout result

Selected model: **HistGradientBoosting q90**; scope: **city**; group minimum: **100**; target: **90%**. The untouched evaluation partition contains 800 rows; proper training uses 1600 rows and calibration uses 1600 rows.

- Coverage: **90.6%** (Wilson 95% CI 88.4%-92.5%); 725 within promise and 75 late.
- Average/median promise: 60.51/54.38 minutes.
- Average buffer over the held-out typical q50 estimate: 10.49 minutes.
- Mean/median late overrun among late orders: 3.76/2.73 minutes.
- The 90% target is **met** on this holdout. This is an empirical estimate of expected performance, not a future guarantee.

## Coverage-duration frontier on untouched holdout

This table compares global, traffic, city, and city x traffic calibration; group minima 100/150/200; and target levels 90/91/92%. It includes sample size, coverage interval, average/median promise, buffer, and late count. Development-only strategy selection results are in `reports/model_comparison/promise_engine_coverage_frontier.csv`.

On this holdout, global calibration at 90/91/92% produced 92.6%/94.0%/94.4% coverage with average promises 60.31/61.28/61.79 minutes. Traffic calibration at 90% produced 91.5% overall coverage and 95.6% Jam coverage versus 91.1% for global calibration; the Jam average promise rose from 77.70 to 83.16 minutes. Jam holdout n=90 is below 100, so this is an exploratory reliability signal with a wide interval, not a segment guarantee.

On this one holdout, global 90% calibration also had a shorter overall promise and higher overall coverage than the development-selected city policy. The city policy remains the saved choice because the holdout is reserved for evaluation; choosing global from these holdout outcomes would reuse evaluation data for selection. A fresh rolling or external validation should decide whether to change the serving policy.

| model | scope | min_group_n | target_coverage | calibration_group_counts | evaluation_groups_using_global_fallback | n | within_promise | late_orders | coverage | average_promise_min | median_promise_min | mean_late_overrun_min | median_late_overrun_min | average_promise_buffer_min | raw_q90_pinball_loss | calibrated_q90_pinball_loss | coverage_ci95_low | coverage_ci95_high |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| HistGradientBoosting q90 | global | 0.000 | 0.900 | {"__global__": 1600} | 0.000 | 800.000 | 741.000 | 59.000 | 0.926 | 60.308 | 54.575 | 4.564 | 3.703 | 10.287 | 1.194 | 1.198 | 0.906 | 0.942 |
| HistGradientBoosting q90 | global | 0.000 | 0.910 | {"__global__": 1600} | 0.000 | 800.000 | 752.000 | 48.000 | 0.940 | 61.283 | 55.550 | 4.512 | 3.633 | 11.262 | 1.194 | 1.229 | 0.921 | 0.954 |
| HistGradientBoosting q90 | global | 0.000 | 0.920 | {"__global__": 1600} | 0.000 | 800.000 | 755.000 | 45.000 | 0.944 | 61.790 | 56.057 | 4.283 | 3.282 | 11.769 | 1.194 | 1.250 | 0.926 | 0.958 |
| HistGradientBoosting q90 | traffic | 100.000 | 0.900 | {"High": 386, "Jam": 155, "Low": 497, "Medium": 562} | 0.000 | 800.000 | 732.000 | 68.000 | 0.915 | 60.634 | 54.478 | 3.531 | 2.452 | 10.613 | 1.194 | 1.194 | 0.894 | 0.932 |
| HistGradientBoosting q90 | traffic | 100.000 | 0.910 | {"High": 386, "Jam": 155, "Low": 497, "Medium": 562} | 0.000 | 800.000 | 742.000 | 58.000 | 0.927 | 61.206 | 55.031 | 3.515 | 2.553 | 11.185 | 1.194 | 1.206 | 0.907 | 0.943 |
| HistGradientBoosting q90 | traffic | 100.000 | 0.920 | {"High": 386, "Jam": 155, "Low": 497, "Medium": 562} | 0.000 | 800.000 | 747.000 | 53.000 | 0.934 | 61.879 | 55.613 | 3.291 | 2.221 | 11.858 | 1.194 | 1.236 | 0.914 | 0.949 |
| HistGradientBoosting q90 | traffic | 150.000 | 0.900 | {"High": 386, "Jam": 155, "Low": 497, "Medium": 562} | 0.000 | 800.000 | 732.000 | 68.000 | 0.915 | 60.634 | 54.478 | 3.531 | 2.452 | 10.613 | 1.194 | 1.194 | 0.894 | 0.932 |
| HistGradientBoosting q90 | traffic | 150.000 | 0.910 | {"High": 386, "Jam": 155, "Low": 497, "Medium": 562} | 0.000 | 800.000 | 742.000 | 58.000 | 0.927 | 61.206 | 55.031 | 3.515 | 2.553 | 11.185 | 1.194 | 1.206 | 0.907 | 0.943 |
| HistGradientBoosting q90 | traffic | 150.000 | 0.920 | {"High": 386, "Jam": 155, "Low": 497, "Medium": 562} | 0.000 | 800.000 | 747.000 | 53.000 | 0.934 | 61.879 | 55.613 | 3.291 | 2.221 | 11.858 | 1.194 | 1.236 | 0.914 | 0.949 |
| HistGradientBoosting q90 | traffic | 200.000 | 0.900 | {"High": 386, "Jam": 155, "Low": 497, "Medium": 562} | 1.000 | 800.000 | 728.000 | 72.000 | 0.910 | 60.020 | 54.309 | 3.735 | 2.484 | 9.999 | 1.194 | 1.168 | 0.888 | 0.928 |
| HistGradientBoosting q90 | traffic | 200.000 | 0.910 | {"High": 386, "Jam": 155, "Low": 497, "Medium": 562} | 1.000 | 800.000 | 739.000 | 61.000 | 0.924 | 60.620 | 54.828 | 3.749 | 2.511 | 10.599 | 1.194 | 1.178 | 0.903 | 0.940 |
| HistGradientBoosting q90 | traffic | 200.000 | 0.920 | {"High": 386, "Jam": 155, "Low": 497, "Medium": 562} | 1.000 | 800.000 | 743.000 | 57.000 | 0.929 | 60.993 | 55.082 | 3.615 | 2.221 | 10.972 | 1.194 | 1.187 | 0.909 | 0.945 |
| HistGradientBoosting q90 | city | 100.000 | 0.900 | {"Bengaluru": 285, "Delhi": 314, "Hyderabad": 324, "Mumbai": 336, "Pune": 341} | 0.000 | 800.000 | 725.000 | 75.000 | 0.906 | 60.509 | 54.376 | 3.758 | 2.726 | 10.488 | 1.194 | 1.233 | 0.884 | 0.925 |
| HistGradientBoosting q90 | city | 100.000 | 0.910 | {"Bengaluru": 285, "Delhi": 314, "Hyderabad": 324, "Mumbai": 336, "Pune": 341} | 0.000 | 800.000 | 735.000 | 65.000 | 0.919 | 60.995 | 55.111 | 3.829 | 2.587 | 10.974 | 1.194 | 1.241 | 0.898 | 0.936 |
| HistGradientBoosting q90 | city | 100.000 | 0.920 | {"Bengaluru": 285, "Delhi": 314, "Hyderabad": 324, "Mumbai": 336, "Pune": 341} | 0.000 | 800.000 | 746.000 | 54.000 | 0.932 | 61.633 | 55.609 | 3.975 | 2.658 | 11.612 | 1.194 | 1.262 | 0.913 | 0.948 |
| HistGradientBoosting q90 | city | 150.000 | 0.900 | {"Bengaluru": 285, "Delhi": 314, "Hyderabad": 324, "Mumbai": 336, "Pune": 341} | 0.000 | 800.000 | 725.000 | 75.000 | 0.906 | 60.509 | 54.376 | 3.758 | 2.726 | 10.488 | 1.194 | 1.233 | 0.884 | 0.925 |
| HistGradientBoosting q90 | city | 150.000 | 0.910 | {"Bengaluru": 285, "Delhi": 314, "Hyderabad": 324, "Mumbai": 336, "Pune": 341} | 0.000 | 800.000 | 735.000 | 65.000 | 0.919 | 60.995 | 55.111 | 3.829 | 2.587 | 10.974 | 1.194 | 1.241 | 0.898 | 0.936 |
| HistGradientBoosting q90 | city | 150.000 | 0.920 | {"Bengaluru": 285, "Delhi": 314, "Hyderabad": 324, "Mumbai": 336, "Pune": 341} | 0.000 | 800.000 | 746.000 | 54.000 | 0.932 | 61.633 | 55.609 | 3.975 | 2.658 | 11.612 | 1.194 | 1.262 | 0.913 | 0.948 |
| HistGradientBoosting q90 | city | 200.000 | 0.900 | {"Bengaluru": 285, "Delhi": 314, "Hyderabad": 324, "Mumbai": 336, "Pune": 341} | 0.000 | 800.000 | 725.000 | 75.000 | 0.906 | 60.509 | 54.376 | 3.758 | 2.726 | 10.488 | 1.194 | 1.233 | 0.884 | 0.925 |
| HistGradientBoosting q90 | city | 200.000 | 0.910 | {"Bengaluru": 285, "Delhi": 314, "Hyderabad": 324, "Mumbai": 336, "Pune": 341} | 0.000 | 800.000 | 735.000 | 65.000 | 0.919 | 60.995 | 55.111 | 3.829 | 2.587 | 10.974 | 1.194 | 1.241 | 0.898 | 0.936 |
| HistGradientBoosting q90 | city | 200.000 | 0.920 | {"Bengaluru": 285, "Delhi": 314, "Hyderabad": 324, "Mumbai": 336, "Pune": 341} | 0.000 | 800.000 | 746.000 | 54.000 | 0.932 | 61.633 | 55.609 | 3.975 | 2.658 | 11.612 | 1.194 | 1.262 | 0.913 | 0.948 |
| HistGradientBoosting q90 | city_x_traffic | 100.000 | 0.900 | {"Bengaluru \u00d7 High": 62, "Bengaluru \u00d7 Jam": 21, "Bengaluru \u00d7 Low": 90, "Bengaluru \u00d7 Medium": 112, "Delhi \u00d7 High": 86, "Delhi \u00d7 Jam": 34, "Delhi \u00d7 Low": 95, "Delhi \u00d7 Medium": 99, "Hyderabad \u00d7 High": 81, "Hyderabad \u00d7 Jam": 39, "Hyderabad \u00d7 Low": 80, "Hyderabad \u00d7 Medium": 124, "Mumbai \u00d7 High": 87, "Mumbai \u00d7 Jam": 25, "Mumbai \u00d7 Low": 112, "Mumbai \u00d7 Medium": 112, "Pune \u00d7 High": 70, "Pune \u00d7 Jam": 36, "Pune \u00d7 Low": 120, "Pune \u00d7 Medium": 115} | 14.000 | 800.000 | 727.000 | 73.000 | 0.909 | 59.855 | 53.777 | 4.066 | 2.966 | 9.834 | 1.194 | 1.187 | 0.887 | 0.927 |
| HistGradientBoosting q90 | city_x_traffic | 100.000 | 0.910 | {"Bengaluru \u00d7 High": 62, "Bengaluru \u00d7 Jam": 21, "Bengaluru \u00d7 Low": 90, "Bengaluru \u00d7 Medium": 112, "Delhi \u00d7 High": 86, "Delhi \u00d7 Jam": 34, "Delhi \u00d7 Low": 95, "Delhi \u00d7 Medium": 99, "Hyderabad \u00d7 High": 81, "Hyderabad \u00d7 Jam": 39, "Hyderabad \u00d7 Low": 80, "Hyderabad \u00d7 Medium": 124, "Mumbai \u00d7 High": 87, "Mumbai \u00d7 Jam": 25, "Mumbai \u00d7 Low": 112, "Mumbai \u00d7 Medium": 112, "Pune \u00d7 High": 70, "Pune \u00d7 Jam": 36, "Pune \u00d7 Low": 120, "Pune \u00d7 Medium": 115} | 14.000 | 800.000 | 738.000 | 62.000 | 0.922 | 60.542 | 54.736 | 4.058 | 2.668 | 10.521 | 1.194 | 1.199 | 0.902 | 0.939 |
| HistGradientBoosting q90 | city_x_traffic | 100.000 | 0.920 | {"Bengaluru \u00d7 High": 62, "Bengaluru \u00d7 Jam": 21, "Bengaluru \u00d7 Low": 90, "Bengaluru \u00d7 Medium": 112, "Delhi \u00d7 High": 86, "Delhi \u00d7 Jam": 34, "Delhi \u00d7 Low": 95, "Delhi \u00d7 Medium": 99, "Hyderabad \u00d7 High": 81, "Hyderabad \u00d7 Jam": 39, "Hyderabad \u00d7 Low": 80, "Hyderabad \u00d7 Medium": 124, "Mumbai \u00d7 High": 87, "Mumbai \u00d7 Jam": 25, "Mumbai \u00d7 Low": 112, "Mumbai \u00d7 Medium": 112, "Pune \u00d7 High": 70, "Pune \u00d7 Jam": 36, "Pune \u00d7 Low": 120, "Pune \u00d7 Medium": 115} | 14.000 | 800.000 | 741.000 | 59.000 | 0.926 | 60.967 | 55.175 | 3.854 | 2.748 | 10.946 | 1.194 | 1.211 | 0.906 | 0.942 |
| HistGradientBoosting q90 | city_x_traffic | 150.000 | 0.900 | {"Bengaluru \u00d7 High": 62, "Bengaluru \u00d7 Jam": 21, "Bengaluru \u00d7 Low": 90, "Bengaluru \u00d7 Medium": 112, "Delhi \u00d7 High": 86, "Delhi \u00d7 Jam": 34, "Delhi \u00d7 Low": 95, "Delhi \u00d7 Medium": 99, "Hyderabad \u00d7 High": 81, "Hyderabad \u00d7 Jam": 39, "Hyderabad \u00d7 Low": 80, "Hyderabad \u00d7 Medium": 124, "Mumbai \u00d7 High": 87, "Mumbai \u00d7 Jam": 25, "Mumbai \u00d7 Low": 112, "Mumbai \u00d7 Medium": 112, "Pune \u00d7 High": 70, "Pune \u00d7 Jam": 36, "Pune \u00d7 Low": 120, "Pune \u00d7 Medium": 115} | 20.000 | 800.000 | 741.000 | 59.000 | 0.926 | 60.308 | 54.575 | 4.564 | 3.703 | 10.287 | 1.194 | 1.198 | 0.906 | 0.942 |
| HistGradientBoosting q90 | city_x_traffic | 150.000 | 0.910 | {"Bengaluru \u00d7 High": 62, "Bengaluru \u00d7 Jam": 21, "Bengaluru \u00d7 Low": 90, "Bengaluru \u00d7 Medium": 112, "Delhi \u00d7 High": 86, "Delhi \u00d7 Jam": 34, "Delhi \u00d7 Low": 95, "Delhi \u00d7 Medium": 99, "Hyderabad \u00d7 High": 81, "Hyderabad \u00d7 Jam": 39, "Hyderabad \u00d7 Low": 80, "Hyderabad \u00d7 Medium": 124, "Mumbai \u00d7 High": 87, "Mumbai \u00d7 Jam": 25, "Mumbai \u00d7 Low": 112, "Mumbai \u00d7 Medium": 112, "Pune \u00d7 High": 70, "Pune \u00d7 Jam": 36, "Pune \u00d7 Low": 120, "Pune \u00d7 Medium": 115} | 20.000 | 800.000 | 752.000 | 48.000 | 0.940 | 61.283 | 55.550 | 4.512 | 3.633 | 11.262 | 1.194 | 1.229 | 0.921 | 0.954 |
| HistGradientBoosting q90 | city_x_traffic | 150.000 | 0.920 | {"Bengaluru \u00d7 High": 62, "Bengaluru \u00d7 Jam": 21, "Bengaluru \u00d7 Low": 90, "Bengaluru \u00d7 Medium": 112, "Delhi \u00d7 High": 86, "Delhi \u00d7 Jam": 34, "Delhi \u00d7 Low": 95, "Delhi \u00d7 Medium": 99, "Hyderabad \u00d7 High": 81, "Hyderabad \u00d7 Jam": 39, "Hyderabad \u00d7 Low": 80, "Hyderabad \u00d7 Medium": 124, "Mumbai \u00d7 High": 87, "Mumbai \u00d7 Jam": 25, "Mumbai \u00d7 Low": 112, "Mumbai \u00d7 Medium": 112, "Pune \u00d7 High": 70, "Pune \u00d7 Jam": 36, "Pune \u00d7 Low": 120, "Pune \u00d7 Medium": 115} | 20.000 | 800.000 | 755.000 | 45.000 | 0.944 | 61.790 | 56.057 | 4.283 | 3.282 | 11.769 | 1.194 | 1.250 | 0.926 | 0.958 |
| HistGradientBoosting q90 | city_x_traffic | 200.000 | 0.900 | {"Bengaluru \u00d7 High": 62, "Bengaluru \u00d7 Jam": 21, "Bengaluru \u00d7 Low": 90, "Bengaluru \u00d7 Medium": 112, "Delhi \u00d7 High": 86, "Delhi \u00d7 Jam": 34, "Delhi \u00d7 Low": 95, "Delhi \u00d7 Medium": 99, "Hyderabad \u00d7 High": 81, "Hyderabad \u00d7 Jam": 39, "Hyderabad \u00d7 Low": 80, "Hyderabad \u00d7 Medium": 124, "Mumbai \u00d7 High": 87, "Mumbai \u00d7 Jam": 25, "Mumbai \u00d7 Low": 112, "Mumbai \u00d7 Medium": 112, "Pune \u00d7 High": 70, "Pune \u00d7 Jam": 36, "Pune \u00d7 Low": 120, "Pune \u00d7 Medium": 115} | 20.000 | 800.000 | 741.000 | 59.000 | 0.926 | 60.308 | 54.575 | 4.564 | 3.703 | 10.287 | 1.194 | 1.198 | 0.906 | 0.942 |
| HistGradientBoosting q90 | city_x_traffic | 200.000 | 0.910 | {"Bengaluru \u00d7 High": 62, "Bengaluru \u00d7 Jam": 21, "Bengaluru \u00d7 Low": 90, "Bengaluru \u00d7 Medium": 112, "Delhi \u00d7 High": 86, "Delhi \u00d7 Jam": 34, "Delhi \u00d7 Low": 95, "Delhi \u00d7 Medium": 99, "Hyderabad \u00d7 High": 81, "Hyderabad \u00d7 Jam": 39, "Hyderabad \u00d7 Low": 80, "Hyderabad \u00d7 Medium": 124, "Mumbai \u00d7 High": 87, "Mumbai \u00d7 Jam": 25, "Mumbai \u00d7 Low": 112, "Mumbai \u00d7 Medium": 112, "Pune \u00d7 High": 70, "Pune \u00d7 Jam": 36, "Pune \u00d7 Low": 120, "Pune \u00d7 Medium": 115} | 20.000 | 800.000 | 752.000 | 48.000 | 0.940 | 61.283 | 55.550 | 4.512 | 3.633 | 11.262 | 1.194 | 1.229 | 0.921 | 0.954 |
| HistGradientBoosting q90 | city_x_traffic | 200.000 | 0.920 | {"Bengaluru \u00d7 High": 62, "Bengaluru \u00d7 Jam": 21, "Bengaluru \u00d7 Low": 90, "Bengaluru \u00d7 Medium": 112, "Delhi \u00d7 High": 86, "Delhi \u00d7 Jam": 34, "Delhi \u00d7 Low": 95, "Delhi \u00d7 Medium": 99, "Hyderabad \u00d7 High": 81, "Hyderabad \u00d7 Jam": 39, "Hyderabad \u00d7 Low": 80, "Hyderabad \u00d7 Medium": 124, "Mumbai \u00d7 High": 87, "Mumbai \u00d7 Jam": 25, "Mumbai \u00d7 Low": 112, "Mumbai \u00d7 Medium": 112, "Pune \u00d7 High": 70, "Pune \u00d7 Jam": 36, "Pune \u00d7 Low": 120, "Pune \u00d7 Medium": 115} | 20.000 | 800.000 | 755.000 | 45.000 | 0.944 | 61.790 | 56.057 | 4.283 | 3.282 | 11.769 | 1.194 | 1.250 | 0.926 | 0.958 |

## Segment reliability for selected policy

Wilson 95% intervals are shown. Samples below n=100 are flagged as insufficient for subgroup conclusions.

| segment | value | n | coverage | coverage_ci95_low | coverage_ci95_high | average_promise_min | status |
| --- | --- | --- | --- | --- | --- | --- | --- |
| city | Bengaluru | 153.000 | 0.954 | 0.909 | 0.978 | 64.187 | at/above target |
| city | Delhi | 172.000 | 0.942 | 0.896 | 0.968 | 61.174 | at/above target |
| city | Hyderabad | 176.000 | 0.841 | 0.780 | 0.888 | 58.636 | below target |
| city | Mumbai | 158.000 | 0.937 | 0.887 | 0.965 | 62.613 | at/above target |
| city | Pune | 141.000 | 0.858 | 0.791 | 0.906 | 55.688 | below target |
| traffic | High | 208.000 | 0.851 | 0.796 | 0.893 | 61.585 | below target |
| traffic | Jam | 90.000 | 0.889 | 0.807 | 0.939 | 77.570 | insufficient sample (n < 100) |
| traffic | Low | 234.000 | 0.957 | 0.923 | 0.977 | 56.281 | at/above target |
| traffic | Medium | 268.000 | 0.910 | 0.870 | 0.939 | 57.637 | at/above target |
| weather | Clear | 352.000 | 0.915 | 0.881 | 0.940 | 59.940 | at/above target |
| weather | Cloudy | 204.000 | 0.931 | 0.888 | 0.959 | 59.259 | at/above target |
| weather | Fog | 56.000 | 0.911 | 0.807 | 0.961 | 61.246 | insufficient sample (n < 100) |
| weather | Rain | 141.000 | 0.894 | 0.832 | 0.934 | 64.184 | below target |
| weather | Storm | 25.000 | 0.680 | 0.484 | 0.828 | 64.056 | insufficient sample (n < 100) |
| weather | nan | 22.000 | 0.864 | 0.667 | 0.953 | 51.755 | insufficient sample (n < 100) |
| vehicle | bicycle | 52.000 | 0.846 | 0.725 | 0.920 | 74.157 | insufficient sample (n < 100) |
| vehicle | e-bike | 106.000 | 0.868 | 0.790 | 0.920 | 57.724 | below target |
| vehicle | motorbike | 364.000 | 0.945 | 0.917 | 0.964 | 59.601 | at/above target |
| vehicle | scooter | 278.000 | 0.881 | 0.838 | 0.914 | 60.207 | below target |
| order_hour | 8 | 55.000 | 0.891 | 0.782 | 0.949 | 60.910 | insufficient sample (n < 100) |
| order_hour | 9 | 52.000 | 0.942 | 0.844 | 0.980 | 61.990 | insufficient sample (n < 100) |
| order_hour | 10 | 32.000 | 0.969 | 0.843 | 0.994 | 51.592 | insufficient sample (n < 100) |
| order_hour | 11 | 65.000 | 0.954 | 0.873 | 0.984 | 58.290 | insufficient sample (n < 100) |
| order_hour | 12 | 47.000 | 0.957 | 0.858 | 0.988 | 58.530 | insufficient sample (n < 100) |
| order_hour | 13 | 57.000 | 0.772 | 0.648 | 0.862 | 62.223 | insufficient sample (n < 100) |
| order_hour | 14 | 57.000 | 0.895 | 0.789 | 0.951 | 56.534 | insufficient sample (n < 100) |
| order_hour | 15 | 39.000 | 0.949 | 0.831 | 0.986 | 67.309 | insufficient sample (n < 100) |
| order_hour | 16 | 42.000 | 0.905 | 0.779 | 0.962 | 62.984 | insufficient sample (n < 100) |
| order_hour | 17 | 35.000 | 0.886 | 0.740 | 0.955 | 58.439 | insufficient sample (n < 100) |
| order_hour | 18 | 44.000 | 0.932 | 0.818 | 0.977 | 58.885 | insufficient sample (n < 100) |
| order_hour | 19 | 50.000 | 0.980 | 0.895 | 0.996 | 59.823 | insufficient sample (n < 100) |
| order_hour | 20 | 67.000 | 0.851 | 0.747 | 0.917 | 60.876 | insufficient sample (n < 100) |
| order_hour | 21 | 57.000 | 0.860 | 0.747 | 0.927 | 65.866 | insufficient sample (n < 100) |
| order_hour | 22 | 45.000 | 0.844 | 0.712 | 0.923 | 61.606 | insufficient sample (n < 100) |
| order_hour | 23 | 56.000 | 0.964 | 0.879 | 0.990 | 60.194 | insufficient sample (n < 100) |

### Key group comparison at a 90% target

This table compares global calibration and configurations with a 100-row group minimum on the same independent holdout.

| scope | min_group_n | target_coverage | segment | value | n | coverage | coverage_ci95_low | coverage_ci95_high | average_promise_min | status |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| global | 0.000 | 0.900 | city | Bengaluru | 153.000 | 0.915 | 0.860 | 0.950 | 61.853 | at/above target |
| global | 0.000 | 0.900 | city | Mumbai | 158.000 | 0.905 | 0.849 | 0.942 | 59.963 | at/above target |
| global | 0.000 | 0.900 | traffic | Jam | 90.000 | 0.911 | 0.834 | 0.954 | 77.702 | insufficient sample (n < 100) |
| global | 0.000 | 0.900 | city_x_traffic | Bengaluru × Jam | 9.000 | 0.889 | 0.565 | 0.980 | 86.626 | insufficient sample (n < 100) |
| global | 0.000 | 0.900 | city_x_traffic | Delhi × Jam | 21.000 | 0.952 | 0.773 | 0.992 | 74.464 | insufficient sample (n < 100) |
| global | 0.000 | 0.900 | city_x_traffic | Hyderabad × Jam | 21.000 | 0.905 | 0.711 | 0.973 | 80.522 | insufficient sample (n < 100) |
| global | 0.000 | 0.900 | city_x_traffic | Mumbai × Jam | 19.000 | 0.789 | 0.567 | 0.915 | 78.595 | insufficient sample (n < 100) |
| global | 0.000 | 0.900 | city_x_traffic | Pune × Jam | 20.000 | 1.000 | 0.839 | 1.000 | 73.278 | insufficient sample (n < 100) |
| traffic | 100.000 | 0.900 | city | Bengaluru | 153.000 | 0.895 | 0.837 | 0.935 | 61.771 | below target |
| traffic | 100.000 | 0.900 | city | Mumbai | 158.000 | 0.905 | 0.849 | 0.942 | 60.426 | at/above target |
| traffic | 100.000 | 0.900 | traffic | Jam | 90.000 | 0.956 | 0.891 | 0.983 | 83.156 | insufficient sample (n < 100) |
| traffic | 100.000 | 0.900 | city_x_traffic | Bengaluru × Jam | 9.000 | 1.000 | 0.701 | 1.000 | 92.080 | insufficient sample (n < 100) |
| traffic | 100.000 | 0.900 | city_x_traffic | Delhi × Jam | 21.000 | 0.952 | 0.773 | 0.992 | 79.918 | insufficient sample (n < 100) |
| traffic | 100.000 | 0.900 | city_x_traffic | Hyderabad × Jam | 21.000 | 0.952 | 0.773 | 0.992 | 85.976 | insufficient sample (n < 100) |
| traffic | 100.000 | 0.900 | city_x_traffic | Mumbai × Jam | 19.000 | 0.895 | 0.686 | 0.971 | 84.050 | insufficient sample (n < 100) |
| traffic | 100.000 | 0.900 | city_x_traffic | Pune × Jam | 20.000 | 1.000 | 0.839 | 1.000 | 78.732 | insufficient sample (n < 100) |
| city | 100.000 | 0.900 | city | Bengaluru | 153.000 | 0.954 | 0.909 | 0.978 | 64.187 | at/above target |
| city | 100.000 | 0.900 | city | Mumbai | 158.000 | 0.937 | 0.887 | 0.965 | 62.613 | at/above target |
| city | 100.000 | 0.900 | traffic | Jam | 90.000 | 0.889 | 0.807 | 0.939 | 77.570 | insufficient sample (n < 100) |
| city | 100.000 | 0.900 | city_x_traffic | Bengaluru × Jam | 9.000 | 1.000 | 0.701 | 1.000 | 88.960 | insufficient sample (n < 100) |
| city | 100.000 | 0.900 | city_x_traffic | Delhi × Jam | 21.000 | 0.952 | 0.773 | 0.992 | 75.967 | insufficient sample (n < 100) |
| city | 100.000 | 0.900 | city_x_traffic | Hyderabad × Jam | 21.000 | 0.857 | 0.654 | 0.950 | 78.233 | insufficient sample (n < 100) |
| city | 100.000 | 0.900 | city_x_traffic | Mumbai × Jam | 19.000 | 0.842 | 0.624 | 0.945 | 81.245 | insufficient sample (n < 100) |
| city | 100.000 | 0.900 | city_x_traffic | Pune × Jam | 20.000 | 0.850 | 0.640 | 0.948 | 69.939 | insufficient sample (n < 100) |
| city_x_traffic | 100.000 | 0.900 | city | Bengaluru | 153.000 | 0.915 | 0.860 | 0.950 | 62.093 | at/above target |
| city_x_traffic | 100.000 | 0.900 | city | Mumbai | 158.000 | 0.905 | 0.849 | 0.942 | 60.544 | at/above target |
| city_x_traffic | 100.000 | 0.900 | traffic | Jam | 90.000 | 0.911 | 0.834 | 0.954 | 77.702 | insufficient sample (n < 100) |
| city_x_traffic | 100.000 | 0.900 | city_x_traffic | Bengaluru × Jam | 9.000 | 0.889 | 0.565 | 0.980 | 86.626 | insufficient sample (n < 100) |
| city_x_traffic | 100.000 | 0.900 | city_x_traffic | Delhi × Jam | 21.000 | 0.952 | 0.773 | 0.992 | 74.464 | insufficient sample (n < 100) |
| city_x_traffic | 100.000 | 0.900 | city_x_traffic | Hyderabad × Jam | 21.000 | 0.905 | 0.711 | 0.973 | 80.522 | insufficient sample (n < 100) |
| city_x_traffic | 100.000 | 0.900 | city_x_traffic | Mumbai × Jam | 19.000 | 0.789 | 0.567 | 0.915 | 78.595 | insufficient sample (n < 100) |
| city_x_traffic | 100.000 | 0.900 | city_x_traffic | Pune × Jam | 20.000 | 1.000 | 0.839 | 1.000 | 73.278 | insufficient sample (n < 100) |

## Group calibration findings

Traffic Jam and city x traffic calibration cells may not reach the minimum sample counts; they then use the global correction. City groups generally provide more calibration observations. The holdout frontier measures whether available group corrections improve reliability and reports their promise-duration cost. Point estimates do not establish subgroup guarantees, especially where intervals are wide.

## Limitations

- Higher calibration targets can increase promise duration without guaranteeing the same increase in future coverage.
- The holdout is one finite sample. Continue monitoring overall and segment coverage, duration, and overruns.
- Shuffled splits assume exchangeability; temporal or rider/customer dependence could violate this assumption. No verified chronological split is available.
- Checkout availability of traffic, weather, rider, and restaurant inputs must be confirmed.
