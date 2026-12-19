# DeliverIQ: Food Delivery Intelligence Platform

DeliverIQ is a machine learning portfolio project for food delivery operations. It combines delivery-time regression, low-rating classification, and a separate calibrated delivery-promise capability in one reproducible training pipeline and Streamlit dashboard.

## Business problem

Customers and operators need useful delivery-time expectations, early signals of low-rating risk, and checkout promises that account for late-delivery risk. These are distinct questions and use separate estimators:

- **Typical delivery prediction** estimates the expected/typical duration from the regression model.
- **Low-rating probability** estimates the probability of `low_rating=1` from the classifier.
- **Calibrated delivery promise** estimates a conservative q90 duration, then applies a conformal correction. It is a duration from checkout and has empirical population coverage, not a guarantee for an individual order.

## Three ML capabilities

### 1. Delivery-time regression

The selected model is an ANN (TensorFlow/Keras) pipeline. Five-fold shuffled cross-validation reported mean R² **0.9582**, RMSE **4.88 minutes**, and MAE **3.78 minutes**. Candidate families include linear regression, Ridge, Lasso, ElasticNet, decision trees, bagging, random forests, Extra Trees, AdaBoost, HistGradientBoosting, XGBoost, and the Keras ANN.

### 2. Low-rating classification

The selected model is Logistic Regression. Five-fold stratified cross-validation reported ROC-AUC **0.8142** (Gini **0.6283**), accuracy **0.7523**, precision **0.6351**, recall **0.7398**, and F1 **0.6833**. Candidate families include Logistic Regression, decision trees, bagging, random forests, Extra Trees, AdaBoost, HistGradientBoosting, XGBoost, and the Keras ANN.

### 3. 90% Delivery Promise Engine

This independent capability uses a dedicated q90 model, separate proper-training and calibration observations, and one-sided conformal residual calibration. Development-only cross-fitted predictions select a policy; a separate untouched holdout evaluates it. Global, traffic, city, and city × traffic correction strategies are compared at group minima 100/150/200 and calibration targets 90/91/92%.

Current selected policy and holdout result:

| Measure | Holdout result |
| --- | ---: |
| Selected model | HistGradientBoosting q90 |
| Calibration | City-specific conformal, minimum group size 100 |
| Coverage | **90.625%** |
| Within promise / late | **725 / 800** (75 late) |
| Average / median promise | **60.51 / 54.38 minutes** |
| Average buffer over typical q50 estimate | **10.49 minutes** |
| Wilson 95% interval | **88.4%–92.5%** |

These values are empirical performance on one untouched historical holdout. They do not guarantee future coverage. The Jam traffic segment was **88.9% on 90 holdout orders**, which is too small for a firm subgroup conclusion. Traffic-specific calibration raised the Jam point estimate to 95.6% on that holdout, while increasing its average Jam promise from 77.70 to 83.16 minutes; its confidence interval remains wide. The detailed report documents city and city × traffic results and the promise-duration trade-offs.

## System architecture

```mermaid
flowchart LR
    D[Authorized local CSV data] --> L[data_loader.py]
    L --> T[src/train.py]
    T --> R[Regression pipeline]
    T --> C[Classification pipeline]
    T --> P[Promise Engine: q90 + split conformal]
    R --> MR[models/regression]
    C --> MC[models/classification]
    P --> MP[models/promise]
    T --> RP[reports: CV, diagnostics, promise validation]
    MR --> S[Streamlit dashboard]
    MC --> S
    MP --> S
    MR --> I[src/predict.py]
    MC --> I
    I --> O[User prediction CSV]
    MR --> G[src/generate_submission.py]
    MC --> G
    TD[Authorized local competition test CSV] --> G
    G --> SUB[Competition-format submission]
```

The Promise Engine is separate from the competition regression and classification scores. Its artifacts include the quantile model, typical q50 model, calibration settings, metadata, and holdout metrics.

## Dataset

The project expects locally available CSVs with 4,000 labeled training rows, 1,500 test rows, and the organizer's sample-submission schema. Features include city, distance, prep time, item count, order hour, weekday, weather, traffic, rider information, vehicle, festival indicator, multiple deliveries, and restaurant rating. Targets are `delivery_min` and `low_rating`.

Competition data is not included in this repository. See [Data/README.md](Data/README.md) for filenames, placement, and authorized acquisition guidance.

## EDA and feature engineering

The exploratory notebook is [reports/DeliverIQ_EDA.ipynb](reports/DeliverIQ_EDA.ipynb). The shared feature pipeline creates peak-hour, time-of-day, weekend, traffic-weather interaction, and distance-band features. Median/mode imputation, one-hot encoding, and scaling where appropriate are fit within each model pipeline. Histogram gradient boosting uses dense input; sparse estimators use sparse one-hot preprocessing.

## Model evaluation and competition scoring

Regression uses shuffled five-fold KFold; classification uses shuffled five-fold StratifiedKFold. Preprocessing is inside each estimator pipeline so fold validation rows do not fit imputation, encoding, or scaling. Reports contain model comparisons, error analysis, permutation importance, diagnostics, model cards, dependency checks, and leakage notes.

The existing competition score is:

```text
50 * max(0, R²) + 50 * max(0, 2 * ROC_AUC - 1)
```

The saved CV estimate is **79.327** (R² 0.9582, ROC-AUC 0.8142). It is a training-only estimate, not a test-set or leaderboard result. The Promise Engine does not modify this formula.

## Promise Engine methodology and holdout

For q90, quantile regression minimizes pinball loss at τ=0.90. The calibration correction is the finite-sample order statistic of `actual - predicted_q90`, with one-indexed `k=ceil((n_calibration+1)*target)` capped at the calibration sample count. Predictions are clipped to be non-negative. Calibration and future orders are assumed exchangeable; distribution shift can invalidate coverage. Conformal coverage is marginal, and subgroup estimates have additional sampling uncertainty.

The current evaluation preserves an untouched 20% holdout. Model and policy selection occur on development-only cross-fitted results. The report shows the prior cross-fitted result alongside the independent holdout result and compares promise coverage with duration at multiple targets. On this holdout, overall coverage reaches the 90% target by point estimate; the confidence interval includes outcomes below 90%. City and traffic segments do not all meet 90%, and subgroup guarantees are not claimed.

## Application visuals

No Streamlit application screenshots are currently included. The repository contains generated model-validation figures, including the holdout coverage-duration frontier and key subgroup comparisons:

![Promise coverage-duration frontier](reports/figures/promise_frontier.png)

![Promise key subgroup coverage](reports/figures/promise_key_subgroups.png)

## Project structure

```text
DeliverIQ/
├── Data/
│   └── README.md                 # data placement; datasets are not redistributed
├── src/                          # training, preprocessing, evaluation, inference
├── reports/
│   ├── model_comparison/         # CV and promise frontier CSVs
│   ├── model_cards/
│   ├── figures/
│   └── promise_engine_report.md
├── models/
│   ├── regression/
│   ├── classification/
│   └── promise/
├── tests/
├── streamlit_app.py
├── requirements.txt
└── README.md
```

## Technology stack

Python, pandas, NumPy, SciPy, scikit-learn, XGBoost, TensorFlow/Keras, joblib, Matplotlib, Streamlit, and unittest. The active environment used Python 3.14.3, scikit-learn 1.8.0, XGBoost 3.4.1, TensorFlow 2.22.0, and Streamlit 1.68.0; see [reports/dependency_audit.md](reports/dependency_audit.md). The checked-in model artifacts are small (all below 250 KB); the regression ANN uses TensorFlow/Keras at load time.

## Installation

Use Python 3.14 or a compatible Python version and acquire the competition data through an authorized source. Put the three expected CSVs in `Data/raw/` as described in [Data/README.md](Data/README.md). Then install dependencies:

```powershell
python -m pip install -r requirements.txt
```

## Training

```powershell
python src/train.py
```

This runs the existing regression/classification comparisons and fits the separate Promise Engine. It writes model artifacts under `models/` and reports under `reports/`. Training requires the authorized local data files.

To inspect saved model comparison results without retraining:

```powershell
python src/evaluate.py
```

## Inference

For a CSV containing `id` and all 14 model features:

```powershell
python src/predict.py path\to\input.csv path\to\predictions.csv
```

For checkout promise inference, load the saved Promise Engine artifact through `generate_delivery_promise(order_input)` in `src/promise_engine.py`. It returns typical duration, raw q90, calibrated promise, target coverage, calibration scope, and applied correction. It does not retrain at application startup.

## Streamlit application

```powershell
streamlit run streamlit_app.py
```

The dashboard loads saved regression, classification, and Promise Engine artifacts. The Predict tab shows typical time separately from the customer-facing promise; the Performance tab shows holdout coverage, confidence intervals, promise duration trade-offs, and subgroup reliability.

## Competition submission generation

```powershell
python src/generate_submission.py
```

The script loads the saved regression and classifier models plus the authorized local test/sample-submission files. It preserves the expected `id, delivery_min, low_rating` columns, row count, IDs, and order. Generated submissions are private competition outputs and are excluded from version control.

## Limitations and future improvements

- This is a small historical dataset; shuffled validation assumes independent/exchangeable rows.
- Traffic, weather, rider, and restaurant features must be available at checkout for deployed use.
- Overall holdout coverage does not imply coverage for every city or traffic group; Jam has only 90 holdout orders.
- Monitor promise coverage, duration, and late overruns after deployment; use future time-based or grouped validation when timestamps or entity IDs are available.
- The holdout frontier showed one observed policy dominating the selected policy on that partition, but changing the policy from those results would reuse evaluation data. Use a fresh validation sample to reconsider the deployment choice.
- Add genuine application screenshots only after capturing the running dashboard.

## Additional regression and boosting experiments

Supplemental experiments compare linear and polynomial regression (degrees 2 and 3), raw versus `log1p` delivery-time targets, and standardized coefficient interpretations. AdaBoost is tuned separately for regression and classification. XGBoost tuning uses nested outer evaluation folds with an inner validation set for genuine early stopping; preprocessing is fit only on the inner fitting partition.

### Supplemental experiment results

The additional five-fold regression comparison found that degree-2 Polynomial Regression on `log1p(delivery_min)`, inverse-transformed to minutes for evaluation, achieved mean R² **0.9356**, RMSE **6.08 minutes**, and MAE **4.36 minutes**. The raw-target Linear Regression baseline in this supplemental experiment achieved R² **0.9023**, RMSE **7.48 minutes**, and MAE **5.30 minutes**. The previously selected production regression model was not replaced.

Dedicated three-fold boosting tuning selected AdaBoost regression at R² **0.7362**, AdaBoost classification at ROC-AUC **0.7944**, XGBoost regression at R² **0.9436** (RMSE **5.69 minutes**), and XGBoost classification at ROC-AUC **0.8101**. These are supplemental tuning results, not the primary five-fold competition score or a private leaderboard result.

XGBoost early stopping was genuinely executed with an inner `eval_set`, `early_stopping_rounds=25`, and separate untouched outer evaluation folds. All **18/18** fold-level XGBoost runs stopped before their configured maximum estimator count. Best-iteration results are in `reports/model_comparison/xgboost_early_stopping.csv`.

Evidence files:
- [Raw/log and polynomial regression comparison](reports/model_comparison/regression_target_scale_comparison.csv)
- [Regression coefficients](reports/model_comparison/regression_coefficients.csv)
- [Regression coefficient interpretation](reports/regression_coefficient_analysis.md)
- [AdaBoost tuning](reports/model_comparison/adaboost_tuning.csv)
- [XGBoost tuning](reports/model_comparison/xgboost_tuning.csv)
- [XGBoost early-stopping fold results](reports/model_comparison/xgboost_early_stopping.csv)
- [Boosting model analysis](reports/boosting_model_analysis.md)
- [Regression polynomial comparison plot](reports/figures/regression_polynomial_comparison.png)
- [Boosting comparison plot](reports/figures/boosting_model_comparison.png)
- [XGBoost early-stopping plot](reports/figures/xgboost_early_stopping.png)

These results are supplemental training-set cross-validation experiments, not private leaderboard results. The existing selected production models and Promise Engine policy remain unchanged.

To reproduce the additional regression and boosting experiments after placing the authorized training CSV in `Data/raw/`, run:

```powershell
python src/advanced_experiments.py
```

This runs the raw/log and polynomial regression comparison, coefficient extraction, dedicated AdaBoost tuning, and XGBoost tuning with inner-validation early stopping. Use `--skip-xgb` to run the regression and AdaBoost parts only.
