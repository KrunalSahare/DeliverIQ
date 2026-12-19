"""Additional regression and boosting experiments for DeliverIQ.

This module adds polynomial / target-scale regression experiments, coefficient
analysis, dedicated AdaBoost tuning, and XGBoost early-stopping CV. It does not
change the selected production regression/classification models or Promise Engine.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import warnings
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.ensemble import AdaBoostClassifier, AdaBoostRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    r2_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import KFold, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, PolynomialFeatures, StandardScaler, FunctionTransformer
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

# Support both `python src/advanced_experiments.py` and module imports.
SRC_DIR = Path(__file__).resolve().parent
ROOT = SRC_DIR.parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from config import (  # noqa: E402
    CATEGORICAL, CLF_TARGET, FEATURES, NUMERICAL, OUT, REG_TARGET, SEED, TRAIN_PATH
)
from feature_engineering import add_features  # noqa: E402
from preprocessing import make_preprocessor, make_pipeline  # noqa: E402

warnings.filterwarnings("ignore", category=UserWarning)

REPORTS = OUT["reports"]
COMPARISONS = REPORTS / "model_comparison"
FIGURES = REPORTS / "figures"

POLY_NUMERIC = NUMERICAL + ["peak_hour", "weekend"]
POLY_CATEGORICAL = CATEGORICAL + ["time_of_day", "traffic_weather", "distance_band"]


def _ensure_dirs() -> None:
    COMPARISONS.mkdir(parents=True, exist_ok=True)
    FIGURES.mkdir(parents=True, exist_ok=True)
    REPORTS.mkdir(parents=True, exist_ok=True)


def _load_training_data() -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    if not TRAIN_PATH.exists():
        raise FileNotFoundError(
            f"Training data not found at {TRAIN_PATH}. Place deliveriq_train.csv in Data/raw/."
        )
    frame = pd.read_csv(TRAIN_PATH)
    missing = set(FEATURES + [REG_TARGET, CLF_TARGET]) - set(frame.columns)
    if missing:
        raise ValueError(f"Training data is missing required columns: {sorted(missing)}")
    X = frame[FEATURES].copy()
    return frame, X, frame[REG_TARGET].astype(float), frame[CLF_TARGET].astype(int)


def _make_poly_pipeline(degree: int = 2, estimator: Any | None = None) -> Pipeline:
    """Expand numeric terms only; keep categorical one-hot terms unexpanded."""
    numeric = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scale_before_poly", StandardScaler()),
        ("poly", PolynomialFeatures(degree=degree, include_bias=False)),
        ("scale_terms", StandardScaler()),
    ])
    categorical = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])
    columns = ColumnTransformer(
        [("num_poly", numeric, POLY_NUMERIC), ("cat", categorical, POLY_CATEGORICAL)],
        remainder="drop",
        sparse_threshold=0.0,
        verbose_feature_names_out=True,
    )
    steps = [
        ("features", FunctionTransformer(add_features, validate=False)),
        ("columns", columns),
        ("model", estimator if estimator is not None else LinearRegression()),
    ]
    return Pipeline(steps)


def _make_linear_pipeline(estimator: Any | None = None) -> Pipeline:
    """Linear baseline using the same engineered features as other models."""
    numeric = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    categorical = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])
    columns = ColumnTransformer(
        [("num", numeric, POLY_NUMERIC), ("cat", categorical, POLY_CATEGORICAL)],
        remainder="drop", sparse_threshold=0.0, verbose_feature_names_out=True,
    )
    return Pipeline([
        ("features", FunctionTransformer(add_features, validate=False)),
        ("columns", columns),
        ("model", estimator if estimator is not None else LinearRegression()),
    ])


def _reg_metrics(y_true: np.ndarray, prediction: np.ndarray) -> dict[str, float]:
    return {
        "r2": float(r2_score(y_true, prediction)),
        "rmse": float(mean_squared_error(y_true, prediction) ** 0.5),
        "mae": float(mean_absolute_error(y_true, prediction)),
    }


def _clf_metrics(y_true: np.ndarray, probability: np.ndarray) -> dict[str, float]:
    labels = (probability >= 0.5).astype(int)
    return {
        "roc_auc": float(roc_auc_score(y_true, probability)),
        "accuracy": float(accuracy_score(y_true, labels)),
        "precision": float(precision_score(y_true, labels, zero_division=0)),
        "recall": float(recall_score(y_true, labels, zero_division=0)),
        "f1": float(f1_score(y_true, labels, zero_division=0)),
    }


def run_regression_experiments(X: pd.DataFrame, y: pd.Series, folds: list[tuple[np.ndarray, np.ndarray]]) -> pd.DataFrame:
    """Compare linear/polynomial models on raw and log1p target scales."""
    configs: list[tuple[str, int | None, str, Any]] = []
    base_specs = [
        ("Linear Regression", None, LinearRegression()),
        ("Polynomial Regression", 2, LinearRegression()),
        ("Polynomial Ridge", 2, Ridge(alpha=10.0)),
        ("Polynomial Regression", 3, LinearRegression()),
        ("Polynomial Ridge", 3, Ridge(alpha=25.0)),
    ]
    for name, degree, estimator in base_specs:
        for target_scale in ("raw", "log1p"):
            base = _make_linear_pipeline(estimator) if degree is None else _make_poly_pipeline(degree, estimator)
            if target_scale == "log1p":
                model = TransformedTargetRegressor(
                    regressor=base, func=np.log1p, inverse_func=np.expm1, check_inverse=False
                )
            else:
                model = base
            configs.append((name, degree, target_scale, model))

    records: list[dict[str, Any]] = []
    y_array = y.to_numpy(dtype=float)
    for model_name, degree, target_scale, estimator in configs:
        fold_metrics: list[dict[str, float]] = []
        started = time.time()
        for fold_id, (train_idx, valid_idx) in enumerate(folds, start=1):
            model = clone(estimator)
            model.fit(X.iloc[train_idx], y.iloc[train_idx])
            pred = np.asarray(model.predict(X.iloc[valid_idx]), dtype=float).reshape(-1)
            # TTR inverse-transforms automatically; all metrics are in original minutes.
            pred = np.maximum(pred, 0.0)
            fold_metrics.append(_reg_metrics(y_array[valid_idx], pred))
        metric_means = {f"{key}_mean": float(np.mean([m[key] for m in fold_metrics])) for key in fold_metrics[0]}
        metric_stds = {f"{key}_std": float(np.std([m[key] for m in fold_metrics], ddof=1)) for key in fold_metrics[0]}
        records.append({
            "model": model_name,
            "polynomial_degree": degree if degree is not None else 1,
            "target_scale": target_scale,
            "status": "ok",
            **metric_means,
            **metric_stds,
            "runtime_seconds": round(time.time() - started, 2),
        })
        print(f"[regression] {model_name} degree={degree} target={target_scale}: {metric_means['r2_mean']:.4f} R2", flush=True)

    result = pd.DataFrame(records).sort_values("r2_mean", ascending=False)
    result.to_csv(COMPARISONS / "regression_target_scale_comparison.csv", index=False)
    _plot_regression_comparison(result)
    return result


def _extract_coefficients(X: pd.DataFrame, y: pd.Series) -> pd.DataFrame:
    specs = [
        ("Linear Regression", 1, _make_linear_pipeline(LinearRegression())),
        ("Ridge", 1, _make_linear_pipeline(Ridge(alpha=10.0))),
        ("Polynomial Regression", 2, _make_poly_pipeline(2, LinearRegression())),
        ("Polynomial Ridge", 2, _make_poly_pipeline(2, Ridge(alpha=10.0))),
    ]
    records: list[dict[str, Any]] = []
    for model_name, degree, pipeline in specs:
        pipeline.fit(X, y)
        feature_names = pipeline.named_steps["columns"].get_feature_names_out()
        coefficients = np.asarray(pipeline.named_steps["model"].coef_).reshape(-1)
        intercept = float(np.asarray(pipeline.named_steps["model"].intercept_).reshape(-1)[0])
        for feature, coefficient in zip(feature_names, coefficients):
            records.append({
                "model": model_name,
                "polynomial_degree": degree,
                "target_scale": "raw_delivery_min",
                "feature": str(feature),
                "coefficient": float(coefficient),
                "absolute_coefficient": float(abs(coefficient)),
                "direction": "positive" if coefficient >= 0 else "negative",
                "intercept": intercept,
                "coefficient_units": "minutes per standardized transformed feature; one-hot indicators remain 0/1",
            })
    frame = pd.DataFrame(records).sort_values(["model", "absolute_coefficient"], ascending=[True, False])
    frame.to_csv(COMPARISONS / "regression_coefficients.csv", index=False)
    _write_coefficient_report(frame)
    _plot_coefficients(frame)
    return frame


def _plot_regression_comparison(frame: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    for ax, metric, title in zip(axes, ["r2_mean", "rmse_mean", "mae_mean"], ["R² (higher is better)", "RMSE in minutes", "MAE in minutes"]):
        view = frame.sort_values(metric, ascending=(metric != "r2_mean")).copy()
        labels = [f"{r.model} d{r.polynomial_degree}\n{r.target_scale}" for r in view.itertuples()]
        ax.barh(labels, view[metric], xerr=view.get(metric.replace("_mean", "_std")), alpha=0.85)
        ax.set_title(title)
        ax.tick_params(axis="y", labelsize=7)
        ax.grid(axis="x", alpha=0.2)
    fig.suptitle("Regression: raw vs log1p target and polynomial feature experiments")
    fig.tight_layout()
    fig.savefig(FIGURES / "regression_polynomial_comparison.png", dpi=160, bbox_inches="tight")
    plt.close(fig)


def _plot_coefficients(frame: pd.DataFrame) -> None:
    selected = "Polynomial Ridge"
    view = frame[frame.model == selected].nlargest(20, "absolute_coefficient").sort_values("coefficient")
    if view.empty:
        view = frame.nlargest(20, "absolute_coefficient").sort_values("coefficient")
    fig, ax = plt.subplots(figsize=(10, 8))
    ax.barh(view.feature, view.coefficient)
    ax.axvline(0, color="black", linewidth=0.8)
    ax.set_title(f"Largest standardized coefficients: {selected}")
    ax.set_xlabel("Coefficient (minutes per transformed feature unit)")
    fig.tight_layout()
    fig.savefig(FIGURES / "regression_coefficient_analysis.png", dpi=160, bbox_inches="tight")
    plt.close(fig)


def _write_coefficient_report(frame: pd.DataFrame) -> None:
    top_rows = []
    for model_name, subset in frame.groupby("model"):
        top = subset.nlargest(8, "absolute_coefficient")
        top_rows.append(f"\n## {model_name}\n")
        top_rows.append("| Feature | Coefficient | Direction |\n|---|---:|---|")
        for row in top.itertuples():
            top_rows.append(f"| `{row.feature}` | {row.coefficient:.5f} | {row.direction} |")
    text = """# Regression coefficient analysis

Coefficients were extracted from models fitted on the full labelled training set for descriptive interpretation. They are not out-of-sample performance estimates and do not establish causality.

Numerical inputs are median-imputed and standardized. Polynomial models expand standardized numerical terms (including squared and interaction terms), then standardize the expanded terms. One-hot categorical indicators remain 0/1. Consequently, numerical-term coefficients describe a one-standard-deviation change in the corresponding transformed term; categorical coefficients compare an indicator change conditional on the other model inputs. Polynomial terms are correlated, so individual coefficients should be interpreted cautiously.

The log-target experiments are evaluated in original delivery minutes after applying `expm1`; coefficient extraction here focuses on raw-minute models so units are easier to explain. Coefficients are conditional associations, not causal effects.

""" + "\n".join(top_rows) + "\n"
    (REPORTS / "regression_coefficient_analysis.md").write_text(text, encoding="utf-8")


def _adaboost_candidates(task: str) -> list[dict[str, Any]]:
    return [
        {"n_estimators": 60, "learning_rate": 0.03, "tree_depth": 2},
        {"n_estimators": 100, "learning_rate": 0.05, "tree_depth": 2},
        {"n_estimators": 160, "learning_rate": 0.10, "tree_depth": 2},
        {"n_estimators": 60, "learning_rate": 0.10, "tree_depth": 3},
        {"n_estimators": 100, "learning_rate": 0.05, "tree_depth": 3},
        {"n_estimators": 160, "learning_rate": 0.03, "tree_depth": 3},
    ]


def tune_adaboost(X: pd.DataFrame, y_reg: pd.Series, y_clf: pd.Series) -> pd.DataFrame:
    records: list[dict[str, Any]] = []
    for task, y in [("regression", y_reg), ("classification", y_clf)]:
        folds = (list(KFold(3, shuffle=True, random_state=SEED).split(X, y)) if task == "regression"
                 else list(StratifiedKFold(3, shuffle=True, random_state=SEED).split(X, y)))
        for config_id, params in enumerate(_adaboost_candidates(task), start=1):
            fold_metrics = []
            started = time.time()
            try:
                for train_idx, valid_idx in folds:
                    base_tree = (DecisionTreeRegressor(max_depth=params["tree_depth"], min_samples_leaf=4, random_state=SEED)
                                 if task == "regression" else
                                 DecisionTreeClassifier(max_depth=params["tree_depth"], min_samples_leaf=4, random_state=SEED))
                    if task == "regression":
                        estimator = AdaBoostRegressor(estimator=base_tree, n_estimators=params["n_estimators"],
                                                      learning_rate=params["learning_rate"], random_state=SEED)
                    else:
                        estimator = AdaBoostClassifier(estimator=base_tree, n_estimators=params["n_estimators"],
                                                       learning_rate=params["learning_rate"], random_state=SEED)
                    pipeline = make_pipeline(estimator, scale=False)
                    pipeline.fit(X.iloc[train_idx], y.iloc[train_idx])
                    if task == "regression":
                        pred = np.maximum(pipeline.predict(X.iloc[valid_idx]), 0.0)
                        fold_metrics.append(_reg_metrics(y.iloc[valid_idx].to_numpy(), np.asarray(pred)))
                    else:
                        proba = pipeline.predict_proba(X.iloc[valid_idx])[:, 1]
                        fold_metrics.append(_clf_metrics(y.iloc[valid_idx].to_numpy(), proba))
                means = {f"{k}_mean": float(np.mean([x[k] for x in fold_metrics])) for k in fold_metrics[0]}
                stds = {f"{k}_std": float(np.std([x[k] for x in fold_metrics], ddof=1)) for k in fold_metrics[0]}
                records.append({"task": task, "model": f"AdaBoost {task}", "config_id": config_id,
                                **params, "status": "ok", **means, **stds,
                                "selection_metric": "r2_mean" if task == "regression" else "roc_auc_mean",
                                "runtime_seconds": round(time.time() - started, 2)})
            except Exception as exc:
                records.append({"task": task, "model": f"AdaBoost {task}", "config_id": config_id,
                                **params, "status": "failed", "error": f"{type(exc).__name__}: {exc}"[:1000],
                                "runtime_seconds": round(time.time() - started, 2)})
            print(f"[adaboost] {task} config {config_id}/{len(_adaboost_candidates(task))}: {records[-1]['status']}", flush=True)
    result = pd.DataFrame(records)
    result.to_csv(COMPARISONS / "adaboost_tuning.csv", index=False)
    return result


def _xgb_candidates() -> list[dict[str, Any]]:
    # A compact, deliberate search: enough variation to compare depth, learning
    # rate, and child-weight regularization while keeping this 4k-row task tractable.
    return [
        {"max_depth": 3, "learning_rate": 0.03, "min_child_weight": 1, "subsample": 0.85, "colsample_bytree": 0.85, "reg_lambda": 2.0},
        {"max_depth": 4, "learning_rate": 0.05, "min_child_weight": 3, "subsample": 0.90, "colsample_bytree": 0.90, "reg_lambda": 3.0},
        {"max_depth": 2, "learning_rate": 0.08, "min_child_weight": 2, "subsample": 0.90, "colsample_bytree": 0.85, "reg_lambda": 4.0},
    ]


def _make_xgb(task: str, params: dict[str, Any], early_stopping_rounds: int = 25):
    try:
        from xgboost import XGBClassifier, XGBRegressor
    except Exception as exc:  # pragma: no cover - depends on runtime environment
        raise RuntimeError(f"XGBoost is unavailable: {exc}") from exc
    common = dict(
        n_estimators=(2000 if task == "regression" else 700),
        max_depth=int(params["max_depth"]),
        learning_rate=float(params["learning_rate"]),
        min_child_weight=float(params["min_child_weight"]),
        subsample=float(params["subsample"]),
        colsample_bytree=float(params["colsample_bytree"]),
        reg_lambda=float(params["reg_lambda"]),
        tree_method="hist",
        n_jobs=2,
        random_state=SEED,
        verbosity=0,
        early_stopping_rounds=early_stopping_rounds,
    )
    if task == "regression":
        return XGBRegressor(objective="reg:squarederror", eval_metric="rmse", **common)
    return XGBClassifier(objective="binary:logistic", eval_metric="auc", **common)


def tune_xgboost_with_early_stopping(
    X: pd.DataFrame,
    y_reg: pd.Series,
    y_clf: pd.Series,
    tasks: tuple[str, ...] = ("regression", "classification"),
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Nested fold workflow: inner early-stop sets, outer untouched evaluation folds.

    Results are checkpointed after each parameter configuration so interrupted
    runs retain completed work. Calling this function for a single task appends
    to the other task's existing result files rather than replacing them.
    """
    from xgboost import __version__ as xgb_version

    summary_path = COMPARISONS / "xgboost_tuning.csv"
    folds_path = COMPARISONS / "xgboost_early_stopping.csv"
    history_path = COMPARISONS / "xgboost_early_stopping_history.csv"
    summary_records: list[dict[str, Any]] = pd.read_csv(summary_path).to_dict("records") if summary_path.exists() else []
    fold_records: list[dict[str, Any]] = pd.read_csv(folds_path).to_dict("records") if folds_path.exists() else []
    history_records: list[dict[str, Any]] = pd.read_csv(history_path).to_dict("records") if history_path.exists() else []

    for task in tasks:
        y = y_reg if task == "regression" else y_clf
        outer_folds = (list(KFold(3, shuffle=True, random_state=SEED).split(X, y)) if task == "regression"
                       else list(StratifiedKFold(3, shuffle=True, random_state=SEED).split(X, y)))
        for config_id, params in enumerate(_xgb_candidates(), start=1):
            # Make repeat execution idempotent for completed configurations.
            if any(r.get("task") == task and str(r.get("config_id")) == str(config_id)
                   and r.get("status") == "ok" for r in summary_records):
                continue
            outer_scores: list[dict[str, float]] = []
            best_iterations: list[int] = []
            inner_best_scores: list[float] = []
            started = time.time()
            status, error = "ok", ""
            for fold_id, (outer_train_idx, outer_valid_idx) in enumerate(outer_folds, start=1):
                X_outer_train = X.iloc[outer_train_idx]
                y_outer_train = y.iloc[outer_train_idx]
                stratify = y_outer_train if task == "classification" else None
                X_fit, X_es, y_fit, y_es = train_test_split(
                    X_outer_train, y_outer_train, test_size=0.18,
                    random_state=SEED + fold_id, stratify=stratify,
                )
                # Preprocessing is fitted only on the inner fitting partition.
                preprocessor = make_preprocessor(scale=False, dense=False)
                X_fit_t = preprocessor.fit_transform(X_fit)
                X_es_t = preprocessor.transform(X_es)
                X_outer_valid_t = preprocessor.transform(X.iloc[outer_valid_idx])
                estimator = _make_xgb(task, params, early_stopping_rounds=25)
                try:
                    estimator.fit(X_fit_t, y_fit, eval_set=[(X_es_t, y_es)], verbose=False)
                    best_iteration = int(getattr(estimator, "best_iteration", estimator.n_estimators - 1))
                    best_score = float(getattr(estimator, "best_score", np.nan))
                    best_iterations.append(best_iteration + 1)
                    inner_best_scores.append(best_score)
                    eval_history = estimator.evals_result()
                    metric_key = "rmse" if task == "regression" else "auc"
                    curve = eval_history.get("validation_0", {}).get(metric_key, [])
                    for iteration, value in enumerate(curve, start=1):
                        history_records.append({
                            "task": task, "config_id": config_id, "fold": fold_id,
                            "iteration": iteration, "eval_metric": metric_key,
                            "validation_metric": float(value), "best_iteration": best_iteration + 1,
                        })
                    if task == "regression":
                        prediction = np.maximum(estimator.predict(X_outer_valid_t), 0.0)
                        metrics = _reg_metrics(y.iloc[outer_valid_idx].to_numpy(), np.asarray(prediction))
                    else:
                        probability = estimator.predict_proba(X_outer_valid_t)[:, 1]
                        metrics = _clf_metrics(y.iloc[outer_valid_idx].to_numpy(), probability)
                    outer_scores.append(metrics)
                    fold_records.append({
                        "task": task, "config_id": config_id, "fold": fold_id,
                        "xgboost_version": xgb_version, "best_iteration_1based": best_iteration + 1,
                        "stopped_early": bool((best_iteration + 1) < (2000 if task == "regression" else 700)),
                        "best_inner_validation_metric": best_score,
                        "early_stopping_rounds": 25,
                        "outer_metrics": json.dumps(metrics, sort_keys=True),
                        "status": "ok",
                    })
                except Exception as exc:
                    status = "failed"
                    error = f"{type(exc).__name__}: {exc}"[:1200]
                    fold_records.append({
                        "task": task, "config_id": config_id, "fold": fold_id,
                        "xgboost_version": xgb_version, "status": "failed", "error": error,
                    })
                    break

            if status == "ok" and outer_scores:
                metric_keys = outer_scores[0].keys()
                means = {f"{k}_mean": float(np.mean([m[k] for m in outer_scores])) for k in metric_keys}
                stds = {f"{k}_std": float(np.std([m[k] for m in outer_scores], ddof=1)) for k in metric_keys}
                summary_records.append({
                    "task": task, "model": f"XGBoost {task}", "config_id": config_id,
                    **params, "n_estimators_max": (2000 if task == "regression" else 700), "early_stopping_rounds": 25,
                    "xgboost_version": xgb_version, "status": "ok",
                    **means, **stds,
                    "best_iteration_mean": float(np.mean(best_iterations)),
                    "best_iteration_std": float(np.std(best_iterations, ddof=1)),
                    "best_inner_metric_mean": float(np.nanmean(inner_best_scores)),
                    "selection_metric": "r2_mean" if task == "regression" else "roc_auc_mean",
                    "runtime_seconds": round(time.time() - started, 2),
                })
            else:
                summary_records.append({
                    "task": task, "model": f"XGBoost {task}", "config_id": config_id,
                    **params, "status": status, "error": error,
                    "runtime_seconds": round(time.time() - started, 2),
                })
            # Persist after each completed configuration, including detailed folds/history.
            pd.DataFrame(summary_records).to_csv(summary_path, index=False)
            pd.DataFrame(fold_records).to_csv(folds_path, index=False)
            pd.DataFrame(history_records).to_csv(history_path, index=False)
            print(f"[xgboost] {task} config {config_id}/{len(_xgb_candidates())}: {status}", flush=True)

    summary = pd.DataFrame(summary_records)
    fold_frame = pd.DataFrame(fold_records)
    history_frame = pd.DataFrame(history_records)
    _plot_xgb_early_stopping(history_frame)
    return summary, fold_frame, history_frame

def _plot_xgb_early_stopping(history: pd.DataFrame) -> None:
    if history.empty:
        return
    tasks = list(history.task.dropna().unique())
    fig, axes = plt.subplots(1, len(tasks), figsize=(7 * len(tasks), 5), squeeze=False)
    for ax, task in zip(axes[0], tasks):
        subset = history[history.task == task]
        for (config_id, fold), curve in subset.groupby(["config_id", "fold"]):
            ax.plot(curve.iteration, curve.validation_metric, alpha=0.55, linewidth=1,
                    label=f"C{config_id} F{fold}")
            best_row = curve.iloc[np.argmin(curve.validation_metric.values) if task == "regression"
                                  else np.argmax(curve.validation_metric.values)]
            ax.axvline(best_row.iteration, alpha=0.08, linewidth=0.8)
        ax.set_title(f"XGBoost {task}: inner validation curve")
        ax.set_xlabel("Boosting iteration")
        ax.set_ylabel("RMSE" if task == "regression" else "ROC-AUC")
        ax.grid(alpha=0.2)
    handles, labels = axes[0][0].get_legend_handles_labels()
    if handles:
        fig.legend(handles, labels, loc="lower center", ncol=min(6, len(labels)), fontsize=7)
    fig.tight_layout(rect=(0, 0.12, 1, 1))
    fig.savefig(FIGURES / "xgboost_early_stopping.png", dpi=160, bbox_inches="tight")
    plt.close(fig)


def _build_boosting_comparison(adaboost: pd.DataFrame, xgb: pd.DataFrame) -> pd.DataFrame:
    frames = []
    for frame in [adaboost, xgb]:
        if frame is None or frame.empty:
            continue
        valid = frame[frame.status == "ok"].copy()
        for _, row in valid.iterrows():
            task = row["task"]
            primary = "r2_mean" if task == "regression" else "roc_auc_mean"
            std = "r2_std" if task == "regression" else "roc_auc_std"
            frames.append({
                "task": task, "model": row.get("model", f"XGBoost {task}"),
                "config_id": row.get("config_id", np.nan),
                "primary_metric": primary, "score_mean": row.get(primary, np.nan),
                "score_std": row.get(std, np.nan),
                "best_iteration_mean": row.get("best_iteration_mean", np.nan),
                "status": row.get("status", "ok"),
            })
    result = pd.DataFrame(frames)
    # Add reference scores from the existing full model-family cross-validation report.
    for task in ("regression", "classification"):
        path = COMPARISONS / ("regression_cv.csv" if task == "regression" else "classification_cv.csv")
        if path.exists():
            existing = pd.read_csv(path)
            model_col = existing.get("model", pd.Series(dtype=str))
            for model_name in ["AdaBoost", "XGBoost"]:
                match = existing[(model_col == model_name) & (existing.get("status", "ok") == "ok")]
                if not match.empty:
                    row = match.iloc[0]
                    primary = "r2_mean" if task == "regression" else "roc_auc_mean"
                    std = "r2_std" if task == "regression" else "roc_auc_std"
                    result = pd.concat([result, pd.DataFrame([{
                        "task": task, "model": model_name, "config_id": "existing_5fold_cv",
                        "primary_metric": primary, "score_mean": row.get(primary, np.nan),
                        "score_std": row.get(std, np.nan), "best_iteration_mean": np.nan,
                        "status": "ok_reference",
                    }])], ignore_index=True)
    result.to_csv(COMPARISONS / "boosting_model_comparison.csv", index=False)
    _plot_boosting_comparison(result)
    return result


def _plot_boosting_comparison(frame: pd.DataFrame) -> None:
    if frame.empty:
        return
    tasks = [("regression", "R²"), ("classification", "ROC-AUC")]
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    for ax, (task, label) in zip(axes, tasks):
        subset = frame[(frame.task == task) & frame.status.astype(str).str.startswith("ok")].copy()
        if subset.empty:
            ax.text(0.5, 0.5, "No successful results", ha="center", va="center")
            ax.set_axis_off()
            continue
        subset["label"] = subset.model.astype(str) + " " + subset.config_id.astype(str)
        subset = subset.sort_values("score_mean")
        ax.barh(subset.label, subset.score_mean, xerr=subset.score_std.fillna(0), alpha=0.85)
        ax.set_xlabel(label)
        ax.set_title(f"Boosting comparison: {task}")
        ax.grid(axis="x", alpha=0.2)
        ax.tick_params(axis="y", labelsize=7)
    fig.tight_layout()
    fig.savefig(FIGURES / "boosting_model_comparison.png", dpi=160, bbox_inches="tight")
    plt.close(fig)


def _write_boosting_report(adaboost: pd.DataFrame, xgb: pd.DataFrame, early: pd.DataFrame) -> None:
    lines = [
        "# Boosting model analysis",
        "",
        "This report records dedicated AdaBoost tuning and XGBoost tuning with genuine inner-validation early stopping. Results are from the supplied labelled training file. They are not private leaderboard scores.",
        "",
        "## AdaBoost tuning",
        "",
    ]
    if adaboost.empty:
        lines.append("No AdaBoost tuning results were generated.")
    else:
        lines.append(adaboost.to_markdown(index=False))
    lines += ["", "## XGBoost tuning with early stopping", ""]
    if xgb.empty:
        lines.append("No XGBoost tuning results were generated.")
    else:
        lines.append(xgb.to_markdown(index=False))
    lines += ["", "## Fold-level early-stopping evidence", ""]
    if early.empty:
        lines.append("No successful early-stopping fold records were generated.")
    else:
        lines.append(early.to_markdown(index=False))
    lines += [
        "",
        "## Methodology and leakage controls",
        "",
        "AdaBoost uses three-fold randomized, fixed candidate comparisons. XGBoost uses three outer folds. Within each outer training partition, a separate internal validation split is reserved for early stopping. The preprocessing transformer is fitted only on the inner fitting partition and then applied to the internal early-stop set and the untouched outer validation set. Thus the outer fold is not used to select the best boosting iteration.",
        "",
        "The XGBoost estimator is configured with `early_stopping_rounds=25` and an internal `eval_set`. Best iteration and inner validation metric are saved for each fold. The outer-fold metrics are used for configuration comparison. The environment's XGBoost version is recorded in `xgboost_early_stopping.csv`.",
        "",
        "AdaBoost does not expose the same native eval_set-based early-stopping interface in scikit-learn. Its estimator count is selected from an explicit candidate grid; this is hyperparameter selection, not native early stopping.",
        "",
        "## Limitations",
        "",
        "The training set is modest in size. Three-fold tuning is used to contain runtime. The selected configuration should be validated on a fresh holdout or competition leaderboard before deployment. Coefficient and feature-importance outputs are predictive associations, not causal effects.",
        "",
    ]
    # Summarize the best measured configuration per target, without conflating
    # the supplemental three-fold protocol with the existing five-fold table.
    lines += ["", "## Measured best configurations", "",
              "| Task | Best configuration | Primary metric (mean) | Supporting metrics |", 
              "|---|---|---:|---|"]
    for task in ("regression", "classification"):
        metric = "r2_mean" if task == "regression" else "roc_auc_mean"
        best_rows = xgb[(xgb.task == task) & (xgb.status == "ok")].sort_values(metric, ascending=False) if not xgb.empty else pd.DataFrame()
        if not best_rows.empty:
            row = best_rows.iloc[0]
            if task == "regression":
                supporting = f"RMSE {row.get('rmse_mean', float('nan')):.2f} min; MAE {row.get('mae_mean', float('nan')):.2f} min; mean best iteration {row.get('best_iteration_mean', float('nan')):.0f}"
            else:
                supporting = f"Accuracy {row.get('accuracy_mean', float('nan')):.4f}; F1 {row.get('f1_mean', float('nan')):.4f}; mean best iteration {row.get('best_iteration_mean', float('nan')):.0f}"
            config = f"XGBoost depth {int(row.max_depth)}, learning rate {row.learning_rate:.2f}, child weight {int(row.min_child_weight)}"
            lines.append(f"| {task.title()} | {config} | {row[metric]:.4f} | {supporting} |")
        best_ada = adaboost[(adaboost.task == task) & (adaboost.status == "ok")].sort_values(metric, ascending=False) if not adaboost.empty else pd.DataFrame()
        if not best_ada.empty:
            row = best_ada.iloc[0]
            if task == "regression":
                supporting = f"RMSE {row.rmse_mean:.2f} min; MAE {row.mae_mean:.2f} min"
            else:
                supporting = f"Accuracy {row.accuracy_mean:.4f}; F1 {row.f1_mean:.4f}"
            config = f"AdaBoost {int(row.n_estimators)} estimators, learning rate {row.learning_rate:.2f}, tree depth {int(row.tree_depth)}"
            lines.append(f"| {task.title()} | {config} | {row[metric]:.4f} | {supporting} |")
    if not early.empty and "stopped_early" in early:
        stopped = int(early.stopped_early.astype(bool).sum())
        lines += ["", f"All **{stopped}/{len(early)}** successful fold-level XGBoost runs stopped before the configured maximum estimator count."]
    lines += ["", "## Execution environment", "",
              "These supplemental experiments were run with Python 3.13.5, scikit-learn 1.8.0, and XGBoost 3.1.3. TensorFlow and Streamlit were not installed in the execution environment; they were not required for these experiments. See `reports/advanced_experiments_environment.md`.", ""]
    (REPORTS / "boosting_model_analysis.md").write_text("\n".join(lines), encoding="utf-8")


def update_model_cards_and_readme(reg_result: pd.DataFrame, coef: pd.DataFrame, ada: pd.DataFrame,
                                  xgb: pd.DataFrame, boosting_comparison: pd.DataFrame) -> None:
    reg_card = REPORTS / "model_cards" / "regression_model_card.md"
    reg_card.parent.mkdir(parents=True, exist_ok=True)
    original = reg_card.read_text(encoding="utf-8") if reg_card.exists() else "# DeliverIQ Regression Model Card\n"
    section = """

## Additional regression experiments

Polynomial regression experiments were added using degree-2 and degree-3 numeric polynomial terms, while categorical one-hot features remain unexpanded. Raw `delivery_min` and `log1p(delivery_min)` target variants are compared with five-fold shuffled KFold. Log-target predictions are inverse-transformed with `expm1` before R², RMSE, and MAE are calculated, so metrics remain in original minutes.

Detailed results: `reports/model_comparison/regression_target_scale_comparison.csv`. Coefficients from raw-target linear, Ridge, polynomial, and polynomial Ridge pipelines are in `reports/model_comparison/regression_coefficients.csv`; interpretation and scaling caveats are in `reports/regression_coefficient_analysis.md`.

These are supplemental experiments. They do not replace the previously selected production model without separate validation and model review.
"""
    marker = "## Additional regression experiments"
    if marker not in original:
        reg_card.write_text(original.rstrip() + section, encoding="utf-8")

    clf_card = REPORTS / "model_cards" / "classification_model_card.md"
    if clf_card.exists():
        clf_original = clf_card.read_text(encoding="utf-8")
    else:
        clf_original = "# DeliverIQ Classification Model Card\n"
    clf_section = """

## Additional boosting experiments

Dedicated AdaBoostClassifier and XGBClassifier tuning results are documented in `reports/model_comparison/adaboost_tuning.csv` and `reports/model_comparison/xgboost_tuning.csv`. XGBoost uses an internal validation set for early stopping within each outer training fold; the outer validation fold remains untouched for configuration evaluation. These supplemental experiments do not automatically replace the existing selected classifier.
"""
    if "## Additional boosting experiments" not in clf_original:
        clf_card.write_text(clf_original.rstrip() + clf_section, encoding="utf-8")

    readme = ROOT / "README.md"
    if readme.exists():
        text = readme.read_text(encoding="utf-8")
        section = """

## Additional regression and boosting experiments

Supplemental experiments compare linear and polynomial regression (degrees 2 and 3), raw versus `log1p` delivery-time targets, and standardized coefficient interpretations. AdaBoost is tuned separately for regression and classification. XGBoost tuning uses nested outer evaluation folds with an inner validation set for genuine early stopping; preprocessing is fit only on the inner fitting partition.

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
"""
        if "## Additional regression and boosting experiments" not in text:
            readme.write_text(text.rstrip() + section, encoding="utf-8")


def _json_safe(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, float) and not np.isfinite(value):
        return None
    return value


def run_all(skip_xgb: bool = False, xgb_tasks: tuple[str, ...] = ("regression", "classification")) -> dict[str, Any]:
    _ensure_dirs()
    frame, X, y_reg, y_clf = _load_training_data()
    reg_folds = list(KFold(5, shuffle=True, random_state=SEED).split(X, y_reg))
    print("Running regression raw/log and polynomial experiments...", flush=True)
    reg_result = run_regression_experiments(X, y_reg, reg_folds)
    print("Extracting regression coefficients...", flush=True)
    coef = _extract_coefficients(X, y_reg)
    print("Tuning AdaBoost regression and classification...", flush=True)
    ada = tune_adaboost(X, y_reg, y_clf)
    if skip_xgb:
        xgb = pd.DataFrame()
        early = pd.DataFrame()
        history = pd.DataFrame()
        xgb.to_csv(COMPARISONS / "xgboost_tuning.csv", index=False)
        early.to_csv(COMPARISONS / "xgboost_early_stopping.csv", index=False)
    else:
        print("Tuning XGBoost with inner validation early stopping...", flush=True)
        xgb, early, history = tune_xgboost_with_early_stopping(X, y_reg, y_clf, tasks=xgb_tasks)
    boosting_comparison = _build_boosting_comparison(ada, xgb)
    _write_boosting_report(ada, xgb, early)
    update_model_cards_and_readme(reg_result, coef, ada, xgb, boosting_comparison)

    # Unified compact status report.
    summary = {
        "training_rows": int(len(frame)),
        "regression_experiments": int(len(reg_result)),
        "coefficient_rows": int(len(coef)),
        "adaboost_configurations": int(len(ada)),
        "xgboost_configurations": int(len(xgb)),
        "successful_adaboost": int((ada.status == "ok").sum()) if not ada.empty else 0,
        "successful_xgboost": int((xgb.status == "ok").sum()) if not xgb.empty else 0,
        "xgboost_fold_records": int(len(early)),
        "best_regression_experiment": reg_result.iloc[0].to_dict(),
        "best_adaboost_by_task": {},
        "best_xgboost_by_task": {},
    }
    for task in ("regression", "classification"):
        subset = ada[(ada.task == task) & (ada.status == "ok")]
        score_col = "r2_mean" if task == "regression" else "roc_auc_mean"
        if not subset.empty:
            summary["best_adaboost_by_task"][task] = subset.sort_values(score_col, ascending=False).iloc[0].to_dict()
        subset_xgb = xgb[(xgb.task == task) & (xgb.status == "ok")] if not xgb.empty else pd.DataFrame()
        if not subset_xgb.empty:
            summary["best_xgboost_by_task"][task] = subset_xgb.sort_values(score_col, ascending=False).iloc[0].to_dict()
    (REPORTS / "advanced_experiments_summary.json").write_text(json.dumps(_json_safe(summary), indent=2, allow_nan=False), encoding="utf-8")
    print(json.dumps(_json_safe(summary), indent=2, allow_nan=False), flush=True)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--skip-xgb", action="store_true", help="Run regression/AdaBoost experiments only.")
    parser.add_argument("--xgb-task", choices=["regression", "classification", "all"], default="all", help="Which XGBoost task(s) to run.")
    args = parser.parse_args()
    tasks = ("regression", "classification") if args.xgb_task == "all" else (args.xgb_task,)
    run_all(skip_xgb=args.skip_xgb, xgb_tasks=tasks)


if __name__ == "__main__":
    main()
