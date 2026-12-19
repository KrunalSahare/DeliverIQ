"""Leakage-safe model comparisons, tuning, final fitting and reproducible reports."""
import json
import time
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.model_selection import KFold, StratifiedKFold, GridSearchCV
from sklearn.metrics import (make_scorer, mean_squared_error, r2_score,
                             mean_absolute_error, roc_auc_score, accuracy_score,
                             precision_score, recall_score, f1_score)
from sklearn.inspection import permutation_importance
from sklearn.model_selection import train_test_split

from config import *
from data_loader import load_data
from evaluation import leaderboard_score
from regression_models import models as regression_models
from classification_models import models as classification_models
from promise_engine import train_promise_engine

warnings.filterwarnings("ignore", category=UserWarning)


def _score_regression(y, pred):
    return {"r2": float(r2_score(y, pred)),
            "rmse": float(mean_squared_error(y, pred) ** .5),
            "mae": float(mean_absolute_error(y, pred))}


def _score_classification(y, pred, probability):
    label = (np.asarray(probability) >= .5).astype(int)
    return {"roc_auc": float(roc_auc_score(y, probability)),
            "accuracy": float(accuracy_score(y, label)),
            "precision": float(precision_score(y, label, zero_division=0)),
            "recall": float(recall_score(y, label, zero_division=0)),
            "f1": float(f1_score(y, label, zero_division=0))}


def _markdown_table(frame):
    headers = [str(column) for column in frame.columns]
    rows = [[str(value) for value in row] for row in frame.itertuples(index=True, name=None)]
    index_name = frame.index.name or "city"
    headers = [index_name] + headers
    widths = [max(len(headers[i]), *(len(row[i]) for row in rows)) for i in range(len(headers))]
    line = "| " + " | ".join("-" * width for width in widths) + " |"
    render = lambda row: "| " + " | ".join(row[i].ljust(widths[i]) for i in range(len(widths))) + " |"
    return "\n".join([render(headers), line] + [render(row) for row in rows])


def _cv_family(family, X, y, folds, task, outpath):
    """Evaluate every candidate independently and persist each result immediately."""
    rows, successful = [], {}
    for name, estimator in family.items():
        started = time.time()
        row = {"model": name, "status": "failed", "runtime_seconds": None, "error": ""}
        if estimator is None:
            row["error"] = "Optional model could not be imported; see dependency report."
            rows.append(row)
            pd.DataFrame(rows).to_csv(outpath, index=False)
            print(f"SKIP {name}: unavailable", flush=True)
            continue
        try:
            fold_scores = []
            oof = np.full(len(y), np.nan, dtype=float)
            for train_idx, valid_idx in folds:
                model = clone(estimator)
                model.fit(X.iloc[train_idx], y.iloc[train_idx])
                if task == "regression":
                    prediction = np.asarray(model.predict(X.iloc[valid_idx]), dtype=float).reshape(-1)
                    fold_scores.append(_score_regression(y.iloc[valid_idx], prediction))
                    oof[valid_idx] = prediction
                else:
                    probability = model.predict_proba(X.iloc[valid_idx])[:, 1]
                    fold_scores.append(_score_classification(y.iloc[valid_idx], model.predict(X.iloc[valid_idx]), probability))
                    oof[valid_idx] = probability
            for metric in fold_scores[0]:
                vals = [score[metric] for score in fold_scores]
                row[metric + "_mean"] = float(np.mean(vals))
                row[metric + "_std"] = float(np.std(vals, ddof=1))
            row["status"] = "ok"
            successful[name] = {"estimator": estimator, "oof": oof}
            print(f"CV {task}: {name} complete", flush=True)
        except Exception as exc:
            row["error"] = f"{type(exc).__name__}: {exc}"[:1000]
            print(f"FAIL {task}: {name}: {row['error']}", flush=True)
        row["runtime_seconds"] = round(time.time() - started, 2)
        rows.append(row)
        pd.DataFrame(rows).to_csv(outpath, index=False)
    return pd.DataFrame(rows), successful


def _tune_top(frame, successful, X, y, task, destination):
    """Small train-only grids for the best non-ANN tree ensemble candidate."""
    score_col = "r2_mean" if task == "regression" else "roc_auc_mean"
    candidates = frame[frame.status == "ok"].sort_values(score_col, ascending=False)
    candidates = candidates[~candidates.model.str.contains("ANN", case=False)].head(2)
    records = []
    for _, row in candidates.iterrows():
        name = row.model
        estimator = successful[name]["estimator"]
        params = estimator.get_params(deep=True)
        if "model__max_depth" in params and name == "XGBoost":
            grid = {"model__max_depth": [3, 4], "model__learning_rate": [.03, .06]}
        elif "model__max_depth" in params and name in ("Random Forest", "Extra Trees"):
            grid = {"model__max_depth": [12, 16], "model__min_samples_leaf": [2, 4]}
        elif "model__max_leaf_nodes" in params:
            grid = {"model__max_leaf_nodes": [15, 25], "model__learning_rate": [.04, .08]}
        else:
            records.append({"task": task, "model": name, "status": "not_applicable",
                            "reason": "No compact safe tuning grid configured for this estimator."})
            continue
        try:
            scorer = "r2" if task == "regression" else "roc_auc"
            cv = KFold(3, shuffle=True, random_state=SEED) if task == "regression" else StratifiedKFold(3, shuffle=True, random_state=SEED)
            search = GridSearchCV(estimator, grid, scoring=scorer, cv=cv, n_jobs=1,
                                  refit=True, error_score="raise")
            started = time.time()
            search.fit(X, y)
            records.append({"task": task, "model": name, "status": "ok",
                            "best_cv_score": float(search.best_score_),
                            "best_params": json.dumps(search.best_params_, sort_keys=True),
                            "runtime_seconds": round(time.time() - started, 2)})
        except Exception as exc:
            records.append({"task": task, "model": name, "status": "failed",
                            "reason": f"{type(exc).__name__}: {exc}"[:1000]})
    pd.DataFrame(records).to_csv(destination, index=False)
    return records


def _reports(train, X, best_r, best_c, reg, clf, cv_r, cv_c, score):
    import matplotlib.pyplot as plt
    from sklearn.metrics import (ConfusionMatrixDisplay, RocCurveDisplay,
                                 PrecisionRecallDisplay)

    report = OUT["reports"]
    figures = report / "figures"
    comparisons = report / "model_comparison"
    figures.mkdir(parents=True, exist_ok=True)
    comparisons.mkdir(parents=True, exist_ok=True)
    yreg, yclf = train[REG_TARGET], train[CLF_TARGET]

    # Holdout-only error and feature importance estimates; no test rows used.
    Xr_a, Xr_b, yr_a, yr_b = train_test_split(X, yreg, test_size=.25, random_state=SEED)
    reg_holdout = clone(reg).fit(Xr_a, yr_a)
    pr = reg_holdout.predict(Xr_b)
    residuals = pd.DataFrame({"actual": yr_b, "predicted": pr, "residual": yr_b.to_numpy() - pr})
    residuals.to_csv(report / "regression_error_analysis.csv", index=False)
    pi_r = permutation_importance(reg_holdout, Xr_b, yr_b, n_repeats=5,
                                  random_state=SEED, scoring="r2", n_jobs=1)
    rimp = pd.DataFrame({"feature": FEATURES, "importance_mean": pi_r.importances_mean,
                         "importance_std": pi_r.importances_std}).sort_values("importance_mean", ascending=False)
    rimp.to_csv(comparisons / "regression_permutation_importance.csv", index=False)

    Xc_a, Xc_b, yc_a, yc_b = train_test_split(X, yclf, test_size=.25, stratify=yclf,
                                               random_state=SEED)
    clf_holdout = clone(clf).fit(Xc_a, yc_a)
    pc = clf_holdout.predict_proba(Xc_b)[:, 1]
    predictions = pd.DataFrame({"actual": yc_b, "probability": pc,
                                "predicted": (pc >= .5).astype(int)})
    predictions["error"] = predictions.actual != predictions.predicted
    predictions.to_csv(report / "classification_error_analysis.csv", index=False)
    pi_c = permutation_importance(clf_holdout, Xc_b, yc_b, n_repeats=5,
                                  random_state=SEED, scoring="roc_auc", n_jobs=1)
    cimp = pd.DataFrame({"feature": FEATURES, "importance_mean": pi_c.importances_mean,
                         "importance_std": pi_c.importances_std}).sort_values("importance_mean", ascending=False)
    cimp.to_csv(comparisons / "classification_permutation_importance.csv", index=False)

    fig, ax = plt.subplots(1, 3, figsize=(13, 4))
    ax[0].scatter(yr_b, pr, s=9, alpha=.4); ax[0].set(xlabel="Actual minutes", ylabel="Predicted minutes", title="Holdout predictions")
    ax[1].hist(residuals.residual, bins=30); ax[1].set(xlabel="Actual - predicted", title="Holdout residuals")
    ax[2].scatter(pr, residuals.residual, s=9, alpha=.4); ax[2].axhline(0, color="red"); ax[2].set(xlabel="Predicted", ylabel="Residual", title="Residual vs prediction")
    fig.tight_layout(); fig.savefig(figures / "regression_diagnostics.png", dpi=140); plt.close(fig)

    fig, ax = plt.subplots(1, 3, figsize=(13, 4))
    RocCurveDisplay.from_predictions(yc_b, pc, ax=ax[0]); PrecisionRecallDisplay.from_predictions(yc_b, pc, ax=ax[1])
    ConfusionMatrixDisplay.from_predictions(yc_b, pc >= .5, ax=ax[2]); fig.tight_layout()
    fig.savefig(figures / "classification_diagnostics.png", dpi=140); plt.close(fig)

    for task, imp in [("regression", rimp), ("classification", cimp)]:
        fig, ax = plt.subplots(figsize=(8, 5)); view = imp.head(10).sort_values("importance_mean")
        ax.barh(view.feature, view.importance_mean, xerr=view.importance_std)
        ax.set(title=f"{task.title()} holdout permutation importance", xlabel="Score decrease after shuffling")
        fig.tight_layout(); fig.savefig(figures / f"{task}_feature_importance.png", dpi=140); plt.close(fig)

    city = train.groupby("city").agg(n=(ID_COL, "size"), delivery_mean=(REG_TARGET, "mean"),
                                       low_rating_rate=(CLF_TARGET, "mean")).round(2)
    (report / "business_insights.md").write_text(
        "# Business insights\n\n"
        f"The five-fold cross-validation score estimate is **{score['score']:.3f}** (R² {score['r2']:.4f}; ROC-AUC {score['roc_auc']:.4f}). This is a training-only estimate, not a test or private leaderboard result.\n\n"
        "Use prediction uncertainty and operational buffers when promising delivery times. Review errors and low-rating rates by city, traffic, and weather before operational use. Permutation importance describes predictive association, not causation.\n\n"
        "## Training cities\n\n" + _markdown_table(city) + "\n\n"
        "## Holdout errors\n\nRegression residuals and classification errors are in the accompanying CSVs; diagnostic figures use a separate training-only holdout.\n",
        encoding="utf-8")

    cv_r.to_csv(comparisons / "regression_cv.csv", index=False)
    cv_c.to_csv(comparisons / "classification_cv.csv", index=False)
    fig, ax = plt.subplots(figsize=(9, 5))
    valid = cv_r[cv_r.status == "ok"].sort_values("r2_mean")
    ax.barh(valid.model, valid.r2_mean, xerr=valid.r2_std); ax.set(xlabel="Five-fold mean R²", title="Regression model comparison")
    fig.tight_layout(); fig.savefig(figures / "regression_model_comparison.png", dpi=140); plt.close(fig)
    fig, ax = plt.subplots(figsize=(9, 5))
    valid = cv_c[cv_c.status == "ok"].sort_values("roc_auc_mean")
    ax.barh(valid.model, valid.roc_auc_mean, xerr=valid.roc_auc_std); ax.set(xlabel="Five-fold mean ROC-AUC", title="Classification model comparison")
    fig.tight_layout(); fig.savefig(figures / "classification_model_comparison.png", dpi=140); plt.close(fig)


def run():
    train, test, sample = load_data()
    if len(train) != 4000 or len(test) != 1500:
        raise ValueError(f"Unexpected row counts: train={len(train)}, test={len(test)}")
    X = train[FEATURES]
    yreg, yclf = train[REG_TARGET], train[CLF_TARGET]
    OUT["reports"].mkdir(parents=True, exist_ok=True)
    comp = OUT["reports"] / "model_comparison"; comp.mkdir(parents=True, exist_ok=True)
    folds_r = list(KFold(5, shuffle=True, random_state=SEED).split(X, yreg))
    folds_c = list(StratifiedKFold(5, shuffle=True, random_state=SEED).split(X, yclf))
    reg_family, clf_family = regression_models(), classification_models()
    reg_table, reg_success = _cv_family(reg_family, X, yreg, folds_r, "regression", comp / "regression_cv.csv")
    clf_table, clf_success = _cv_family(clf_family, X, yclf, folds_c, "classification", comp / "classification_cv.csv")
    if not reg_success or not clf_success:
        raise RuntimeError("No successful model for one or more targets; successful comparison tables are preserved.")

    tuning_records = []
    tuning_records += _tune_top(reg_table, reg_success, X, yreg, "regression", comp / "_tuning_regression.csv")
    tuning_records += _tune_top(clf_table, clf_success, X, yclf, "classification", comp / "_tuning_classification.csv")
    pd.DataFrame(tuning_records).to_csv(comp / "hyperparameter_tuning.csv", index=False)
    for p in (comp / "_tuning_regression.csv", comp / "_tuning_classification.csv"):
        if p.exists(): p.unlink()

    best_r = reg_table[reg_table.status == "ok"].sort_values("r2_mean", ascending=False).iloc[0].model
    best_c = clf_table[clf_table.status == "ok"].sort_values("roc_auc_mean", ascending=False).iloc[0].model
    reg = clone(reg_success[best_r]["estimator"]).fit(X, yreg)
    clf = clone(clf_success[best_c]["estimator"]).fit(X, yclf)
    # Independent checkout promise workflow; does not affect either competition model.
    promise_metrics = train_promise_engine(train)
    for task, model in [("regression", reg), ("classification", clf)]:
        directory = OUT["models"] / task; directory.mkdir(parents=True, exist_ok=True)
        joblib.dump(model, directory / f"best_{task}_model.joblib")
    score = leaderboard_score(float(reg_table.set_index("model").loc[best_r, "r2_mean"]),
                              float(clf_table.set_index("model").loc[best_c, "roc_auc_mean"]))
    metadata = {"selected_regression": best_r, "selected_classification": best_c,
                "regression_cv": reg_table.set_index("model").loc[best_r].to_dict(),
                "classification_cv": clf_table.set_index("model").loc[best_c].to_dict(),
                "estimated_validation_score": score, "score_baseline": 74.4, "score_target": 76.9,
                "seed": SEED, "features": FEATURES,
                "cv": "5-fold shuffled KFold (regression), stratified KFold (classification)",
                "ann": "TensorFlow/Keras; dense inputs and fold-local preprocessing"}
    for task in ("regression", "classification"):
        (OUT["models"] / task / "metadata.json").write_text(json.dumps(metadata, indent=2, default=float), encoding="utf-8")
    cards = OUT["reports"] / "model_cards"; cards.mkdir(parents=True, exist_ok=True)
    for task, name, target in [("regression", best_r, REG_TARGET), ("classification", best_c, CLF_TARGET)]:
        (cards / f"{task}_model_card.md").write_text(
            f"# DeliverIQ {task.title()} model card\n\n- Purpose: checkout-time delivery estimate / low-rating probability.\n"
            f"- Target: `{target}`.\n- Training rows: {len(train)}.\n- Selected model: {name}.\n"
            f"- Inputs: {', '.join(FEATURES)}; identifier and both targets are excluded.\n"
            "- Preprocessing: fold-local median/mode imputation, one-hot encoding, deterministic calendar and distance features; scaling for neural/linear estimators.\n"
            "- Evaluation: shuffled five-fold CV on training data. The reported leaderboard score is an estimate, not a test result.\n"
            "- Limitations: small dataset, missing feature values, uncertain feature availability at prediction time; model associations are not causal.\n"
            "- Monitoring: track error and calibration by city, traffic, and weather; retrain on recent labeled outcomes.\n"
            "- Explainability: separate training holdout permutation importance.\n", encoding="utf-8")
    _reports(train, X, best_r, best_c, reg, clf, reg_table, clf_table, score)
    (OUT["reports"] / "feature_leakage_audit.md").write_text(
        "# Feature leakage audit\n\n- `id` and targets are excluded from all model inputs.\n"
        "- No test rows are used for fitting, tuning, feature selection, or evaluation.\n"
        "- Imputation, scaling, and category encoding are inside each sklearn pipeline and are fit within each CV fold.\n"
        "- Time, weekend, traffic-weather, peak-hour, and distance-band features are deterministic functions of provided inputs.\n"
        "- Potential timing risk: traffic, weather, rider rating/experience, and restaurant rating availability at checkout should be confirmed operationally.\n"
        "- Dataset is randomly split for CV; if rows contain time or rider/customer groups, future validation should use chronological/grouped folds.\n", encoding="utf-8")
    print(json.dumps({"best_regression": best_r, "best_classification": best_c,
                      "score": score, "promise_engine": promise_metrics,
                      "tuning": tuning_records}, indent=2, default=float))


if __name__ == "__main__":
    run()
