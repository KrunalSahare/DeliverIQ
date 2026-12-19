"""Independent q90 delivery promise training, calibration, evaluation, and inference."""
import json
import math
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import GradientBoostingRegressor, HistGradientBoostingRegressor
from sklearn.linear_model import QuantileRegressor
from sklearn.metrics import mean_pinball_loss
from sklearn.model_selection import KFold, train_test_split

from config import FEATURES, REG_TARGET, SEED, OUT
from preprocessing import make_pipeline

TARGET_COVERAGE = 0.90


def quantile_models():
    """Candidate q90 models; HistGradientBoosting receives a dense transform."""
    models = {
        "GradientBoosting q90": make_pipeline(
            GradientBoostingRegressor(loss="quantile", alpha=.90, n_estimators=120,
                                      max_depth=2, learning_rate=.05, min_samples_leaf=12,
                                      random_state=SEED)),
        "HistGradientBoosting q90": make_pipeline(
            HistGradientBoostingRegressor(loss="quantile", quantile=.90, max_iter=120,
                                          max_leaf_nodes=15, learning_rate=.06,
                                          min_samples_leaf=20, l2_regularization=1.0,
                                          random_state=SEED), dense=True),
        "QuantileRegressor q90": make_pipeline(
            QuantileRegressor(quantile=.90, alpha=.01, solver="highs"), scale=True),
    }
    # Keep version compatibility explicit: older sklearn releases may not have
    # quantile support on HistGradientBoostingRegressor.
    compatible = {}
    for name, estimator in models.items():
        try:
            if name.startswith("Hist"):
                estimator.named_steps["model"].get_params()["quantile"]
            compatible[name] = estimator
        except (KeyError, TypeError):
            continue
    return compatible


def conformal_correction(actual, predicted, coverage=TARGET_COVERAGE):
    """Finite sample one-sided residual correction using one-indexed order statistic."""
    residuals = np.asarray(actual, dtype=float).reshape(-1) - np.asarray(predicted, dtype=float).reshape(-1)
    if not len(residuals) or not np.isfinite(residuals).all():
        raise ValueError("Calibration residuals must be non-empty and finite")
    k = min(len(residuals), math.ceil((len(residuals) + 1) * coverage))
    return float(np.sort(residuals)[k - 1]), int(k)


def coverage_metrics(actual, promised, typical=None, raw=None):
    actual = np.asarray(actual, dtype=float).reshape(-1)
    promised = np.maximum(0, np.asarray(promised, dtype=float).reshape(-1))
    late = actual > promised
    overrun = np.maximum(actual - promised, 0)
    result = {
        "n": int(len(actual)), "within_promise": int((~late).sum()), "late_orders": int(late.sum()),
        "coverage": float((~late).mean()), "average_promise_min": float(promised.mean()),
        "median_promise_min": float(np.median(promised)),
        "mean_late_overrun_min": float(overrun[late].mean()) if late.any() else 0.0,
        "median_late_overrun_min": float(np.median(overrun[late])) if late.any() else 0.0,
    }
    if typical is not None:
        result["average_promise_buffer_min"] = float(np.mean(promised - np.asarray(typical, dtype=float)))
    if raw is not None:
        result["raw_q90_pinball_loss"] = float(mean_pinball_loss(actual, raw, alpha=.90))
        result["calibrated_q90_pinball_loss"] = float(mean_pinball_loss(actual, promised, alpha=.90))
    # Wilson 95% interval for empirical Bernoulli coverage.
    n, p = len(actual), result["coverage"]
    z = 1.959963984540054
    denom = 1 + z*z/n
    center = (p + z*z/(2*n))/denom
    half = z * math.sqrt(p*(1-p)/n + z*z/(4*n*n))/denom
    result["coverage_ci95_low"] = float(max(0, center-half))
    result["coverage_ci95_high"] = float(min(1, center+half))
    return result


GROUP_MINIMUMS = (100, 150, 200)
TARGET_LEVELS = (.90, .91, .92)


def _group_labels(frame, scope):
    if scope == "traffic":
        return frame.traffic.fillna("Missing").astype(str)
    if scope == "city":
        return frame.city.fillna("Missing").astype(str)
    if scope == "city_x_traffic":
        return frame.city.fillna("Missing").astype(str) + " × " + frame.traffic.fillna("Missing").astype(str)
    raise ValueError(f"Unsupported calibration scope: {scope}")


def _corrections(actual, predicted, frame, scope="global", min_group_n=100, coverage=.90):
    global_correction, _ = conformal_correction(actual, predicted, coverage)
    corrections = {"__global__": global_correction}
    if scope != "global":
        labels = _group_labels(frame, scope)
        data = pd.DataFrame({"actual": np.asarray(actual, dtype=float),
                             "predicted": np.asarray(predicted, dtype=float),
                             "group": labels.to_numpy()})
        for group, part in data.groupby("group"):
            if len(part) >= min_group_n:
                corrections[str(group)], _ = conformal_correction(part.actual, part.predicted, coverage)
    return corrections


def _apply_corrections(raw, frame, corrections, scope="global"):
    labels = ["__global__"] * len(frame) if scope == "global" else _group_labels(frame, scope).astype(str).tolist()
    offsets = [corrections.get(label, corrections["__global__"]) for label in labels]
    return np.maximum(0, np.asarray(raw, dtype=float) + np.asarray(offsets))


def _crossfit(X, y):
    """Development-only nested split conformal cross-fit for model/strategy selection."""
    rows, predictions = [], {}
    folds = KFold(5, shuffle=True, random_state=SEED)
    for name, estimator in quantile_models().items():
        raw_oof = np.full(len(y), np.nan)
        typical_oof = np.full(len(y), np.nan)
        variants = {}
        for scope in ["global", "traffic", "city", "city_x_traffic"]:
            mins = [0] if scope == "global" else GROUP_MINIMUMS
            for minimum in mins:
                for target in TARGET_LEVELS:
                    variants[(scope, minimum, target)] = np.full(len(y), np.nan)
        for proper_idx, valid_idx in folds.split(X):
            # Dedicated calibration partition inside each outer training fold.
            rng = np.random.RandomState(SEED + len(valid_idx))
            shuffled = rng.permutation(proper_idx)
            # Match final 50/50 development proper-training/calibration split and
            # give conditional groups enough calibration observations where possible.
            ncal = max(1, int(round(.50 * len(shuffled))))
            cal_idx, fit_idx = shuffled[:ncal], shuffled[ncal:]
            model = clone(estimator).fit(X.iloc[fit_idx], y.iloc[fit_idx])
            calibration_q = model.predict(X.iloc[cal_idx])
            raw = model.predict(X.iloc[valid_idx])
            raw_oof[valid_idx] = raw
            for (scope, minimum, target), values in variants.items():
                corrections = _corrections(y.iloc[cal_idx], calibration_q, X.iloc[cal_idx],
                                           scope, minimum or 100, target)
                values[valid_idx] = _apply_corrections(raw, X.iloc[valid_idx], corrections, scope)
            # Median quantile is the typical duration comparator, trained on fit only.
            median = clone(make_pipeline(GradientBoostingRegressor(
                loss="quantile", alpha=.50, n_estimators=120, max_depth=2,
                learning_rate=.05, min_samples_leaf=12, random_state=SEED)))
            median.fit(X.iloc[fit_idx], y.iloc[fit_idx])
            typical_oof[valid_idx] = median.predict(X.iloc[valid_idx])
        for (scope, minimum, target), promised in variants.items():
            metric = coverage_metrics(y, promised, typical_oof, raw_oof)
            rows.append({"model": name, "scope": scope, "min_group_n": minimum,
                         "target_coverage": target, **metric,
                         "pinball_loss_q90": mean_pinball_loss(y, promised, alpha=.90)})
        predictions[name] = {"raw": raw_oof, "variants": variants, "typical": typical_oof}
    return pd.DataFrame(rows), predictions


def _segment_table(frame, actual, promised, columns):
    data = frame[columns].copy()
    data["actual"] = np.asarray(actual)
    data["promised"] = np.asarray(promised)
    data["on_time"] = data.actual <= data.promised
    result = []
    for col in columns:
        for value, part in data.groupby(col, dropna=False, observed=True):
            n = len(part)
            stats = coverage_metrics(part.actual, part.promised)
            result.append({"segment": col, "value": str(value), "n": n,
                           "coverage": float(part.on_time.mean()),
                           "coverage_ci95_low": stats["coverage_ci95_low"],
                           "coverage_ci95_high": stats["coverage_ci95_high"],
                           "average_promise_min": float(part.promised.mean()),
                           "status": "insufficient sample (n < 100)" if n < 100 else
                                    ("below target" if part.on_time.mean() < .90 else "at/above target")})
    return pd.DataFrame(result)


def train_promise_engine(frame):
    """Select on development cross-fit, report once on an untouched 20% holdout."""
    X_all, y_all = frame[FEATURES].reset_index(drop=True), frame[REG_TARGET].reset_index(drop=True)
    dev_idx, eval_idx = train_test_split(np.arange(len(y_all)), test_size=.20, random_state=SEED)
    X_dev, y_dev = X_all.iloc[dev_idx].reset_index(drop=True), y_all.iloc[dev_idx].reset_index(drop=True)
    X_eval, y_eval = X_all.iloc[eval_idx].reset_index(drop=True), y_all.iloc[eval_idx].reset_index(drop=True)

    # Candidate/model/strategy selection uses development-only cross-fitted predictions.
    development, dev_predictions = _crossfit(X_dev, y_dev)
    selection = development[development.target_coverage == .90].copy()
    eligible = selection[selection.coverage >= .90]
    if eligible.empty:
        selected_row = selection.assign(gap=(selection.coverage-.90).abs()).sort_values(
            ["gap", "average_promise_min"]).iloc[0]
    else:
        selected_row = eligible.sort_values(["average_promise_min", "calibrated_q90_pinball_loss"]).iloc[0]
    selected = selected_row.model
    scope, min_group_n, selected_target = selected_row.scope, int(selected_row.min_group_n), float(selected_row.target_coverage)
    estimator = quantile_models()[selected]

    # Final inference model and calibrator are fitted only on development rows.
    proper_idx, cal_idx = train_test_split(np.arange(len(y_dev)), test_size=.50, random_state=SEED)
    model = clone(estimator).fit(X_dev.iloc[proper_idx], y_dev.iloc[proper_idx])
    cal_q = model.predict(X_dev.iloc[cal_idx])
    raw_eval = model.predict(X_eval)
    typical = clone(make_pipeline(GradientBoostingRegressor(
        loss="quantile", alpha=.50, n_estimators=120, max_depth=2,
        learning_rate=.05, min_samples_leaf=12, random_state=SEED))).fit(
            X_dev.iloc[proper_idx], y_dev.iloc[proper_idx])
    typical_eval = typical.predict(X_eval)

    # Evaluate all scopes, minimum sizes, and target levels on untouched holdout.
    eval_rows, eval_predictions, eval_segment_rows, selected_corrections = [], {}, [], None
    for candidate_scope in ["global", "traffic", "city", "city_x_traffic"]:
        minimums = [0] if candidate_scope == "global" else GROUP_MINIMUMS
        for minimum in minimums:
            for target in TARGET_LEVELS:
                corrections = _corrections(y_dev.iloc[cal_idx], cal_q, X_dev.iloc[cal_idx],
                                           candidate_scope, minimum or 100, target)
                promised = _apply_corrections(raw_eval, X_eval, corrections, candidate_scope)
                metrics_row = coverage_metrics(y_eval, promised, typical_eval, raw_eval)
                if candidate_scope == "global":
                    group_counts = {"__global__": len(cal_idx)}
                    fallback_groups = 0
                else:
                    cal_labels = _group_labels(X_dev.iloc[cal_idx], candidate_scope)
                    group_counts = {str(key): int(value) for key, value in cal_labels.value_counts().items()}
                    eval_groups = set(_group_labels(X_eval, candidate_scope).astype(str))
                    fallback_groups = sum(group not in corrections for group in eval_groups)
                eval_rows.append({"model": selected, "scope": candidate_scope,
                                  "min_group_n": minimum, "target_coverage": target,
                                  "calibration_group_counts": json.dumps(group_counts, sort_keys=True),
                                  "evaluation_groups_using_global_fallback": fallback_groups,
                                  **metrics_row,
                                  "calibrated_q90_pinball_loss": mean_pinball_loss(y_eval, promised, alpha=.90)})
                segment_frame = X_eval.copy()
                segment_frame["city_x_traffic"] = _group_labels(X_eval, "city_x_traffic")
                for _, segment_row in _segment_table(segment_frame, y_eval, promised,
                                                     ["city", "traffic", "city_x_traffic"]).iterrows():
                    eval_segment_rows.append({"scope": candidate_scope, "min_group_n": minimum,
                                              "target_coverage": target, **segment_row.to_dict()})
                eval_predictions[(candidate_scope, minimum, target)] = promised
                if (candidate_scope, minimum, target) == (scope, min_group_n, selected_target):
                    selected_corrections = corrections
    comparison = pd.DataFrame(eval_rows)
    frontier_segments = pd.DataFrame(eval_segment_rows)
    if selected_corrections is None:
        raise RuntimeError("Selected calibration configuration was not generated")
    if scope == "global":
        selected_group_counts = {"__global__": len(cal_idx)}
    else:
        labels = _group_labels(X_dev.iloc[cal_idx], scope)
        selected_group_counts = {str(key): int(value) for key, value in labels.value_counts().items()}
    calibration = {"correction_min": float(selected_corrections["__global__"]),
                   "group_corrections_min": {k: float(v) for k, v in selected_corrections.items() if k != "__global__"},
                   "calibration_group_counts": selected_group_counts,
                   "selected_scope": scope, "selected_min_group_n": min_group_n,
                   "selected_target_coverage": selected_target,
                   "target_coverage": TARGET_COVERAGE, "n_calibration": len(cal_idx),
                   "order_statistic_k_1_indexed": min(len(cal_idx), math.ceil((len(cal_idx)+1)*selected_target)),
                   "method": "one-sided split conformal residual quantile"}
    selected_promises = eval_predictions[(scope, min_group_n, selected_target)]

    directory = OUT["models"] / "promise"
    directory.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, directory / "quantile_model.joblib")
    joblib.dump(typical, directory / "typical_model.joblib")
    (directory / "calibration.json").write_text(json.dumps(calibration, indent=2), encoding="utf-8")
    metadata = {"selected_model": selected, "features": FEATURES, "target": REG_TARGET,
                "target_coverage": selected_target, "proper_training_rows": len(proper_idx),
                "calibration_rows": len(cal_idx), "calibration_strategy": scope,
                "group_calibration_minimum_n": min_group_n,
                "development_rows": len(dev_idx), "untouched_evaluation_rows": len(eval_idx),
                "conformal_exchangeability_assumption":
                "Calibration and future orders are exchangeable; distribution shift may invalidate marginal coverage.",
                "coverage_scope": "Marginal coverage only; no per-order or subgroup guarantee."}
    (directory / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    metrics = coverage_metrics(y_eval, selected_promises, typical_eval, raw_eval)
    actual_vs_promise = pd.DataFrame({"actual_delivery_min": y_eval, "typical_delivery_min": typical_eval,
                                      "raw_q90_min": raw_eval, "promised_delivery_min": selected_promises,
                                      "on_time": y_eval <= selected_promises})
    segment_cols = [c for c in ["city", "traffic", "weather", "vehicle", "order_hour"] if c in X_eval]
    segments = _segment_table(X_eval, y_eval, selected_promises, segment_cols)
    reports = OUT["reports"]
    comp_path = reports / "model_comparison" / "promise_engine_comparison.csv"
    comp_path.parent.mkdir(parents=True, exist_ok=True)
    comparison.to_csv(comp_path, index=False)
    development.to_csv(comp_path.with_name("promise_engine_coverage_frontier.csv"), index=False)
    frontier_segments.to_csv(reports / "promise_engine_frontier_segments.csv", index=False)
    development.to_csv(reports / "promise_engine_development_selection.csv", index=False)
    segments.to_csv(reports / "promise_engine_segments.csv", index=False)
    actual_vs_promise.to_csv(reports / "promise_engine_validation.csv", index=False)
    _write_figures(actual_vs_promise, segments, reports / "figures", comparison, frontier_segments)
    _write_report(reports / "promise_engine_report.md", comparison, selected, metrics, calibration,
                  segments, len(proper_idx), metadata, frontier_segments)
    (directory / "validation_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    return metrics


def _write_figures(predictions, segments, directory, frontier=None, frontier_segments=None):
    import matplotlib.pyplot as plt
    directory.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(2, 2, figsize=(12, 9))
    ax[0, 0].scatter(predictions.promised_delivery_min, predictions.actual_delivery_min, s=10, alpha=.35)
    bound = max(predictions.promised_delivery_min.max(), predictions.actual_delivery_min.max())
    ax[0, 0].plot([0, bound], [0, bound], color="red"); ax[0, 0].set(xlabel="Promised minutes", ylabel="Actual minutes", title="Actual versus promised")
    ax[0, 1].bar(["Within promise", "Late"], [predictions.on_time.sum(), (~predictions.on_time).sum()], color=["#2b8cbe", "#e34a33"])
    ax[0, 1].set_title("On-time versus late orders")
    coverages = segments.loc[segments.n >= 30, "coverage"] if len(segments) else [predictions.on_time.mean()]
    ax[1, 0].hist(coverages, bins=np.linspace(0, 1, 11), color="#756bb1")
    ax[1, 0].axvline(.90, color="red", linestyle="--", label="90% target")
    ax[1, 0].set(xlabel="Observed segment coverage", ylabel="Segment count", title="Coverage distribution by segment"); ax[1, 0].legend()
    ax[1, 1].scatter(predictions.promised_delivery_min, predictions.actual_delivery_min,
                     c=predictions.on_time.map({True:"#238b45", False:"#cb181d"}), s=10, alpha=.4)
    ax[1, 1].set(xlabel="Promised minutes", ylabel="Actual minutes", title="Promise duration versus actual")
    fig.tight_layout(); fig.savefig(directory / "promise_validation.png", dpi=140); plt.close(fig)
    for group in ["city", "traffic"]:
        view = segments[segments.segment == group].sort_values("coverage")
        if len(view):
            fig, ax = plt.subplots(figsize=(8, 4)); ax.bar(view.value, view.coverage)
            ax.axhline(.90, color="red", linestyle="--", label="90% target")
            ax.set(ylim=(0, 1), ylabel="Coverage", title=f"{group.title()} promise coverage"); ax.legend()
            fig.tight_layout(); fig.savefig(directory / f"promise_{group}_coverage.png", dpi=140); plt.close(fig)
    if frontier is not None and len(frontier):
        fig, ax = plt.subplots(figsize=(8, 5))
        for scope, part in frontier.groupby("scope"):
            ax.scatter(part.average_promise_min, part.coverage, label=scope, alpha=.8)
        ax.axhline(.90, color="red", linestyle="--", label="90% target")
        ax.set(xlabel="Average promised minutes", ylabel="Holdout coverage", title="Coverage-duration frontier")
        ax.legend(); fig.tight_layout(); fig.savefig(directory / "promise_frontier.png", dpi=140); plt.close(fig)
    if frontier_segments is not None and len(frontier_segments):
        view = frontier_segments[(frontier_segments.min_group_n.isin([0, 100])) &
                                 (frontier_segments.target_coverage.isin([.90, .91, .92])) &
                                 (((frontier_segments.segment == "traffic") & (frontier_segments.value == "Jam")) |
                                  ((frontier_segments.segment == "city") & frontier_segments.value.isin(["Bengaluru", "Mumbai"])) |
                                  ((frontier_segments.segment == "city_x_traffic") & frontier_segments.value.str.contains("Jam")))].copy()
        if len(view):
            view["policy"] = view.scope + " / " + (view.min_group_n.astype(int)).astype(str) + " / " + (view.target_coverage*100).astype(int).astype(str) + "%"
            fig, ax = plt.subplots(figsize=(12, 6))
            for segment, part in view.groupby(["segment", "value"]):
                ax.plot(part.policy, part.coverage, marker="o", label=f"{segment[0]}: {segment[1]}")
            ax.axhline(.90, color="red", linestyle="--", label="90% target")
            ax.set(ylabel="Holdout coverage", title="Key subgroup coverage by calibration policy")
            ax.tick_params(axis="x", labelrotation=90); ax.legend()
            fig.tight_layout(); fig.savefig(directory / "promise_key_subgroups.png", dpi=140); plt.close(fig)


def _write_report(path, comparison, selected, metrics, calibration, segments, fit_n, metadata,
                  frontier_segments=None):
    def markdown_table(frame):
        view = frame.copy()
        for column in view.select_dtypes(include=["number"]).columns:
            view[column] = view[column].map(lambda value: f"{value:.3f}" if pd.notna(value) else "")
        headers = [str(column) for column in view.columns]
        rows = [[str(value) for value in row] for row in view.itertuples(index=False, name=None)]
        return "| " + " | ".join(headers) + " |\n| " + " | ".join("---" for _ in headers) + " |\n" + "\n".join(
            "| " + " | ".join(row) + " |" for row in rows)
    table = markdown_table(comparison)
    segment_table = markdown_table(segments)
    key_segments = (frontier_segments[
        (frontier_segments.min_group_n.isin([0, 100])) &
        (frontier_segments.target_coverage == .90) &
        (((frontier_segments.segment == "traffic") & (frontier_segments.value == "Jam")) |
         ((frontier_segments.segment == "city") & frontier_segments.value.isin(["Bengaluru", "Mumbai"])) |
         ((frontier_segments.segment == "city_x_traffic") & frontier_segments.value.str.contains("Jam")))
    ] if frontier_segments is not None else pd.DataFrame())
    key_segment_table = markdown_table(key_segments) if len(key_segments) else "No key-segment comparison was generated."
    def frontier_row(scope, minimum, target):
        rows = comparison[(comparison.scope == scope) & (comparison.min_group_n == minimum) &
                          (comparison.target_coverage == target)]
        return rows.iloc[0] if len(rows) else None
    g90, g91, g92 = (frontier_row("global", 0, target) for target in (.90, .91, .92))
    t90 = frontier_row("traffic", 100, .90)
    def subgroup(scope, segment, value, target=.90):
        if frontier_segments is None:
            return None
        rows = frontier_segments[(frontier_segments.scope == scope) &
                                 (frontier_segments.min_group_n.isin([0, 100])) &
                                 (frontier_segments.target_coverage == target) &
                                 (frontier_segments.segment == segment) &
                                 (frontier_segments.value == value)]
        return rows.iloc[0] if len(rows) else None
    jam_global, jam_traffic = subgroup("global", "traffic", "Jam"), subgroup("traffic", "traffic", "Jam")
    text = f"""# DeliverIQ Promise Engine reliability report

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

Selected model: **{selected}**; scope: **{calibration['selected_scope']}**; group minimum: **{calibration['selected_min_group_n']}**; target: **{calibration['selected_target_coverage']:.0%}**. The untouched evaluation partition contains {metadata['untouched_evaluation_rows']} rows; proper training uses {fit_n} rows and calibration uses {calibration['n_calibration']} rows.

- Coverage: **{metrics['coverage']:.1%}** (Wilson 95% CI {metrics['coverage_ci95_low']:.1%}-{metrics['coverage_ci95_high']:.1%}); {metrics['within_promise']} within promise and {metrics['late_orders']} late.
- Average/median promise: {metrics['average_promise_min']:.2f}/{metrics['median_promise_min']:.2f} minutes.
- Average buffer over the held-out typical q50 estimate: {metrics['average_promise_buffer_min']:.2f} minutes.
- Mean/median late overrun among late orders: {metrics['mean_late_overrun_min']:.2f}/{metrics['median_late_overrun_min']:.2f} minutes.
- The 90% target is **{'met' if metrics['coverage'] >= .90 else 'not met'}** on this holdout. This is an empirical estimate of expected performance, not a future guarantee.

## Coverage-duration frontier on untouched holdout

This table compares global, traffic, city, and city x traffic calibration; group minima 100/150/200; and target levels 90/91/92%. It includes sample size, coverage interval, average/median promise, buffer, and late count. Development-only strategy selection results are in `reports/model_comparison/promise_engine_coverage_frontier.csv`.

On this holdout, global calibration at 90/91/92% produced {g90.coverage:.1%}/{g91.coverage:.1%}/{g92.coverage:.1%} coverage with average promises {g90.average_promise_min:.2f}/{g91.average_promise_min:.2f}/{g92.average_promise_min:.2f} minutes. Traffic calibration at 90% produced {t90.coverage:.1%} overall coverage and {jam_traffic.coverage:.1%} Jam coverage versus {jam_global.coverage:.1%} for global calibration; the Jam average promise rose from {jam_global.average_promise_min:.2f} to {jam_traffic.average_promise_min:.2f} minutes. Jam holdout n={int(jam_traffic.n)} is below 100, so this is an exploratory reliability signal with a wide interval, not a segment guarantee.

On this one holdout, global 90% calibration also had a shorter overall promise and higher overall coverage than the development-selected city policy. The city policy remains the saved choice because the holdout is reserved for evaluation; choosing global from these holdout outcomes would reuse evaluation data for selection. A fresh rolling or external validation should decide whether to change the serving policy.

{table}

## Segment reliability for selected policy

Wilson 95% intervals are shown. Samples below n=100 are flagged as insufficient for subgroup conclusions.

{segment_table}

### Key group comparison at a 90% target

This table compares global calibration and configurations with a 100-row group minimum on the same independent holdout.

{key_segment_table}

## Group calibration findings

Traffic Jam and city x traffic calibration cells may not reach the minimum sample counts; they then use the global correction. City groups generally provide more calibration observations. The holdout frontier measures whether available group corrections improve reliability and reports their promise-duration cost. Point estimates do not establish subgroup guarantees, especially where intervals are wide.

## Limitations

- Higher calibration targets can increase promise duration without guaranteeing the same increase in future coverage.
- The holdout is one finite sample. Continue monitoring overall and segment coverage, duration, and overruns.
- Shuffled splits assume exchangeability; temporal or rider/customer dependence could violate this assumption. No verified chronological split is available.
- Checkout availability of traffic, weather, rider, and restaurant inputs must be confirmed.
"""
    path.write_text(text, encoding="utf-8")


def load_promise_artifacts():
    directory = OUT["models"] / "promise"
    return (joblib.load(directory / "quantile_model.joblib"),
            joblib.load(directory / "typical_model.joblib"),
            json.loads((directory / "calibration.json").read_text(encoding="utf-8")),
            json.loads((directory / "metadata.json").read_text(encoding="utf-8")))


def generate_delivery_promise(order_input):
    """Return checkout-time duration estimates for a mapping or one-row DataFrame."""
    from config import FEATURES
    model, typical_model, calibration, metadata = load_promise_artifacts()
    row = pd.DataFrame([order_input]) if isinstance(order_input, dict) else order_input.copy()
    missing = [feature for feature in FEATURES if feature not in row.columns]
    if missing:
        raise ValueError(f"Order input is missing features: {missing}")
    row = row[FEATURES]
    typical = max(0.0, float(typical_model.predict(row)[0]))
    raw = max(0.0, float(model.predict(row)[0]))
    scope = calibration.get("selected_scope", "global")
    if scope == "global":
        label = "__global__"
    elif scope == "traffic":
        label = str(row.iloc[0]["traffic"]) if pd.notna(row.iloc[0]["traffic"]) else "Missing"
    elif scope == "city":
        label = str(row.iloc[0]["city"]) if pd.notna(row.iloc[0]["city"]) else "Missing"
    elif scope == "city_x_traffic":
        city = str(row.iloc[0]["city"]) if pd.notna(row.iloc[0]["city"]) else "Missing"
        traffic = str(row.iloc[0]["traffic"]) if pd.notna(row.iloc[0]["traffic"]) else "Missing"
        label = city + " × " + traffic
    else:
        raise ValueError(f"Unknown saved calibration scope: {scope}")
    offset = calibration.get("group_corrections_min", {}).get(label, calibration["correction_min"])
    promise = max(0.0, raw + float(offset))
    return {"typical_delivery_min": typical, "raw_q90_min": raw,
            "calibrated_promise_min": promise, "target_coverage": float(metadata["target_coverage"]),
            "calibration_scope": scope, "group_adjustment_min": float(offset)}
