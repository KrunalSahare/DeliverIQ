"""DeliverIQ prediction dashboard. Run from the repository root with Streamlit."""
import json
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
from config import FEATURES, CATEGORICAL, NUMERICAL, TRAIN_PATH, OUT
from promise_engine import generate_delivery_promise


st.set_page_config(page_title="DeliverIQ", page_icon="🛵", layout="wide")
st.title("DeliverIQ")
st.caption("Delivery time and low-rating risk predictions")


@st.cache_resource
def load_artifacts():
    import joblib
    reg_path = OUT["models"] / "regression" / "best_regression_model.joblib"
    clf_path = OUT["models"] / "classification" / "best_classification_model.joblib"
    with open(OUT["models"] / "regression" / "metadata.json", encoding="utf-8") as f:
        metadata = json.load(f)
    return joblib.load(reg_path), joblib.load(clf_path), metadata


@st.cache_data
def training_frame():
    return pd.read_csv(TRAIN_PATH)


try:
    regression_model, classification_model, metadata = load_artifacts()
    historical = training_frame()
except Exception as exc:
    st.error(f"Trained model artifacts are not available. Run `python src/train.py` first. Details: {exc}")
    st.stop()

overview, performance, predict, explain = st.tabs(
    ["Overview", "Performance", "Predict", "Explainability"])

with overview:
    st.subheader("Project overview")
    st.write("DeliverIQ estimates food delivery time and the probability of a low customer rating from order, location, traffic, weather, and rider inputs.")
    c1, c2, c3 = st.columns(3)
    c1.metric("Training rows", f"{len(historical):,}")
    c2.metric("Regression model", metadata["selected_regression"])
    c3.metric("Classification model", metadata["selected_classification"])
    st.info("Predictions reflect patterns in the supplied training data. Confirm that all input features are available at the time the prediction is made.")

with performance:
    st.subheader("Cross-validation performance")
    score = metadata["estimated_validation_score"]
    a, b, c = st.columns(3)
    a.metric("Combined leaderboard estimate", f"{score['score']:.2f}", help="50 × max(0, R²) + 50 × max(0, 2 × ROC-AUC − 1)")
    b.metric("Regression R²", f"{score['r2']:.4f}")
    c.metric("Classification ROC-AUC", f"{score['roc_auc']:.4f}")
    st.caption("Five-fold training cross-validation estimate; not a private leaderboard score.")
    for image_name in ["regression_model_comparison.png", "classification_model_comparison.png", "regression_diagnostics.png", "classification_diagnostics.png"]:
        image_path = OUT["reports"] / "figures" / image_name
        if image_path.exists():
            st.image(str(image_path), caption=image_name.replace("_", " ").replace(".png", "").title(), width="stretch")
    for task, filename in [("Regression", "regression_cv.csv"), ("Classification", "classification_cv.csv")]:
        path = OUT["reports"] / "model_comparison" / filename
        if path.exists():
            st.subheader(f"{task} comparison table")
            st.dataframe(pd.read_csv(path), width="stretch", hide_index=True)

with predict:
    st.subheader("Order prediction")
    st.write("Enter the order and operating conditions. Both models use the trained pipeline’s imputation and feature engineering.")
    with st.form("prediction_form"):
        values = {}
        cols = st.columns(3)
        for index, name in enumerate(FEATURES):
            widget = cols[index % 3]
            if name in CATEGORICAL:
                choices = sorted(historical[name].dropna().astype(str).unique().tolist())
                values[name] = widget.selectbox(name.replace("_", " ").title(), choices)
            else:
                series = pd.to_numeric(historical[name], errors="coerce")
                low, high = float(series.min()), float(series.max())
                default = float(series.median())
                step = .1 if name.endswith("_km") or "rating" in name else 1.0
                values[name] = widget.number_input(name.replace("_", " ").title(), min_value=low, max_value=high,
                                                   value=default, step=step)
        submitted = st.form_submit_button("Predict")
    if submitted:
        row = pd.DataFrame([{name: values[name] for name in FEATURES}], columns=FEATURES)
        minutes = float(regression_model.predict(row)[0])
        probability = float(classification_model.predict_proba(row)[0, 1])
        if probability < .25:
            risk = "Lower"
        elif probability < .60:
            risk = "Moderate"
        else:
            risk = "Higher"
        left, middle, right = st.columns(3)
        left.metric("Estimated delivery time", f"{minutes:.1f} min")
        middle.metric("Low-rating probability", f"{probability:.1%}")
        right.metric("Risk category", risk)
        st.caption("Risk bands are display categories applied to model probabilities: below 25%, 25–60%, and 60% or higher.")

        st.subheader("90% Delivery Promise Engine")
        try:
            promise = generate_delivery_promise(values)
            p1, p2, p3 = st.columns(3)
            p1.metric("Typical predicted delivery", f"{promise['typical_delivery_min']:.1f} min")
            p2.metric("90th-percentile estimate", f"{promise['raw_q90_min']:.1f} min")
            p3.metric("Customer-facing promise", f"{promise['calibrated_promise_min']:.1f} min")
            st.write(f"Your order is expected to arrive within {promise['calibrated_promise_min']:.0f} minutes.")
            st.caption(f"Calibration scope: {promise['calibration_scope']}; applied group correction: {promise['group_adjustment_min']:+.1f} min.")
            promise_metrics_path = OUT["models"] / "promise" / "validation_metrics.json"
            if promise_metrics_path.exists():
                promise_metrics = json.loads(promise_metrics_path.read_text(encoding="utf-8"))
                a, b, c = st.columns(3)
                a.metric("Target coverage", f"{promise['target_coverage']:.0%}")
                b.metric("Observed validation coverage", f"{promise_metrics['coverage']:.1%}")
                c.metric("Average promise buffer", f"{promise_metrics['average_promise_buffer_min']:.1f} min")
                st.caption("Observed coverage is a cross-fitted population estimate. It does not guarantee the arrival time of this order.")
            st.caption("The promise is a duration from checkout. No clock-time deadline is inferred from order hour alone.")
        except FileNotFoundError:
            st.info("Promise Engine artifacts are not available yet. Run `python src/train.py` to train them.")

with explain:
    st.subheader("Model explainability")
    st.write("Permutation importance measures how much validation score decreases when one input feature is shuffled. It describes predictive association, not causation.")
    for image_name in ["regression_feature_importance.png", "classification_feature_importance.png"]:
        image_path = OUT["reports"] / "figures" / image_name
        if image_path.exists():
            st.image(str(image_path), caption=image_name.replace("_", " ").replace(".png", "").title(), width="stretch")
    for filename in ["regression_permutation_importance.csv", "classification_permutation_importance.csv"]:
        path = OUT["reports"] / "model_comparison" / filename
        if path.exists():
            st.dataframe(pd.read_csv(path), width="stretch", hide_index=True)

with performance:
    st.subheader("90% Delivery Promise Engine")
    promise_metrics_path = OUT["models"] / "promise" / "validation_metrics.json"
    if promise_metrics_path.exists():
        promise_metrics = json.loads(promise_metrics_path.read_text(encoding="utf-8"))
        st.write(f"Untouched holdout coverage: **{promise_metrics['coverage']:.1%}** (Wilson 95% CI {promise_metrics['coverage_ci95_low']:.1%}–{promise_metrics['coverage_ci95_high']:.1%}); this is an estimate, not an individual guarantee.")
        a, b, c = st.columns(3)
        a.metric("Average promise", f"{promise_metrics['average_promise_min']:.1f} min")
        b.metric("Median promise", f"{promise_metrics['median_promise_min']:.1f} min")
        c.metric("Late orders", f"{promise_metrics['late_orders']:,} / {promise_metrics['n']:,}")
        promise_metadata_path = OUT["models"] / "promise" / "metadata.json"
        if promise_metadata_path.exists():
            promise_metadata = json.loads(promise_metadata_path.read_text(encoding="utf-8"))
            st.caption(f"Selected calibration: {promise_metadata['calibration_strategy']}; group minimum: {promise_metadata['group_calibration_minimum_n']}; development selection with untouched holdout validation.")
        for image_name in ["promise_validation.png", "promise_city_coverage.png", "promise_traffic_coverage.png", "promise_frontier.png", "promise_key_subgroups.png"]:
            image_path = OUT["reports"] / "figures" / image_name
            if image_path.exists():
                st.image(str(image_path), caption=image_name.replace("_", " ").replace(".png", "").title(), width="stretch")
        for filename in ["promise_engine_comparison.csv", "promise_engine_segments.csv", "promise_engine_frontier_segments.csv"]:
            path = OUT["reports"] / "model_comparison" / filename if "comparison" in filename else OUT["reports"] / filename
            if path.exists():
                st.dataframe(pd.read_csv(path), width="stretch", hide_index=True)
    else:
        st.info("Train the Promise Engine with `python src/train.py` to generate validation metrics and charts.")
