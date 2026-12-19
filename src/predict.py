"""Predict both targets for a user-provided CSV containing id and all features."""
import argparse
import joblib
import numpy as np
import pandas as pd
from config import FEATURES, ID_COL, REG_TARGET, CLF_TARGET, EXPECTED_SUBMISSION, OUT


def predict(input_path, output_path):
    frame = pd.read_csv(input_path)
    required = [ID_COL] + FEATURES
    missing = [column for column in required if column not in frame.columns]
    if missing:
        raise ValueError(f"Input CSV is missing columns: {missing}")
    regression = joblib.load(OUT["models"] / "regression" / "best_regression_model.joblib")
    classification = joblib.load(OUT["models"] / "classification" / "best_classification_model.joblib")
    X = frame[FEATURES]
    result = pd.DataFrame({ID_COL: frame[ID_COL].to_numpy(),
                           REG_TARGET: regression.predict(X),
                           CLF_TARGET: classification.predict_proba(X)[:, 1]})
    if list(result.columns) != EXPECTED_SUBMISSION or not np.isfinite(result.iloc[:, 1:].to_numpy()).all():
        raise ValueError("Prediction output contains invalid columns or non-finite values")
    if not result[CLF_TARGET].between(0, 1).all():
        raise ValueError("Predicted probabilities must be between zero and one")
    result.to_csv(output_path, index=False)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input_csv", help="Input CSV with id and the 14 model features")
    parser.add_argument("output_csv", help="Path for id, delivery_min, low_rating predictions")
    args = parser.parse_args()
    output = predict(args.input_csv, args.output_csv)
    print(f"Wrote {len(output)} predictions to {args.output_csv}")
