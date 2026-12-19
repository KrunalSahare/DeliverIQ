"""Unit tests for supplemental regression and boosting experiments."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from sklearn.compose import TransformedTargetRegressor
from sklearn.linear_model import Ridge

from advanced_experiments import _make_linear_pipeline, _make_poly_pipeline, _make_xgb
from config import CATEGORICAL, NUMERICAL
from feature_engineering import add_features


class AdvancedExperimentTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        rng = np.random.default_rng(42)
        n = 96
        cls.X = pd.DataFrame({
            "city": rng.choice(["Bengaluru", "Mumbai", "Delhi"], n),
            "weekday": rng.choice(["Mon", "Tue", "Sat", "Sun"], n),
            "weather": rng.choice(["Clear", "Rain", None], n, p=[0.55, 0.35, 0.10]),
            "traffic": rng.choice(["Low", "Medium", "Jam"], n),
            "vehicle": rng.choice(["motorbike", "scooter", "bicycle"], n),
            "distance_km": rng.uniform(0.5, 15, n),
            "restaurant_prep_min": rng.integers(5, 45, n),
            "items": rng.integers(1, 9, n),
            "order_hour": rng.integers(0, 24, n),
            "rider_rating": rng.uniform(2.5, 5.0, n),
            "rider_experience_months": rng.integers(1, 72, n),
            "festival_day": rng.integers(0, 2, n),
            "multiple_deliveries": rng.integers(0, 3, n),
            "restaurant_rating": rng.uniform(2.5, 5.0, n),
        })
        cls.y = (18 + 2.1 * cls.X["distance_km"] + 0.55 * cls.X["restaurant_prep_min"]
                 + rng.normal(0, 3, n)).clip(8, None)

    def test_polynomial_pipeline_fits_and_predicts_finite_minutes(self):
        model = _make_poly_pipeline(degree=2, estimator=Ridge(alpha=10.0))
        model.fit(self.X, self.y)
        pred = model.predict(self.X.iloc[:12])
        self.assertEqual(pred.shape, (12,))
        self.assertTrue(np.isfinite(pred).all())

    def test_log_target_wrapper_returns_original_target_scale(self):
        base = _make_poly_pipeline(degree=2, estimator=Ridge(alpha=10.0))
        model = TransformedTargetRegressor(
            regressor=base, func=np.log1p, inverse_func=np.expm1, check_inverse=False
        )
        model.fit(self.X, self.y)
        pred_minutes = model.predict(self.X.iloc[:10])
        self.assertEqual(pred_minutes.shape, (10,))
        self.assertTrue(np.isfinite(pred_minutes).all())
        self.assertTrue((pred_minutes > 0).all())

    def test_feature_engineering_preserves_expected_inputs_and_adds_terms(self):
        transformed = add_features(self.X.head(8))
        self.assertTrue({"peak_hour", "weekend", "time_of_day", "traffic_weather", "distance_band"}.issubset(transformed.columns))
        self.assertTrue(set(CATEGORICAL + NUMERICAL).issubset(transformed.columns))


    def test_generated_regression_comparison_covers_raw_log_and_polynomial(self):
        path = ROOT / "reports" / "model_comparison" / "regression_target_scale_comparison.csv"
        self.assertTrue(path.exists(), "Run src/advanced_experiments.py before checking generated reports")
        result = pd.read_csv(path)
        self.assertTrue({"raw", "log1p"}.issubset(set(result.target_scale)))
        self.assertTrue((result.polynomial_degree >= 2).any())
        self.assertTrue((result.status == "ok").all())

    def test_generated_boosting_reports_contain_successful_early_stopping(self):
        path = ROOT / "reports" / "model_comparison" / "xgboost_early_stopping.csv"
        self.assertTrue(path.exists(), "XGBoost early-stopping report is missing")
        result = pd.read_csv(path)
        self.assertEqual(set(result.task), {"regression", "classification"})
        self.assertTrue((result.status == "ok").all())
        self.assertTrue(result.stopped_early.astype(bool).all())
        self.assertTrue((result.best_iteration_1based < result.best_iteration_1based.max() + 1).all())

    def test_xgboost_estimators_are_configured_for_eval_set_early_stopping(self):
        try:
            from xgboost import XGBClassifier, XGBRegressor
        except ImportError:
            self.skipTest("XGBoost is not installed in this environment")
        params = {"max_depth": 2, "learning_rate": 0.08, "min_child_weight": 2,
                  "subsample": 0.9, "colsample_bytree": 0.85, "reg_lambda": 4.0}
        reg = _make_xgb("regression", params, early_stopping_rounds=25)
        clf = _make_xgb("classification", params, early_stopping_rounds=25)
        self.assertIsInstance(reg, XGBRegressor)
        self.assertIsInstance(clf, XGBClassifier)
        self.assertEqual(reg.get_params()["early_stopping_rounds"], 25)
        self.assertEqual(clf.get_params()["early_stopping_rounds"], 25)
        self.assertEqual(reg.get_params()["n_estimators"], 2000)
        self.assertEqual(clf.get_params()["n_estimators"], 700)


if __name__ == "__main__":
    unittest.main()
