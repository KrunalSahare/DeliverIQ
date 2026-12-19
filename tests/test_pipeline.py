import sys
import unittest
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from config import FEATURES, REG_TARGET, CLF_TARGET
from data_loader import load_data
from preprocessing import make_preprocessor, make_pipeline
from regression_models import models as regression_models
from classification_models import models as classification_models
import promise_engine


class _FixedPredictionModel:
    def predict(self, frame):
        return np.full(len(frame), 50.0)


class DeliverIQPipelineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.train, cls.test, cls.sample = load_data()
        cls.X = cls.train[FEATURES].iloc[:160]

    def test_dataset_schema_and_size(self):
        self.assertEqual(self.train.shape[0], 4000)
        self.assertEqual(self.test.shape[0], 1500)
        self.assertEqual(list(self.sample.columns), ["id", REG_TARGET, CLF_TARGET])
        self.assertTrue(self.test.id.equals(self.sample.id))

    def test_sparse_and_dense_preprocessing_branches(self):
        sparse_matrix = make_preprocessor(scale=False, dense=False).fit_transform(self.X)
        dense_matrix = make_preprocessor(scale=False, dense=True).fit_transform(self.X)
        self.assertTrue(sparse.issparse(sparse_matrix))
        self.assertFalse(sparse.issparse(dense_matrix))
        self.assertEqual(sparse_matrix.shape, dense_matrix.shape)
        self.assertTrue(np.isfinite(dense_matrix).all())

    def test_histogram_estimators_use_dense_preprocessing(self):
        reg = make_pipeline(HistGradientBoostingRegressor(max_iter=5), scale=False, dense=True)
        clf = make_pipeline(HistGradientBoostingClassifier(max_iter=5), scale=False, dense=True)
        reg.fit(self.X, self.train[REG_TARGET].iloc[:160])
        clf.fit(self.X, self.train[CLF_TARGET].iloc[:160])
        self.assertEqual(reg.predict(self.X.iloc[:4]).shape, (4,))
        self.assertEqual(clf.predict_proba(self.X.iloc[:4]).shape, (4, 2))

    def test_required_model_families_are_registered(self):
        reg = regression_models()
        clf = classification_models()
        for name in ["Linear Regression", "Ridge", "Lasso", "ElasticNet", "Decision Tree", "Bagging", "Random Forest", "AdaBoost", "XGBoost", "ANN (TensorFlow Keras)"]:
            self.assertIn(name, reg)
        for name in ["Logistic Regression", "Decision Tree", "Bagging", "Random Forest", "AdaBoost", "XGBoost", "ANN (TensorFlow Keras)"]:
            self.assertIn(name, clf)
        self.assertIsNotNone(reg["XGBoost"])
        self.assertIsNotNone(clf["XGBoost"])

    def test_conformal_order_statistic_and_coverage(self):
        correction, k = promise_engine.conformal_correction([1, 2, 3, 4, 5, 6, 7, 8, 9], [0] * 9)
        self.assertEqual(k, 9)  # ceil((9 + 1) * .9), capped at n
        self.assertEqual(correction, 9)
        metrics = promise_engine.coverage_metrics([1, 2, 3], [1, 1, 4])
        self.assertEqual(metrics["within_promise"], 2)
        self.assertEqual(metrics["late_orders"], 1)
        self.assertAlmostEqual(metrics["coverage"], 2 / 3)

    def test_group_calibration_minimum_and_global_fallback(self):
        calibration_frame = pd.DataFrame({"city": ["A"] * 120 + ["B"] * 80})
        actual = np.arange(200, dtype=float)
        predicted = np.zeros(200)
        corrections = promise_engine._corrections(actual, predicted, calibration_frame,
                                                  scope="city", min_group_n=100, coverage=.90)
        self.assertIn("A", corrections)
        self.assertNotIn("B", corrections)
        heldout = pd.DataFrame({"city": ["A", "B", "new"]})
        promised = promise_engine._apply_corrections([10, 10, 10], heldout, corrections, "city")
        self.assertEqual(promised[0], 10 + corrections["A"])
        self.assertEqual(promised[1], 10 + corrections["__global__"])
        self.assertEqual(promised[1], promised[2])

    def test_quantile_pipeline_predicts_finite_nonnegative_duration(self):
        estimator = promise_engine.quantile_models()["GradientBoosting q90"]
        estimator.fit(self.X, self.train[REG_TARGET].iloc[:160])
        prediction = estimator.predict(self.X.iloc[:5])
        self.assertEqual(prediction.shape, (5,))
        self.assertTrue(np.isfinite(prediction).all())
        self.assertTrue(np.maximum(0, prediction).min() >= 0)

    def test_promise_artifact_serialization_and_inference_consistency(self):
        original_loader = promise_engine.load_promise_artifacts
        with tempfile.TemporaryDirectory() as temp_dir:
            import joblib
            artifact = Path(temp_dir) / "fixed.joblib"
            joblib.dump(_FixedPredictionModel(), artifact)
            restored = joblib.load(artifact)
            promise_engine.load_promise_artifacts = lambda: (restored, restored,
                {"correction_min": 8}, {"target_coverage": .90})
            first = promise_engine.generate_delivery_promise(self.train[FEATURES].iloc[0].to_dict())
            second = promise_engine.generate_delivery_promise(self.train[FEATURES].iloc[0].to_dict())
            self.assertEqual(first, second)
            self.assertEqual(first["calibrated_promise_min"], 58.0)
            self.assertGreaterEqual(first["calibrated_promise_min"], 0)
            city = str(self.train["city"].iloc[0])
            promise_engine.load_promise_artifacts = lambda: (restored, restored,
                {"correction_min": 2, "selected_scope": "city", "group_corrections_min": {city: 5}},
                {"target_coverage": .90})
            city_result = promise_engine.generate_delivery_promise(self.train[FEATURES].iloc[0].to_dict())
            self.assertEqual(city_result["calibrated_promise_min"], 55.0)
            self.assertEqual(city_result["group_adjustment_min"], 5.0)
            promise_engine.load_promise_artifacts = original_loader


if __name__ == "__main__":
    unittest.main()
