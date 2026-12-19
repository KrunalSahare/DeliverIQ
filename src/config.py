"""Shared DeliverIQ schema and reproducibility settings."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "Data" / "raw"
TRAIN_PATH = DATA_DIR / "deliveriq_train.csv"
TEST_PATH = DATA_DIR / "deliveriq_test.csv"
SAMPLE_PATH = DATA_DIR / "deliveriq_sample_submission.csv"
SEED = 42
ID_COL = "id"
REG_TARGET = "delivery_min"
CLF_TARGET = "low_rating"
CATEGORICAL = ["city", "weekday", "weather", "traffic", "vehicle"]
NUMERICAL = ["distance_km", "restaurant_prep_min", "items", "order_hour",
             "rider_rating", "rider_experience_months", "festival_day",
             "multiple_deliveries", "restaurant_rating"]
FEATURES = CATEGORICAL + NUMERICAL
EXPECTED_TRAIN = [ID_COL, "city", "distance_km", "restaurant_prep_min", "items", "order_hour", "weekday", "weather", "traffic", "rider_rating", "rider_experience_months", "vehicle", "festival_day", "multiple_deliveries", "restaurant_rating", REG_TARGET, CLF_TARGET]
EXPECTED_TEST = [ID_COL, "city", "distance_km", "restaurant_prep_min", "items", "order_hour", "weekday", "weather", "traffic", "rider_rating", "rider_experience_months", "vehicle", "festival_day", "multiple_deliveries", "restaurant_rating"]
EXPECTED_SUBMISSION = [ID_COL, REG_TARGET, CLF_TARGET]
OUT = {"models": ROOT / "models", "reports": ROOT / "reports",
       "submissions": ROOT / "submissions"}
