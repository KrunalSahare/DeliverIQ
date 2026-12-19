from config import *
import pandas as pd

def load_data(train_path=TRAIN_PATH, test_path=TEST_PATH, sample_path=SAMPLE_PATH):
    train, test, sample = (pd.read_csv(p) for p in (train_path, test_path, sample_path))
    if list(train.columns) != EXPECTED_TRAIN:
        raise ValueError(f"Train schema mismatch: {list(train.columns)}")
    if list(test.columns) != EXPECTED_TEST:
        raise ValueError(f"Test schema mismatch: {list(test.columns)}")
    if list(sample.columns) != EXPECTED_SUBMISSION:
        raise ValueError(f"Submission schema mismatch: {list(sample.columns)}")
    if test[ID_COL].duplicated().any() or train[ID_COL].duplicated().any():
        raise ValueError("Duplicate IDs")
    if not test[ID_COL].reset_index(drop=True).equals(sample[ID_COL].reset_index(drop=True)):
        raise ValueError("Test and sample IDs/order do not match")
    if train[ID_COL].isna().any() or test[ID_COL].isna().any() or sample[ID_COL].isna().any():
        raise ValueError("IDs must not be missing")
    if train[[REG_TARGET, CLF_TARGET]].isna().any().any():
        raise ValueError("Missing target values")
    if not set(train[CLF_TARGET].unique()).issubset({0, 1}):
        raise ValueError("low_rating must be binary")
    missing = set(FEATURES) - set(train.columns)
    if missing:
        raise ValueError(f"Missing model features: {sorted(missing)}")
    return train, test, sample
