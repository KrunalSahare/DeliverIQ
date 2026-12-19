"""Fold-local, leakage-safe transformations for dense and sparse estimators."""
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler
from feature_engineering import add_features
from config import CATEGORICAL, NUMERICAL

def make_preprocessor(scale=True, dense=False):
    cats = CATEGORICAL + ["time_of_day", "traffic_weather", "distance_band"]
    nums = NUMERICAL + ["peak_hour", "weekend"]
    num_steps = [("imputer", SimpleImputer(strategy="median"))]
    if scale: num_steps.append(("scaler", StandardScaler()))
    encoder = OneHotEncoder(handle_unknown="ignore", sparse_output=not dense)
    columns = ColumnTransformer(
        [("num", Pipeline(num_steps), nums),
         ("cat", Pipeline([("imputer", SimpleImputer(strategy="most_frequent")), ("onehot", encoder)]), cats)],
        sparse_threshold=0.0 if dense else 1.0,
    )
    return Pipeline([("features", FunctionTransformer(add_features, validate=False)), ("columns", columns)])

def make_pipeline(model, scale=True, dense=False):
    return Pipeline([("preprocess", make_preprocessor(scale, dense=dense)), ("model", model)])
