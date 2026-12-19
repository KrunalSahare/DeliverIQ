import numpy as np
from sklearn.metrics import (r2_score, mean_squared_error, mean_absolute_error, roc_auc_score,
 accuracy_score, precision_score, recall_score, f1_score)

def leaderboard_score(r2, auc):
    gini = 2 * auc - 1
    return {"r2": float(r2), "roc_auc": float(auc), "gini": float(gini),
      "regression_contribution": 50 * max(0., float(r2)),
      "classification_contribution": 50 * max(0., float(gini)),
      "score": 50 * max(0., float(r2)) + 50 * max(0., float(gini))}

def regression_metrics(y, p):
    return {"r2": r2_score(y,p), "rmse": mean_squared_error(y,p)**.5, "mae": mean_absolute_error(y,p)}

def classification_metrics(y, p, threshold=.5):
    label = np.asarray(p) >= threshold
    return {"roc_auc": roc_auc_score(y,p), "accuracy": accuracy_score(y,label),
      "precision": precision_score(y,label,zero_division=0), "recall": recall_score(y,label,zero_division=0),
      "f1": f1_score(y,label,zero_division=0)}
