"""Print the saved training-only cross-validation leaderboard."""
import json
import pandas as pd
from config import OUT
from evaluation import leaderboard_score


def main():
    root = OUT["reports"] / "model_comparison"
    reg = pd.read_csv(root / "regression_cv.csv")
    clf = pd.read_csv(root / "classification_cv.csv")
    reg = reg[reg.status == "ok"].sort_values("r2_mean", ascending=False)
    clf = clf[clf.status == "ok"].sort_values("roc_auc_mean", ascending=False)
    if reg.empty or clf.empty:
        raise RuntimeError("No successful CV results. Run `python src/train.py` first.")
    score = leaderboard_score(float(reg.iloc[0].r2_mean), float(clf.iloc[0].roc_auc_mean))
    print("Regression CV leaderboard:\n", reg.to_string(index=False))
    print("\nClassification CV leaderboard:\n", clf.to_string(index=False))
    print("\nCombined score estimate:\n", json.dumps(score, indent=2))


if __name__ == "__main__":
    main()
