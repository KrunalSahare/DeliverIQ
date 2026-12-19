"""Generate exact competition-format submission from saved final models."""
import joblib, numpy as np, pandas as pd
from config import *
from data_loader import load_data

def generate_submission():
    _,test,sample=load_data()
    reg=joblib.load(OUT["models"] / "regression" / "best_regression_model.joblib")
    clf=joblib.load(OUT["models"] / "classification" / "best_classification_model.joblib")
    rp=reg.predict(test[FEATURES])
    cp=clf.predict_proba(test[FEATURES])[:,1]
    out=sample.copy(); out[REG_TARGET]=rp; out[CLF_TARGET]=cp
    if len(out) != len(test) or list(out.columns) != EXPECTED_SUBMISSION:
        raise ValueError("Generated submission has an invalid shape or column order")
    if not out[ID_COL].equals(test[ID_COL]) or not out[ID_COL].equals(sample[ID_COL]):
        raise ValueError("Generated submission changed test IDs or their order")
    if not np.isfinite(out[[REG_TARGET,CLF_TARGET]].to_numpy()).all():
        raise ValueError("Generated predictions contain non-finite values")
    if not out[CLF_TARGET].between(0,1).all():
        raise ValueError("low_rating probabilities must be between zero and one")
    dest=OUT["submissions"]; dest.mkdir(parents=True,exist_ok=True)
    out.to_csv(dest/"submission.csv",index=False); out.to_csv(dest/"deliveriq_submission.csv",index=False)
    check=pd.read_csv(dest/"submission.csv")
    if len(check) != len(test) or list(check.columns) != EXPECTED_SUBMISSION or not check[ID_COL].equals(test[ID_COL]):
        raise ValueError("Saved submission failed output validation")
    return check
if __name__=="__main__":
    out=generate_submission(); print(f"Saved {len(out)} validated rows to {OUT['submissions']/'submission.csv'}")
