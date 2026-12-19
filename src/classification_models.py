from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import BaggingClassifier, RandomForestClassifier, AdaBoostClassifier, ExtraTreesClassifier, HistGradientBoostingClassifier
from preprocessing import make_pipeline
from neural_models import KerasClassifier
from config import SEED

def models():
    def bag(est):
        try: return BaggingClassifier(estimator=est,n_estimators=35,random_state=SEED,n_jobs=-1)
        except TypeError: return BaggingClassifier(base_estimator=est,n_estimators=35,random_state=SEED,n_jobs=-1)
    result = {"Logistic Regression":make_pipeline(LogisticRegression(C=.5,max_iter=2000,class_weight="balanced",random_state=SEED)),
      "Decision Tree":make_pipeline(DecisionTreeClassifier(max_depth=6,min_samples_leaf=12,class_weight="balanced",random_state=SEED),False),
      "Bagging":make_pipeline(bag(DecisionTreeClassifier(max_depth=7,min_samples_leaf=8,random_state=SEED)),False),
      "Random Forest":make_pipeline(RandomForestClassifier(n_estimators=250,max_depth=13,min_samples_leaf=4,max_features="sqrt",class_weight="balanced",n_jobs=-1,random_state=SEED),False),
      "AdaBoost":make_pipeline(AdaBoostClassifier(n_estimators=120,learning_rate=.04,random_state=SEED),False),
      "ANN (TensorFlow Keras)":make_pipeline(KerasClassifier(random_state=SEED),True,dense=True),
      "Extra Trees":make_pipeline(ExtraTreesClassifier(n_estimators=250,max_depth=15,min_samples_leaf=4,class_weight="balanced",n_jobs=-1,random_state=SEED),False),
      "HistGradientBoosting":make_pipeline(HistGradientBoostingClassifier(max_iter=180,max_leaf_nodes=20,l2_regularization=2,learning_rate=.06,random_state=SEED),False,dense=True)}
    try:
      from xgboost import XGBClassifier
      result["XGBoost"] = make_pipeline(XGBClassifier(n_estimators=250,max_depth=4,learning_rate=.04,subsample=.85,colsample_bytree=.85,reg_lambda=2,eval_metric="logloss",n_jobs=1,random_state=SEED,verbosity=0))
    except Exception as exc:
      result["XGBoost"] = None
    return result
