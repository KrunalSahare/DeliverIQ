from sklearn.linear_model import LinearRegression, Ridge, Lasso, ElasticNet
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import BaggingRegressor, RandomForestRegressor, AdaBoostRegressor, ExtraTreesRegressor, HistGradientBoostingRegressor
from preprocessing import make_pipeline
from neural_models import KerasRegressor
from config import SEED

def models():
    def bag(est):
        try: return BaggingRegressor(estimator=est, n_estimators=35, random_state=SEED, n_jobs=-1)
        except TypeError: return BaggingRegressor(base_estimator=est, n_estimators=35, random_state=SEED, n_jobs=-1)
    result = {
      "Linear Regression":make_pipeline(LinearRegression()), "Ridge":make_pipeline(Ridge(alpha=10)),
      "Lasso":make_pipeline(Lasso(alpha=.03,max_iter=5000,random_state=SEED)),
      "ElasticNet":make_pipeline(ElasticNet(alpha=.03,l1_ratio=.25,max_iter=5000,random_state=SEED)),
      "Decision Tree":make_pipeline(DecisionTreeRegressor(max_depth=7,min_samples_leaf=8,random_state=SEED),False),
      "Bagging":make_pipeline(bag(DecisionTreeRegressor(max_depth=8,min_samples_leaf=5,random_state=SEED)),False),
      "Random Forest":make_pipeline(RandomForestRegressor(n_estimators=250,max_depth=14,min_samples_leaf=3,max_features=.9,n_jobs=-1,random_state=SEED),False),
      "AdaBoost":make_pipeline(AdaBoostRegressor(n_estimators=100,learning_rate=.04,random_state=SEED),False),
      "ANN (TensorFlow Keras)":make_pipeline(KerasRegressor(random_state=SEED),True,dense=True),
      "Extra Trees":make_pipeline(ExtraTreesRegressor(n_estimators=250,max_depth=16,min_samples_leaf=3,max_features=.9,n_jobs=-1,random_state=SEED),False),
      "HistGradientBoosting":make_pipeline(HistGradientBoostingRegressor(max_iter=180,max_leaf_nodes=20,l2_regularization=2,learning_rate=.06,random_state=SEED),False,dense=True)
    }
    try:
        from xgboost import XGBRegressor
        result["XGBoost"] = make_pipeline(XGBRegressor(n_estimators=250,max_depth=4,learning_rate=.04,subsample=.85,colsample_bytree=.85,reg_lambda=2,objective="reg:squarederror",n_jobs=1,random_state=SEED,verbosity=0))
    except Exception as exc:
        result["XGBoost"] = None
    return result

