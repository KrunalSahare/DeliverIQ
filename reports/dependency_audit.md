# Dependency and interpreter audit

Checked with the active `C:\Python314\python.exe` (Python 3.14.3). A second interpreter at `C:\msys64\ucrt64\bin\python.exe` is also Python 3.14.3 but has none of the project libraries installed, so it is not a useful alternate environment.

| Library | Version | Import / compatibility check |
|---|---:|---|
| scikit-learn | 1.8.0 | Imports; dense/sparse preprocessing and HistGradientBoosting fit checks pass |
| XGBoost | 3.4.1 | Imports; included as an independently evaluated model |
| TensorFlow | 2.22.0 | Imports; Keras ANN fit, predict, and joblib round-trip pass |
| Streamlit | 1.68.0 | Imports; dashboard uses cached trained artifacts |
| pandas | 3.0.2 | Imports; supplied CSV files load and match expected schemas |
| NumPy | 2.4.4 | Imports |
| SciPy | 1.17.1 | Imports; sparse preprocessing verified |
| matplotlib | 3.10.9 | Imports; used for generated report figures |
| seaborn | Not installed | Not required; figures use matplotlib |
| joblib | 1.5.3 | Imports; model artifact serialization round-trip verified for Keras wrappers |
| SHAP | Not installed | Not required; explainability uses held-out permutation importance |

Python 3.14 is usable with the installed compatible package builds. No package downgrade was needed. `requirements.txt` records the core versions/ranges used by this implementation.
