# Data Flow & Architecture

```
data/raw/application_train.csv
        |
        v
src/data/load.py  -->  src/data/cleaning.py  -->  src/data/imbalance.py
        |                                    |
        v                                    v
src/data/features.py (WoE/IV binning)  -->  stratified train/val/test split
        |
        +--> src/models/scorecard.py   (Logistic Regression on WoE features)
        |
        +--> src/models/xgboost.py     (XGBClassifier on raw features)
        |
        +--> src/evaluation/metrics.py (AUC, KS, Gini, calibration)
        |
        +--> src/explain/shap_explainer.py (TreeExplainer, local/waterfall)
        |
        +--> src/mlflow_tracking.py    (experiment logging to mlruns/)
        |
        +--> src/api/app.py            (FastAPI /predict, /health, /model-info)
```

## Components

- `src/config.py` — paths, target column (`TARGET`), ID column (`SK_ID_CURR`), seed, WoE bin count, IV thresholds.
- `src/data/load.py` — Kaggle download + local CSV load; Lending Club fallback documented.
- `src/data/cleaning.py` — missing-value strategy (`MISSING` category flag, median impute `<40%` missing, drop `>60%` missing), winsorize at 1st/99th percentile, type fixes; stateful `CleaningTransformer` fit on `X_train` only and persisted to `cleaner.json`.
- `src/data/imbalance.py` — class weights / `scale_pos_weight`; optional SMOTE toggle (not recommended for production).
- `src/data/features.py` — quantile binning with monotonicity check, rare-category grouping, WoE/IV computation, maps persisted to JSON.
- `src/models/scorecard.py` — Logistic Regression (`class_weight='balanced'`) with prior-odds intercept recalibration, scorecard scaling (`points = offset - factor × log_odds_default`, higher points = lower risk), `score()` returns points + risk band + reason codes.
- `src/models/xgboost.py` — `XGBClassifier` with `scale_pos_weight`, early stopping, and persisted validation calibration (`CalibratedClassifierCV` + `FrozenEstimator`).
- `src/evaluation/metrics.py` — AUC-ROC, KS statistic, Gini, Brier score, calibration by decile, confusion matrix at business threshold.
- `src/explain/shap_explainer.py` — interventional `shap.TreeExplainer` with persisted background sample, global importance and local/batch explanations.
- `src/monitoring/drift.py` — PSI & KS drift for numeric and categorical features (`DriftMonitor`), capping persisted reference snapshots.
- `src/mlflow_tracking.py` — local MLflow file store at `mlruns/`; logs params, metrics, model artifacts, WoE maps.
- `src/api/` — FastAPI app: `GET /health`, `GET /ready`, `POST /predict`, `POST /predict/batch`, `GET /model-info`, `GET /drift`, `POST /drift/check` with HTTP body-size middleware, API-key auth, and rate/row budgets.

## Regulatory notes

- No target-leakage features: only fields known at application time; post-default fields excluded and documented.
- Rate calibration preserved: class weights / `scale_pos_weight`, no SMOTE in production path; KS and AUC computed on held-out test set only.
- Adverse-action reason codes: top contributors by |SHAP| (XGBoost) or coefficient × WoE (scorecard), mapped to business language.
- Model governance: MLflow run tags (dataset version, git commit, model_stage candidate/challenger/champion).
