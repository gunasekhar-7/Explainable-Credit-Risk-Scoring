# Explainable Credit Risk Scoring

[![GitHub](https://img.shields.io/badge/GitHub-gunasekhar--7%2FExplainable--Credit--Risk--Scoring-181717?logo=github)](https://github.com/gunasekhar-7/Explainable-Credit-Risk-Scoring)

End-to-end ML pipeline for credit risk scoring on the Home Credit Default Risk dataset. Demonstrates a hybrid modeling approach: an interpretable Logistic Regression scorecard (WoE/IV transformations) alongside a high-performance XGBoost model, with SHAP explainability bridging black-box predictions to regulatory requirements. Experiments tracked via MLflow; predictions exposed through a FastAPI API.

## Problem

Predict the probability of default (`TARGET`) for a loan applicant within the observation window, and provide per-applicant explanations suitable for adverse-action reason codes and fair-lending compliance.

## Dataset

- **Primary:** Home Credit Default Risk (Kaggle) — `application_train.csv`. ~300k applicants, ~8% default rate, rich application-time features.
- **Fallback:** Lending Club (documented in `DATA_DOWNLOAD.md`) if Kaggle access fails.
- **Committed:** `data/synthetic_sample.csv` (600 rows mirroring the Home Credit schema) so the repo runs immediately without a Kaggle download. Raw data is gitignored (`data/raw/`).

## Stack

Python 3.10+, pandas, numpy, scikit-learn, xgboost, shap, mlflow, fastapi, uvicorn, pydantic, matplotlib/seaborn, jupyter.

## Repo structure

```
explainable-credit-risk-scoring/
├── README.md
├── requirements.txt
├── .gitignore
├── LICENSE
├── DATA_DOWNLOAD.md
├── data/
│   ├── raw/              (gitignored)
│   ├── processed/        (gitignored)
│   └── synthetic_sample.csv   (committed sample)
├── notebooks/
│   ├── 01_eda.ipynb
│   ├── 02_feature_engineering_woe_iv.ipynb
│   ├── 03_modeling_logreg_scorecard.ipynb
│   ├── 04_modeling_xgboost.ipynb
│   ├── 05_evaluation_auc_ks.ipynb
│   └── 06_shap_explainability.ipynb
├── src/
│   ├── config.py
│   ├── data/ (load, cleaning, imbalance, features)
│   ├── models/ (scorecard, xgboost)
│   ├── evaluation/metrics.py
│   ├── explain/shap_explainer.py
│   ├── mlflow_tracking.py
│   └── api/ (app, schema, predict)
├── mlruns/               (gitignored MLflow store)
├── scripts/train.py
├── tests/test_pipeline.py
├── docs/architecture.md
└── plans/
```

## Phases

1. **Project Setup & Data Engineering** — venv, requirements, cleaning, class imbalance handling, WoE/IV binning with JSON-persisted maps.
2. **Model Development** — Logistic Regression scorecard (WoE features, scorecard scaling) + XGBoost (raw features, `scale_pos_weight`, early stopping, optional calibration).
3. **Explainability** — SHAP global summary/dependence plots + local per-applicant waterfall; top contributors with direction/magnitude.
4. **MLOps & Production** — MLflow experiment tracking (AUC, KS, Gini, calibration); FastAPI `/predict` returning default probability, scorecard points, risk band, top contributors.
5. **Portfolio** — README, results table, resume positioning, regulatory framing.

## How to run

```bash
# 1. Create environment and install dependencies
python -m venv .venv
# activate: .venv\Scripts\activate  (Windows) or source .venv/bin/activate (Unix)
pip install -r requirements.txt

# 2. Run the full training pipeline (uses synthetic_sample.csv by default)
python scripts/train.py

# 3. Start the API (binds loopback by default)
uvicorn src.api.app:app --reload

# 4. Example request (API_KEYS unset => local-open mode)
curl -X POST http://127.0.0.1:8000/predict -H "Content-Type: application/json" \
  -d '{"SK_ID_CURR": 100002, "EXT_SOURCE_1": 0.53, "OCCUPATION_TYPE": "Managers",
       "NAME_INCOME_TYPE": "Working", "CNT_CHILDREN": 1, "CNT_FAM_MEMBERS": 3}'
```

## Authentication and budgets

Scoring endpoints are gated and rate-limited; `/health` and `/ready` stay open so probes never need a credential.

```bash
# Require an API key on every scoring call
API_KEYS="key-one,key-two" uvicorn src.api.app:app --host 0.0.0.0 --port 8000

curl -H "X-API-Key: key-one" http://127.0.0.1:8000/model-info
```

- **`API_KEYS` unset** → `local-open` mode: requests are accepted without a key. The mode is never silent — `GET /` and `GET /model-info` report `auth_mode`, and startup logs a warning. Safe only because the service binds to loopback by default.
- **`API_KEYS` set** (comma-separated) → every request to `/predict`, `/predict/batch` and `/model-info` needs `X-API-Key`; missing or wrong returns `401`.
- **Budgets** are per identity (key digest, else client address) and per process: 120 requests/min and 6000 rows/min, configurable in `src/config.py`. Exceeding either returns `429` with `Retry-After`. With `--workers N` each worker enforces its own budget, so a multi-worker deployment needs a shared limiter.
- Keys are compared in constant time and never appear as identities (only a truncated SHA-256 digest is used).

## Regulatory & interpretability

- Adverse-action reason codes: top 3–5 contributors by |SHAP| (XGBoost) or coefficient × WoE (scorecard).
- Rate calibration: Scorecard applies prior-odds intercept correction after `class_weight="balanced"`; XGBoost uses `scale_pos_weight` with early stopping and validation probability calibration (`CalibratedClassifierCV`). No SMOTE in production path.
- KS, AUC, Gini, and Brier computed on the held-out test set only; champion selection uses validation KS; no target-leakage features (`CleaningTransformer` fits medians and winsorization bounds on the training split only).
- Model versioning via MLflow (dataset name, train/val/test split sizes, `model_stage` tag).

## Production-grade assurances

- **WoE monotonicity enforced**: numeric bins are merged until WoE is monotonic; unit-tested per feature.
- **Leakage audit & fit-on-train cleaning**: target/ID columns excluded from features; post-default-hint column names flagged; `CleaningTransformer` fits medians/winsorization on `X_train` only and persists `cleaner.json` so XGBoost serving matches training.
- **Champion selection**: best KS on the validation split, with interpretability constraint (prefer scorecard if within 5 KS points of XGBoost); manifest at `data/processed/champion.json`.
- **Scorecard convention**: higher points indicate lower default risk (`points = offset - factor * log_odds_default`, 600 points at 1:10 default odds, PDO = 20), aligned with `risk_band_from_probability`.
- **SHAP latency guard**: interventional `TreeExplainer` background sample persisted (`data/processed/background_sample.csv`); top-N capped at compute time.
- **Train/serve parity**: derived ratio features (`CHILDREN_RATIO`, `ANNUITY_INCOME_RATIO`, `CREDIT_INCOME_RATIO`, `DAYS_EMPLOYED_PERCENT`) are computed at inference exactly as at training, so a selected ratio is never silently neutral. Regression-tested: two applicants differing only in family composition must score differently.
- **Inference robustness**: missing scorecard features map to neutral zero WoE; missing XGBoost features use persisted training medians; unknown categorical categories map to `Other`; partial applicants supported and disclosed via `data_quality`.
- **Access control & drift monitoring**: optional API-key auth (`API_KEYS`) with constant-time comparison, pre-parse HTTP body-size middleware, per-identity request and row budgets (`429` with `Retry-After`), lock-free health/readiness probes, and cached PSI/KS drift checks (`/drift`, `/drift/check`) covering numeric and categorical features.
- **Batch scoring**: shared code path with single prediction, vectorized across binning, scoring and SHAP.
- **Tests**: 35 automated tests (88% coverage) covering load/clean/train/predict, WoE monotonicity, leakage audit, scorecard direction & prior recalibration, XGBoost calibration & SHAP serving, MLflow logging, FastAPI `TestClient` routes, artifact checksum security, and API-key/rate-limit enforcement.

## Example API response

Captured from the service (scorecard champion) for the request in "How to run". Every field below is real output, not an illustration.

```json
{
  "SK_ID_CURR": 100002,
  "champion": "scorecard",
  "model_version": "1.0.0",
  "default_probability": 0.28600679153910175,
  "scorecard_points": 559.9586570137586,
  "risk_band": "High",
  "top_contributors": [
    {"feature": "OCCUPATION_TYPE", "direction": "decreases_risk", "magnitude": 0.6697137419827175, "bin_label": "Managers", "shap_value": null},
    {"feature": "NAME_INCOME_TYPE", "direction": "decreases_risk", "magnitude": 0.0648351914813552, "bin_label": "Working", "shap_value": null},
    {"feature": "EXT_SOURCE_1", "direction": "increases_risk", "magnitude": 0.05123148128384617, "bin_label": "(0.43, 0.63]", "shap_value": null},
    {"feature": "CHILDREN_RATIO", "direction": "increases_risk", "magnitude": 0.03450805241220156, "bin_label": "(0.25, 0.333]", "shap_value": null}
  ],
  "data_quality": {
    "fields_total": 19,
    "fields_provided": 5,
    "fields_imputed": 14,
    "imputed_features": ["NAME_CONTRACT_TYPE", "CODE_GENDER", "FLAG_OWN_CAR", "FLAG_OWN_REALTY", "AMT_INCOME_TOTAL", "AMT_CREDIT", "AMT_ANNUITY", "DAYS_BIRTH", "DAYS_EMPLOYED", "NAME_EDUCATION_TYPE", "NAME_FAMILY_STATUS", "NAME_HOUSING_TYPE", "EXT_SOURCE_2", "EXT_SOURCE_3"],
    "complete": false
  }
}
```

Each reason code names **which bin** the applicant fell into, not just the column, and the list is never padded: contributions below a 1e-9 noise floor are dropped, so an applicant whose features all sit in neutral bins honestly returns `"top_contributors": []` rather than five zeroes.

`GET /model-info` reports how much of the record can actually move the score:

```json
{
  "model_type": "scorecard",
  "model_version": "1.0.0",
  "features": ["EXT_SOURCE_1", "OCCUPATION_TYPE", "CHILDREN_RATIO", "NAME_INCOME_TYPE"],
  "metrics": {"auc": 0.6023127199597788, "ks": 0.25188536953242835, "gini": 0.2046254399195575, "brier": 0.23994266921519034},
  "challenger": "xgboost",
  "challenger_metrics": {"auc": 0.6138763197586727, "ks": 0.2850678733031674},
  "influencing_fields": ["CNT_CHILDREN", "NAME_INCOME_TYPE", "OCCUPATION_TYPE", "CNT_FAM_MEMBERS", "EXT_SOURCE_1"],
  "ignored_fields": ["NAME_CONTRACT_TYPE", "CODE_GENDER", "FLAG_OWN_CAR", "FLAG_OWN_REALTY", "AMT_INCOME_TOTAL", "AMT_CREDIT", "AMT_ANNUITY", "DAYS_BIRTH", "DAYS_EMPLOYED", "NAME_EDUCATION_TYPE", "NAME_FAMILY_STATUS", "NAME_HOUSING_TYPE", "EXT_SOURCE_2", "EXT_SOURCE_3"],
  "auth_mode": "local-open"
}
```

**Honest coverage.** On the 600-row synthetic sample (420 train / 90 val / 90 test) the champion selects 4 features, so 5 of the 19 request fields can move a score and 14 cannot. Relaxing the IV threshold to force more features in was measured and degraded AUC, so the selection stands and the split is disclosed instead of implied. With the full Home Credit dataset far more features clear selection.

## Repository

<https://github.com/gunasekhar-7/Explainable-Credit-Risk-Scoring>

## License

MIT 
