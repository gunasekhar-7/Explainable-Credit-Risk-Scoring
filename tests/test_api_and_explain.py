"""Integration and unit tests for API routes, SHAP, XGBoost calibration, MLflow, and drift."""
from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd
from fastapi.testclient import TestClient
from sklearn.model_selection import train_test_split

from src.api import app as app_module
from src.api import auth
from src.api import predict as predict_module
from src.api.predict import InferenceEngine
from src.data.cleaning import CleaningTransformer, clean
from src.data.features import add_domain_features, apply_woe_maps, build_woe_maps
from src.data.load import load_application_train, split_xy
from src.evaluation.metrics import (
    brier_score,
    calibration_by_decile,
    confusion_at_threshold,
    evaluate,
    gini,
    roc_curve_data,
)
from src.explain.shap_explainer import ShapExplainer
from src.models.scorecard import Scorecard, risk_band_from_probability, scorecard_scaling
from src.models.xgboost import XGBoostModel
from src.monitoring.drift import DriftMonitor, categorical_psi


def _reset_limiters() -> None:
    auth.request_limiter.reset()
    auth.row_limiter.reset()


def test_scorecard_points_decrease_as_default_risk_increases() -> None:
    """Higher default probability must yield LOWER scorecard points and worse risk band."""
    offset, factor = scorecard_scaling()
    low_risk_p = 0.01
    mid_risk_p = 0.10
    high_risk_p = 0.80

    pts_low = offset - factor * np.log(low_risk_p / (1 - low_risk_p))
    pts_mid = offset - factor * np.log(mid_risk_p / (1 - mid_risk_p))
    pts_high = offset - factor * np.log(high_risk_p / (1 - high_risk_p))
    assert pts_low > pts_mid > pts_high

    assert risk_band_from_probability(0.0002) == "Low"
    assert risk_band_from_probability(0.50) == "High"
    assert risk_band_from_probability(0.95) == "High"


def test_scorecard_prior_recalibration_on_imbalanced_data() -> None:
    """Prior-odds adjustment keeps balanced-weight scorecard calibrated to ~10% base rate."""
    rng = np.random.default_rng(7)
    n = 400
    x = rng.normal(size=n)
    logits = -2.2 + 1.2 * x
    probs = 1.0 / (1.0 + np.exp(-logits))
    y = pd.Series((rng.uniform(size=n) < probs).astype(int), name="TARGET")
    df = pd.DataFrame({"EXT_SOURCE_1": x})
    maps = build_woe_maps(df, y, ["EXT_SOURCE_1"], [])
    X_woe = apply_woe_maps(df, maps)

    sc = Scorecard().fit(X_woe, y, maps, min_iv=0.0, recalibrate_prior=True)
    mean_pred = float(sc.predict_proba(X_woe).mean())
    assert abs(mean_pred - float(y.mean())) < 0.05


def test_cleaning_transformer_roundtrip_and_no_leakage() -> None:
    """CleaningTransformer fits stats on train only and persists/loads via JSON."""
    train = pd.DataFrame(
        {
            "AMT_INCOME_TOTAL": [100.0, 200.0, 300.0, np.nan, 10000.0],
            "FLAG_OWN_CAR": [0, 1, None, 1, 0],
            "OCCUPATION_TYPE": ["Managers", None, "Drivers", "Managers", "Drivers"],
            "ALL_NAN": [np.nan, np.nan, np.nan, np.nan, np.nan],
        }
    )
    test = pd.DataFrame(
        {
            "AMT_INCOME_TOTAL": [np.nan, 50000.0],
            "FLAG_OWN_CAR": [None, 1],
            "OCCUPATION_TYPE": [None, "IT staff"],
            "ALL_NAN": [1.0, 2.0],
        }
    )
    cleaner = CleaningTransformer().fit(train)
    assert "ALL_NAN" in cleaner.dropped_cols

    with tempfile.TemporaryDirectory() as tmpdir:
        path = Path(tmpdir) / "cleaner.json"
        cleaner.save(path)
        loaded = CleaningTransformer.load(path)

    transformed = loaded.transform(test, impute_all_numeric=True)
    assert "ALL_NAN" not in transformed.columns
    assert transformed["AMT_INCOME_TOTAL"].iloc[0] == loaded.medians["AMT_INCOME_TOTAL"]
    assert transformed["AMT_INCOME_TOTAL"].iloc[1] <= loaded.winsor_bounds["AMT_INCOME_TOTAL"][1]
    assert transformed["OCCUPATION_TYPE"].iloc[0] == "MISSING"
    assert transformed["FLAG_OWN_CAR"].tolist() == [0, 1]


def test_xgboost_calibration_roundtrip_and_shap_serving() -> None:
    """XGBoostModel(calibrate=True) persists calibrator and serves via InferenceEngine + SHAP."""
    df = load_application_train()
    X_raw, y, _ = split_xy(df)
    assert y is not None
    X_tr_raw, X_val_raw, y_tr, y_val = train_test_split(
        X_raw, y, test_size=0.25, stratify=y, random_state=42
    )
    cleaner = CleaningTransformer().fit(X_tr_raw)
    X_tr = add_domain_features(cleaner.transform(X_tr_raw))
    X_val = add_domain_features(cleaner.transform(X_val_raw))

    xgb = XGBoostModel(
        n_estimators=40, max_depth=3, random_seed=42, calibrate=True, early_stopping_rounds=10
    )
    xgb.fit(X_tr, y_tr, X_val=X_val, y_val=y_val)
    assert xgb.calibrator is not None

    with tempfile.TemporaryDirectory() as tmpdir:
        art_dir = Path(tmpdir)
        cleaner.save(art_dir / "cleaner.json")
        xgb.save(art_dir / "xgboost")
        X_tr.head(30).to_csv(art_dir / "background_sample.csv", index=False)
        (art_dir / "champion.json").write_text(
            json.dumps({"champion": "xgboost", "version": "1.0.0"}), encoding="utf-8"
        )

        loaded_xgb = XGBoostModel.load(art_dir / "xgboost")
        assert loaded_xgb.calibrator is not None
        np.testing.assert_allclose(
            xgb.predict_proba(X_val), loaded_xgb.predict_proba(X_val), atol=1e-7
        )

        engine = InferenceEngine(artifacts_dir=art_dir).load()
        assert engine.champion == "xgboost"
        assert engine.explainer is not None
        assert engine.explainer.background is not None

        res = engine.predict_one(
            {
                "SK_ID_CURR": 42,
                "EXT_SOURCE_1": 0.45,
                "OCCUPATION_TYPE": "Managers",
                "AMT_INCOME_TOTAL": 180000.0,
            }
        )
        assert res["champion"] == "xgboost"
        assert res["scorecard_points"] is None
        assert res["risk_band"] in ("High", "Medium", "Low-Medium", "Low")
        assert 0.0 <= res["default_probability"] <= 1.0
        assert len(res["top_contributors"]) > 0
        assert all("bin_label" in c and "shap_value" in c for c in res["top_contributors"])


def test_shap_explainer_methods() -> None:
    """ShapExplainer global, local, batch, and empty-batch behavior."""
    rng = np.random.default_rng(11)
    X = pd.DataFrame(rng.normal(size=(80, 3)), columns=["f1", "f2", "f3"])
    y = pd.Series((X["f1"] + 0.5 * X["f2"] > 0).astype(int))
    xgb = XGBoostModel(n_estimators=15, max_depth=3, random_seed=11, early_stopping_rounds=None)
    xgb.fit(X, y)

    explainer = ShapExplainer(xgb.model, feature_names=["f1", "f2", "f3"])
    explainer.set_background(X.head(20))
    ev = explainer.expected_value()
    assert isinstance(ev, float)

    imp = explainer.global_importance(X.head(10))
    assert list(imp.columns) == ["feature", "mean_abs_shap"]
    assert len(imp) == 3

    loc = explainer.local_explanation(X, index=0, top_n=2)
    assert loc["index"] == 0
    assert len(loc["top_contributors"]) == 2

    batch = explainer.batch_explanations(X.head(4), top_n=2)
    assert len(batch) == 4
    assert explainer.batch_explanations(X.iloc[:0]) == []


def test_evaluation_metrics_suite() -> None:
    """Cover Gini, ROC curve data, calibration deciles, Brier, confusion, and evaluate."""
    y_true = np.array([0, 0, 0, 0, 0, 1, 1, 1, 1, 1])
    y_score = np.array([0.05, 0.1, 0.2, 0.25, 0.3, 0.6, 0.7, 0.8, 0.85, 0.95])
    assert gini(y_true, y_score) > 0.8
    fpr, tpr, thresholds = roc_curve_data(y_true, y_score)
    assert len(fpr) == len(tpr) == len(thresholds)
    cal = calibration_by_decile(y_true, y_score, n_bins=5)
    assert len(cal) == 5
    assert 0.0 <= brier_score(y_true, y_score) < 0.25
    cm = confusion_at_threshold(y_true, y_score, threshold=0.5)
    assert cm["tp"] == 5 and cm["tn"] == 5
    report = evaluate(y_true, y_score)
    assert set(report) == {"auc", "ks", "gini", "brier", "confusion"}


def test_drift_categorical_and_sample_capping() -> None:
    """DriftMonitor supports categorical features and caps saved reference rows."""
    ref_cat = pd.Series(["Managers"] * 80 + ["Drivers"] * 20)
    cur_cat = pd.Series(["Managers"] * 20 + ["Drivers"] * 80)
    assert categorical_psi(ref_cat, ref_cat) < 1e-6
    assert categorical_psi(ref_cat, cur_cat) > 0.25

    rng = np.random.default_rng(99)
    large_ref = pd.DataFrame(
        {
            "EXT_SOURCE_1": rng.uniform(0, 1, size=1500),
            "OCCUPATION_TYPE": rng.choice(["Managers", "Drivers"], size=1500),
        }
    )
    large_scores = rng.uniform(0, 1, size=1500)
    with tempfile.TemporaryDirectory() as tmpdir:
        path = Path(tmpdir) / "drift.json"
        monitor = DriftMonitor(
            reference_data=large_ref,
            features=["EXT_SOURCE_1", "OCCUPATION_TYPE"],
            reference_scores=large_scores,
            max_reference_samples=250,
        )
        monitor.save(path)
        loaded = DriftMonitor.load(path)
        assert loaded.reference_data is not None and len(loaded.reference_data) == 250
        assert loaded.reference_scores is not None and len(loaded.reference_scores) == 250

        shifted = pd.DataFrame(
            {
                "EXT_SOURCE_1": np.full(100, 0.99),
                "OCCUPATION_TYPE": ["IT staff"] * 100,
            }
        )
        rep = loaded.check(shifted, np.full(100, 0.95))
        assert rep["overall_status"] == "alert"
        assert "OCCUPATION_TYPE" in rep["feature_drift"]


def test_mlflow_tracking_logger() -> None:
    """init_tracking + RunLogger log params, metrics, and artifacts cleanly."""
    from src import mlflow_tracking

    with tempfile.TemporaryDirectory() as tmpdir:
        mlruns = Path(tmpdir) / "mlruns"
        uri = mlruns.as_uri()
        with mock.patch.object(mlflow_tracking, "MLRUNS_DIR", mlruns), mock.patch.object(
            mlflow_tracking, "MLFLOW_TRACKING_URI", uri
        ):
            mlflow_tracking.init_tracking("test-credit-risk")
            sample_file = Path(tmpdir) / "note.txt"
            sample_file.write_text("ok", encoding="utf-8")
            with mlflow_tracking.RunLogger(run_name="unit", tags={"env": "test"}) as rl:
                rl.log_params({"seed": 42})
                rl.log_metrics({"auc": 0.75})
                rl.tag("stage", "candidate")
                rl.log_artifact(sample_file)
            client = mlflow_tracking.get_client()
            exp = client.get_experiment_by_name("test-credit-risk")
            assert exp is not None


def _build_temp_api_artifacts(art_dir: Path) -> None:
    """Create minimal self-contained scorecard + drift artifacts for API tests."""
    df = load_application_train()
    X_raw, y, _ = split_xy(df)
    assert y is not None
    X_clean = add_domain_features(clean(X_raw))
    num_cols = X_clean.select_dtypes(include="number").columns.tolist()
    cat_cols = [c for c in X_clean.columns if c not in num_cols]
    maps = build_woe_maps(
        X_clean, y, num_cols, cat_cols, maps_path=art_dir / "woe_maps.json"
    )
    X_woe = apply_woe_maps(X_clean, maps)
    sc = Scorecard().fit(X_woe, y, maps)
    sc.save(art_dir / "scorecard")
    ref_scores = sc.predict_proba(X_woe)
    DriftMonitor(
        reference_data=X_clean[sc.features],
        features=sc.features,
        reference_scores=ref_scores,
    ).save(art_dir / "drift_reference.json")
    (art_dir / "champion.json").write_text(
        json.dumps(
            {
                "champion": "scorecard",
                "version": "1.0.0",
                "metrics": {"auc": 0.6, "ks": 0.25, "gini": 0.2, "brier": 0.24},
                "xgb_auc": 0.61,
                "xgb_ks": 0.28,
            }
        ),
        encoding="utf-8",
    )


def test_fastapi_endpoints_auth_budgets_and_drift() -> None:
    """End-to-end FastAPI TestClient coverage of all routes, auth, 413, and 429."""
    _reset_limiters()
    app_module._engine = None
    app_module._drift_monitor = None

    with tempfile.TemporaryDirectory() as tmpdir:
        art_dir = Path(tmpdir)
        _build_temp_api_artifacts(art_dir)
        with (
            mock.patch.object(app_module, "PROCESSED_DIR", art_dir),
            mock.patch.object(predict_module, "_ARTIFACTS_DIR", art_dir),
            mock.patch.dict(os.environ, {}, clear=False),
        ):
            os.environ.pop("API_KEYS", None)
            with TestClient(app_module.app) as client:
                assert client.get("/health").status_code == 200
                assert client.get("/ready").status_code == 200

                root_res = client.get("/")
                assert root_res.status_code == 200
                assert root_res.json()["auth_mode"] == "local-open"
                assert "/drift/check" in root_res.json()["endpoints"]

                info_res = client.get("/model-info")
                assert info_res.status_code == 200
                assert info_res.json()["model_type"] == "scorecard"

                pred_res = client.post(
                    "/predict",
                    json={
                        "SK_ID_CURR": 100002,
                        "EXT_SOURCE_1": 0.53,
                        "OCCUPATION_TYPE": "Managers",
                        "NAME_INCOME_TYPE": "Working",
                        "CNT_CHILDREN": 1,
                        "CNT_FAM_MEMBERS": 3,
                    },
                )
                assert pred_res.status_code == 200
                body = pred_res.json()
                assert 0.0 <= body["default_probability"] <= 1.0
                assert body["data_quality"]["fields_provided"] == 5

                # Negative income triggers 422 validation error
                assert client.post("/predict", json={"AMT_INCOME_TOTAL": -5}).status_code == 422

                # Batch predict
                batch_res = client.post(
                    "/predict/batch",
                    json=[{"SK_ID_CURR": 1, "EXT_SOURCE_1": 0.2}, {"SK_ID_CURR": 2}],
                )
                assert batch_res.status_code == 200
                assert len(batch_res.json()["predictions"]) == 2

                # Oversized batch count -> 413
                too_many = [{"SK_ID_CURR": i} for i in range(app_module.MAX_BATCH_SIZE + 1)]
                assert client.post("/predict/batch", json=too_many).status_code == 413

                # Oversized single POST body -> 413 (enforced in middleware before parsing)
                huge = {
                    "SK_ID_CURR": 1,
                    "OCCUPATION_TYPE": "x" * (app_module.MAX_REQUEST_BODY_BYTES + 100),
                }
                assert client.post("/predict", json=huge).status_code == 413

                # Drift endpoints
                assert client.get("/drift").status_code == 200
                assert client.post("/drift/check", json=[]).status_code == 400
                drift_res = client.post(
                    "/drift/check",
                    json=[
                        {"EXT_SOURCE_1": 0.5, "OCCUPATION_TYPE": "Managers"},
                        {"EXT_SOURCE_1": 0.6, "OCCUPATION_TYPE": "Drivers"},
                    ],
                )
                assert drift_res.status_code == 200
                assert drift_res.json()["overall_status"] in ("stable", "warning", "alert")

            # API key auth + rate limit enforcement
            _reset_limiters()
            with (
                mock.patch.dict(os.environ, {"API_KEYS": "secret-123"}, clear=False),
                TestClient(app_module.app) as client,
            ):
                assert client.post("/predict", json={"SK_ID_CURR": 1}).status_code == 401
                assert (
                    client.post(
                        "/predict",
                        headers={"X-API-Key": "wrong"},
                        json={"SK_ID_CURR": 1},
                    ).status_code
                    == 401
                )
                ok = client.post(
                    "/predict",
                    headers={"X-API-Key": "secret-123"},
                    json={"SK_ID_CURR": 1, "EXT_SOURCE_1": 0.5},
                )
                assert ok.status_code == 200

                # Exhaust request budget via patched limiter
                tight = auth.MemoryRateLimiter(limit=1, window_seconds=60.0)
                with mock.patch.object(auth, "request_limiter", tight):
                    assert (
                        client.post(
                            "/predict",
                            headers={"X-API-Key": "secret-123"},
                            json={"SK_ID_CURR": 1},
                        ).status_code
                        == 200
                    )
                    limited = client.post(
                        "/predict",
                        headers={"X-API-Key": "secret-123"},
                        json={"SK_ID_CURR": 1},
                    )
                    assert limited.status_code == 429
                    assert "Retry-After" in limited.headers
    _reset_limiters()
