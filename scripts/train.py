"""CLI entry point: python scripts/train.py

load -> clean -> domain features -> WoE/IV -> train scorecard + XGBoost ->
evaluate -> select champion (best KS, interpretability constraint) -> persist
artifacts + MLflow logging + champion.json manifest.
"""
from __future__ import annotations

import argparse
import csv
import json
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from sklearn.model_selection import train_test_split

from src.config import (
    PROCESSED_DIR,
    RANDOM_SEED,
    RESULTS_DIR,
    SHAP_BACKGROUND_SAMPLE_SIZE,
    TEST_SIZE,
    VAL_SIZE,
)
from src.data.cleaning import CleaningTransformer
from src.data.features import (
    add_domain_features,
    apply_woe_maps,
    build_woe_maps,
)
from src.data.imbalance import stratify_split_info
from src.data.load import load_application_train, split_xy
from src.evaluation.metrics import evaluate
from src.mlflow_tracking import RunLogger, init_tracking
from src.models.scorecard import Scorecard
from src.models.xgboost import XGBoostModel
from src.monitoring.drift import DriftMonitor

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
)
log = logging.getLogger("train")

CHAMPION_MANIFEST = PROCESSED_DIR / "champion.json"


def _dataset_label(csv_path: str | None) -> str:
    if csv_path is not None:
        return Path(csv_path).stem
    from src.config import RAW_DIR

    if (RAW_DIR / "application_train.csv").exists():
        return "application_train"
    return "synthetic_sample"


def train_and_evaluate(csv_path: str | None = None) -> dict:
    # ---- load ----
    dataset_name = _dataset_label(csv_path)
    df = load_application_train(csv_path)
    X_raw, y, _ids = split_xy(df)
    if y is None:
        raise ValueError(f"Dataset at {csv_path or 'default'} lacks target column")
    log.info(f"Loaded {len(df)} rows ({dataset_name}); target positive fraction: {(y==1).mean():.3f}")
    log.info(stratify_split_info(y))

    # ---- split BEFORE cleaning/imputation/winsorization to prevent data leakage ----
    X_trainval_raw, X_test_raw, y_trainval, y_test = train_test_split(
        X_raw, y, test_size=TEST_SIZE, stratify=y, random_state=RANDOM_SEED
    )
    val_size_adj = VAL_SIZE / (1 - TEST_SIZE)
    X_train_raw, X_val_raw, y_train, y_val = train_test_split(
        X_trainval_raw,
        y_trainval,
        test_size=val_size_adj,
        stratify=y_trainval,
        random_state=RANDOM_SEED,
    )

    # ---- fit cleaner on train only, then transform train / val / test ----
    cleaner = CleaningTransformer().fit(X_train_raw)
    cleaner.save(PROCESSED_DIR / "cleaner.json")
    X_train = add_domain_features(cleaner.transform(X_train_raw))
    X_val = add_domain_features(cleaner.transform(X_val_raw))
    X_test = add_domain_features(cleaner.transform(X_test_raw))

    # ---- WoE/IV binning on train (monotonicity enforced) ----
    numeric_cols = X_train.select_dtypes(include="number").columns.tolist()
    categorical_cols = [c for c in X_train.columns if c not in numeric_cols]
    maps_path = PROCESSED_DIR / "woe_maps.json"
    maps_path.parent.mkdir(parents=True, exist_ok=True)
    woe_maps = build_woe_maps(
        X_train, y_train, numeric_cols, categorical_cols, maps_path=maps_path
    )

    # ---- persist background sample for SHAP interventional explainer ----
    bg = X_train.sample(n=min(SHAP_BACKGROUND_SAMPLE_SIZE, len(X_train)), random_state=RANDOM_SEED)
    bg.to_csv(PROCESSED_DIR / "background_sample.csv", index=False)

    # ---- Logistic Regression scorecard ----
    X_train_woe = apply_woe_maps(X_train, woe_maps)
    X_val_woe = apply_woe_maps(X_val, woe_maps)
    X_test_woe = apply_woe_maps(X_test, woe_maps)

    scorecard = Scorecard()
    scorecard.fit(X_train_woe, y_train, woe_maps)

    val_score = scorecard.score(X_val_woe)
    score_val_metrics = evaluate(y_val.values, val_score["default_probability"].values)
    if score_val_metrics["auc"] < 0.50:
        raise RuntimeError(
            f"Scorecard validation AUC {score_val_metrics['auc']:.4f} is below the 0.50 random baseline. "
            "Relax monotonicity enforcement or revisit feature selection."
        )
    if score_val_metrics["auc"] < 0.55:
        log.warning(
            "Scorecard validation AUC %.4f is below 0.55 (expected on small synthetic validation splits).",
            score_val_metrics["auc"],
        )

    test_score = scorecard.score(X_test_woe)
    score_metrics = evaluate(y_test.values, test_score["default_probability"].values)
    log.info(
        f"[Scorecard] test AUC={score_metrics['auc']:.4f} KS={score_metrics['ks']:.4f} "
        f"Gini={score_metrics['gini']:.4f} Brier={score_metrics['brier']:.4f}"
    )

    # ---- XGBoost (early stopping + validation calibration) ----
    xgb = XGBoostModel(random_seed=RANDOM_SEED, calibrate=True)
    xgb.fit(X_train, y_train, X_val=X_val, y_val=y_val)

    xgb_val_proba = xgb.predict_proba(X_val)
    xgb_val_metrics = evaluate(y_val.values, xgb_val_proba)

    xgb_proba = xgb.predict_proba(X_test)
    xgb_metrics = evaluate(y_test.values, xgb_proba)
    log.info(
        f"[XGBoost] test AUC={xgb_metrics['auc']:.4f} KS={xgb_metrics['ks']:.4f} "
        f"Gini={xgb_metrics['gini']:.4f} Brier={xgb_metrics['brier']:.4f}"
    )

    # ---- comparison table (held-out test AUC/KS/Gini/Brier per model) ----
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    comparison_path = RESULTS_DIR / "comparison.csv"
    with open(comparison_path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(
            fh, fieldnames=["model", "auc", "ks", "gini", "brier"]
        )
        writer.writeheader()
        writer.writerow(
            {
                "model": "scorecard",
                "auc": score_metrics["auc"],
                "ks": score_metrics["ks"],
                "gini": score_metrics["gini"],
                "brier": score_metrics["brier"],
            }
        )
        writer.writerow(
            {
                "model": "xgboost",
                "auc": xgb_metrics["auc"],
                "ks": xgb_metrics["ks"],
                "gini": xgb_metrics["gini"],
                "brier": xgb_metrics["brier"],
            }
        )
    log.info(f"[Comparison] wrote {comparison_path}")

    # ---- champion selection on VALIDATION KS (test set stays strictly held-out) ----
    # Prefer scorecard if its validation KS is within 5 points of XGBoost.
    val_ks_gap = xgb_val_metrics["ks"] - score_val_metrics["ks"]
    test_ks_gap = xgb_metrics["ks"] - score_metrics["ks"]
    champion = "scorecard" if val_ks_gap <= 0.05 else "xgboost"
    log.info(f"[Champion] {champion} (val KS gap={val_ks_gap:.4f}, test KS gap={test_ks_gap:.4f})")

    # ---- persist artifacts ----
    scorecard_path = PROCESSED_DIR / "scorecard"
    xgb_path = PROCESSED_DIR / "xgboost"
    scorecard.save(scorecard_path)
    xgb.save(xgb_path)

    # Champion metrics for /model-info + flat fields retained for compatibility.
    champion_metrics = score_metrics if champion == "scorecard" else xgb_metrics
    manifest = {
        "champion": champion,
        "version": "1.0.0",
        "metrics": {
            "auc": champion_metrics["auc"],
            "ks": champion_metrics["ks"],
            "gini": champion_metrics["gini"],
            "brier": champion_metrics["brier"],
        },
        "scorecard_auc": score_metrics["auc"],
        "scorecard_ks": score_metrics["ks"],
        "xgb_auc": xgb_metrics["auc"],
        "xgb_ks": xgb_metrics["ks"],
        "ks_gap": test_ks_gap,
        "val_ks_gap": val_ks_gap,
        "n_train": len(X_train),
        "n_val": len(X_val),
        "n_test": len(X_test),
        "dataset": dataset_name,
    }
    CHAMPION_MANIFEST.parent.mkdir(parents=True, exist_ok=True)
    with open(CHAMPION_MANIFEST, "w", encoding="utf-8") as fh:
        json.dump(manifest, fh, indent=2)

    # ---- Drift monitoring reference ----
    if champion == "scorecard":
        drift_features = list(scorecard.features)
        ref_scores = scorecard.predict_proba(X_train_woe)
    else:
        drift_features = list(xgb.features)
        ref_scores = xgb.predict_proba(X_train)

    drift_monitor = DriftMonitor(
        reference_data=X_train[drift_features] if drift_features else None,
        features=drift_features,
        reference_scores=ref_scores,
    )
    drift_monitor.save(PROCESSED_DIR / "drift_reference.json")
    log.info(f"[Drift] saved reference to {PROCESSED_DIR / 'drift_reference.json'}")

    # ---- MLflow logging ----
    init_tracking()
    with RunLogger(
        run_name="hybrid_training",
        tags={
            "dataset": dataset_name,
            "champion": champion,
            "model_stage": "champion",
        },
    ) as run_logger:
        run_logger.log_params(
            {
                "model_types": "logistic_regression_scorecard,xgboost",
                "n_train": len(X_train),
                "n_val": len(X_val),
                "n_test": len(X_test),
                "champion": champion,
                "scale_pos_weight": getattr(xgb, "scale_pos_weight", None),
            }
        )
        run_logger.log_metrics(
            {
                "scorecard_auc": score_metrics["auc"],
                "scorecard_ks": score_metrics["ks"],
                "scorecard_brier": score_metrics["brier"],
                "xgb_auc": xgb_metrics["auc"],
                "xgb_ks": xgb_metrics["ks"],
                "xgb_brier": xgb_metrics["brier"],
                "champion_ks": champion_metrics["ks"],
            }
        )
        run_logger.log_artifact(maps_path, artifact_path="binning_maps")
        run_logger.log_artifact(CHAMPION_MANIFEST, artifact_path="manifest")
        run_logger.log_model_sklearn(scorecard.model, artifact_path="scorecard_model")
        run_logger.log_model_xgboost(xgb.model, artifact_path="xgb_model")

    return {
        "scorecard_metrics": score_metrics,
        "xgb_metrics": xgb_metrics,
        "champion": champion,
        "n_train": len(X_train),
        "n_test": len(X_test),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Train credit risk pipeline")
    parser.add_argument("--csv", default=None, help="Path to application_train.csv")
    args = parser.parse_args()
    train_and_evaluate(args.csv)


if __name__ == "__main__":
    main()
