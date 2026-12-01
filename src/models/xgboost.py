"""XGBoost classifier pipeline on raw (non-WoE) features."""
from __future__ import annotations

import json
import logging
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from xgboost import XGBClassifier

from src.config import XGB_EVAL_METRIC, XGB_OBJECTIVE
from src.data.imbalance import xgb_scale_pos_weight
from src.security import assert_artifact_trusted, write_checksum

logger = logging.getLogger(__name__)


class XGBoostModel:
    """XGBClassifier with scale_pos_weight, early stopping, and optional calibration."""

    def __init__(
        self,
        n_estimators: int = 500,
        max_depth: int = 6,
        learning_rate: float = 0.05,
        subsample: float = 0.8,
        colsample_bytree: float = 0.8,
        random_seed: int = 42,
        calibrate: bool = False,
        early_stopping_rounds: int | None = 50,
    ) -> None:
        self.params = {
            "objective": XGB_OBJECTIVE,
            "eval_metric": XGB_EVAL_METRIC,
            "n_estimators": n_estimators,
            "max_depth": max_depth,
            "learning_rate": learning_rate,
            "subsample": subsample,
            "colsample_bytree": colsample_bytree,
            "random_state": random_seed,
            "n_jobs": 1,
        }
        self.calibrate = calibrate
        self.early_stopping_rounds = early_stopping_rounds
        from typing import Any

        self.model: XGBClassifier | None = None
        self.calibrator: Any = None
        self.features: list[str] = []
        self.scale_pos_weight: float | None = None
        self._encoders: dict[str, dict] = {}

    def _encode_object_cols(self, X: pd.DataFrame, fit: bool = False) -> pd.DataFrame:
        X = X.copy()
        for col in X.select_dtypes(include="object").columns:
            if fit:
                uniq = X[col].astype(str).unique()
                self._encoders[col] = {v: i for i, v in enumerate(uniq)}
            X[col] = X[col].astype(str).map(self._encoders.get(col, {})).fillna(-1).astype(float)
        return X

    def fit(
        self,
        X: pd.DataFrame,
        y: pd.Series,
        X_val: pd.DataFrame | None = None,
        y_val: pd.Series | None = None,
    ) -> XGBoostModel:
        self.features = list(X.columns)
        X_enc = self._encode_object_cols(X, fit=True)
        scale_pos_weight = xgb_scale_pos_weight(y)
        self.scale_pos_weight = scale_pos_weight

        model_params = dict(self.params)
        fit_kwargs: dict = {"verbose": False}
        X_val_enc: pd.DataFrame | None = None
        if X_val is not None and y_val is not None:
            X_val_enc = self._encode_object_cols(X_val[self.features], fit=False)
            fit_kwargs["eval_set"] = [(X_val_enc, y_val)]
            if self.early_stopping_rounds is not None:
                model_params["early_stopping_rounds"] = self.early_stopping_rounds

        self.model = XGBClassifier(**model_params, scale_pos_weight=scale_pos_weight)
        self.model.fit(X_enc, y, **fit_kwargs)

        if self.calibrate and X_val_enc is not None and y_val is not None and self.model is not None:
            from sklearn.calibration import CalibratedClassifierCV
            from sklearn.frozen import FrozenEstimator

            method = "isotonic" if len(y_val) >= 200 else "sigmoid"
            self.calibrator = CalibratedClassifierCV(
                FrozenEstimator(self.model), method=method
            )
            self.calibrator.fit(X_val_enc, y_val)

        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        if self.model is None:
            raise RuntimeError("XGBoost model not fitted. Call fit() first.")
        X_sel = X[self.features]
        X_sel = self._encode_object_cols(X_sel, fit=False)
        # Log novel-category rate for observability (unseen categories -> -1).
        for col in X_sel.select_dtypes(include="number").columns:
            if col in self._encoders:
                novel_frac = float((X_sel[col] == -1).mean())
                if novel_frac > 0:
                    logger.warning(
                        "Novel/unmapped categories in inference column %s: %.1f%% of rows",
                        col,
                        novel_frac * 100,
                    )
        if self.calibrator is not None:
            return np.asarray(self.calibrator.predict_proba(X_sel)[:, 1])
        return np.asarray(self.model.predict_proba(X_sel)[:, 1])

    # ----------------------------------------------------------------- persistence
    def save(self, directory: str | Path) -> None:
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        model_path = directory / "xgboost_model.pkl"
        joblib.dump(self.model, model_path)
        write_checksum(model_path)
        calibrator_path = directory / "xgboost_calibrator.pkl"
        if self.calibrator is not None:
            joblib.dump(self.calibrator, calibrator_path)
            write_checksum(calibrator_path)
        elif calibrator_path.exists():
            calibrator_path.unlink()
            sidecar = calibrator_path.with_suffix(".pkl.sha256")
            if sidecar.exists():
                sidecar.unlink()
        payload = {
            "features": self.features,
            "encoders": self._encoders,
            "params": self.params,
            "calibrate": self.calibrate,
            "early_stopping_rounds": self.early_stopping_rounds,
            "has_calibrator": self.calibrator is not None,
            "scale_pos_weight": self.scale_pos_weight,
        }
        with open(directory / "xgboost_meta.json", "w", encoding="utf-8") as fh:
            json.dump(payload, fh, indent=2)

    @classmethod
    def load(cls, directory: str | Path) -> XGBoostModel:
        directory = Path(directory)
        model_path = directory / "xgboost_model.pkl"
        assert_artifact_trusted(model_path)
        with open(directory / "xgboost_meta.json", encoding="utf-8") as fh:
            payload = json.load(fh)
        p = payload["params"]
        obj = cls(
            n_estimators=p.get("n_estimators", 500),
            max_depth=p.get("max_depth", 6),
            learning_rate=p.get("learning_rate", 0.05),
            subsample=p.get("subsample", 0.8),
            colsample_bytree=p.get("colsample_bytree", 0.8),
            random_seed=p.get("random_state", 42),
            calibrate=payload.get("calibrate", False),
            early_stopping_rounds=payload.get("early_stopping_rounds", 50),
        )
        obj.features = payload["features"]
        obj._encoders = payload.get("encoders", {})
        obj.scale_pos_weight = payload.get("scale_pos_weight")
        obj.model = joblib.load(model_path)
        calibrator_path = directory / "xgboost_calibrator.pkl"
        if payload.get("has_calibrator") and calibrator_path.exists():
            assert_artifact_trusted(calibrator_path)
            obj.calibrator = joblib.load(calibrator_path)
        return obj
