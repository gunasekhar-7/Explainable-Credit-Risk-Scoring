"""Cleaning: missing-value strategy, outlier caps, type fixes for credit data."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd

from src.config import (
    MISSING_CATEGORY,
    MISSING_MEDIAN_MAX,
    MISSING_THRESHOLD_DROP,
    WINSOR_LOWER,
    WINSOR_UPPER,
)


def flag_missing(df: pd.DataFrame) -> pd.DataFrame:
    """Add an _IS_MISSING indicator column for every column with missing values."""
    df = df.copy()
    for col in df.columns:
        if df[col].isna().any():
            df[f"{col}_IS_MISSING"] = df[col].isna().astype(int)
    return df


def drop_high_missing(
    df: pd.DataFrame, threshold: float = MISSING_THRESHOLD_DROP
) -> pd.DataFrame:
    """Drop columns with missing fraction above `threshold`."""
    missing_frac = df.isna().mean()
    to_drop = missing_frac[missing_frac > threshold].index.tolist()
    return df.drop(columns=to_drop), to_drop  # type: ignore[return-value]


def median_impute_low_missing(
    df: pd.DataFrame, max_missing: float = MISSING_MEDIAN_MAX
) -> pd.DataFrame:
    """Median-impute numeric columns whose missing fraction is <= max_missing."""
    df = df.copy()
    for col in df.select_dtypes(include="number").columns:
        frac = df[col].isna().mean()
        if 0 < frac <= max_missing:
            df[col] = df[col].fillna(df[col].median())
    return df


def categorical_missing_to_category(
    df: pd.DataFrame, category: str = MISSING_CATEGORY
) -> pd.DataFrame:
    """Fill missing categorical/object values with a dedicated MISSING category."""
    df = df.copy()
    for col in df.select_dtypes(exclude="number").columns:
        df[col] = df[col].fillna(category).astype(str)
    return df


def winsorize(
    df: pd.DataFrame, lower: float = WINSOR_LOWER, upper: float = WINSOR_UPPER
) -> pd.DataFrame:
    """Winsorize numeric columns at the given quantiles (credit-risk convention)."""
    df = df.copy()
    for col in df.select_dtypes(include="number").columns:
        lo = df[col].quantile(lower)
        hi = df[col].quantile(upper)
        df[col] = df[col].clip(lower=lo, upper=hi)
    return df


def fix_types(df: pd.DataFrame) -> pd.DataFrame:
    """Convert flag columns to int/binary; coerce DAYS-based columns to numeric."""
    df = df.copy()
    flag_cols = [c for c in df.columns if c.upper().startswith("FLAG_")]
    for col in flag_cols:
        df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0).astype(int)

    for col in df.columns:
        if col.upper().startswith("DAYS_"):
            df[col] = pd.to_numeric(df[col], errors="coerce")
    return df


def clean(
    df: pd.DataFrame,
    *,
    drop_high_missing_cols: bool = True,
    winsorize_cols: bool = True,
) -> pd.DataFrame:
    """Full stateless cleaning pipeline for application data (useful for EDA/tests)."""
    df = fix_types(df)
    df = categorical_missing_to_category(df)
    if drop_high_missing_cols:
        df, _ = drop_high_missing(df)  # type: ignore[assignment]
    df = median_impute_low_missing(df)
    if winsorize_cols:
        df = winsorize(df)
    return df


class CleaningTransformer:
    """Fit-on-train cleaning transformer for leak-free train/val/test and serving parity.

    Fits dropped high-missing columns, training medians, and winsorization quantiles
    strictly on the training split, then applies identical transformations to validation,
    test, and inference batches.
    """

    def __init__(
        self,
        *,
        drop_threshold: float = MISSING_THRESHOLD_DROP,
        median_max: float = MISSING_MEDIAN_MAX,
        winsor_lower: float = WINSOR_LOWER,
        winsor_upper: float = WINSOR_UPPER,
        drop_high_missing_cols: bool = True,
        winsorize_cols: bool = True,
    ) -> None:
        self.drop_threshold = drop_threshold
        self.median_max = median_max
        self.winsor_lower = winsor_lower
        self.winsor_upper = winsor_upper
        self.drop_high_missing_cols = drop_high_missing_cols
        self.winsorize_cols = winsorize_cols
        self.dropped_cols: list[str] = []
        self.impute_cols: list[str] = []
        self.medians: dict[str, float] = {}
        self.winsor_bounds: dict[str, tuple[float, float]] = {}
        self.categorical_cols: list[str] = []
        self.fitted: bool = False

    def fit(self, df: pd.DataFrame) -> CleaningTransformer:
        work = fix_types(df)
        work = categorical_missing_to_category(work)

        if self.drop_high_missing_cols:
            missing_frac = work.isna().mean()
            self.dropped_cols = missing_frac[missing_frac > self.drop_threshold].index.tolist()
            work = work.drop(columns=self.dropped_cols)
        else:
            self.dropped_cols = []

        self.categorical_cols = work.select_dtypes(exclude="number").columns.tolist()
        numeric_cols = work.select_dtypes(include="number").columns.tolist()

        self.impute_cols = []
        self.medians = {}
        for col in numeric_cols:
            frac = float(work[col].isna().mean())
            med = work[col].median()
            if pd.notna(med):
                self.medians[col] = float(med)
            if 0 < frac <= self.median_max:
                self.impute_cols.append(col)
                if col in self.medians:
                    work[col] = work[col].fillna(self.medians[col])

        self.winsor_bounds = {}
        if self.winsorize_cols:
            for col in numeric_cols:
                lo = work[col].quantile(self.winsor_lower)
                hi = work[col].quantile(self.winsor_upper)
                if pd.notna(lo) and pd.notna(hi):
                    self.winsor_bounds[col] = (float(lo), float(hi))

        self.fitted = True
        return self

    def transform(
        self, df: pd.DataFrame, *, impute_all_numeric: bool = False
    ) -> pd.DataFrame:
        if not self.fitted:
            raise RuntimeError("CleaningTransformer not fitted. Call fit() first.")
        work = fix_types(df)
        to_drop = [c for c in self.dropped_cols if c in work.columns]
        if to_drop:
            work = work.drop(columns=to_drop)

        for col in self.categorical_cols:
            if col in work.columns:
                work[col] = work[col].fillna(MISSING_CATEGORY).astype(str)
        # Also coerce any other non-numeric columns consistently
        work = categorical_missing_to_category(work)

        cols_to_impute = list(self.medians) if impute_all_numeric else self.impute_cols
        for col in cols_to_impute:
            if col in work.columns and col in self.medians:
                work[col] = pd.to_numeric(work[col], errors="coerce").fillna(self.medians[col])

        if self.winsorize_cols:
            for col, (lo, hi) in self.winsor_bounds.items():
                if col in work.columns:
                    work[col] = pd.to_numeric(work[col], errors="coerce").clip(lower=lo, upper=hi)
        return work

    def fit_transform(self, df: pd.DataFrame) -> pd.DataFrame:
        return self.fit(df).transform(df)

    def to_dict(self) -> dict[str, Any]:
        return {
            "drop_threshold": self.drop_threshold,
            "median_max": self.median_max,
            "winsor_lower": self.winsor_lower,
            "winsor_upper": self.winsor_upper,
            "drop_high_missing_cols": self.drop_high_missing_cols,
            "winsorize_cols": self.winsorize_cols,
            "dropped_cols": self.dropped_cols,
            "impute_cols": self.impute_cols,
            "medians": self.medians,
            "winsor_bounds": {k: list(v) for k, v in self.winsor_bounds.items()},
            "categorical_cols": self.categorical_cols,
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> CleaningTransformer:
        obj = cls(
            drop_threshold=payload.get("drop_threshold", MISSING_THRESHOLD_DROP),
            median_max=payload.get("median_max", MISSING_MEDIAN_MAX),
            winsor_lower=payload.get("winsor_lower", WINSOR_LOWER),
            winsor_upper=payload.get("winsor_upper", WINSOR_UPPER),
            drop_high_missing_cols=payload.get("drop_high_missing_cols", True),
            winsorize_cols=payload.get("winsorize_cols", True),
        )
        obj.dropped_cols = list(payload.get("dropped_cols", []))
        obj.impute_cols = list(payload.get("impute_cols", []))
        obj.medians = {k: float(v) for k, v in payload.get("medians", {}).items()}
        obj.winsor_bounds = {
            k: (float(v[0]), float(v[1]))
            for k, v in payload.get("winsor_bounds", {}).items()
        }
        obj.categorical_cols = list(payload.get("categorical_cols", []))
        obj.fitted = True
        return obj

    def save(self, path: str | Path) -> None:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        with open(p, "w", encoding="utf-8") as fh:
            json.dump(self.to_dict(), fh, indent=2)

    @classmethod
    def load(cls, path: str | Path) -> CleaningTransformer:
        with open(path, encoding="utf-8") as fh:
            return cls.from_dict(json.load(fh))
