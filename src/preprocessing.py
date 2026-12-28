"""Data cleaning, leakage-free splitting, feature engineering, and ColumnTransformer builders."""

from __future__ import annotations

import json
import logging
from typing import Tuple

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.config import (
    ADD_ON_SERVICE_COLS,
    CATEGORICAL_FEATURES,
    FEATURE_NAMES_PATH,
    ID_COL,
    NUMERIC_FEATURES,
    RANDOM_STATE,
    TARGET_COL,
    TEST_DATA_PATH,
    TEST_SIZE,
    TRAIN_DATA_PATH,
    ensure_directories,
)

logger = logging.getLogger(__name__)


def clean_raw_dataframe(df: pd.DataFrame) -> Tuple[pd.DataFrame, dict[str, int | float]]:
    """Clean raw Telco dataframe without fitting any stateful transformers.

    - Strips whitespace in TotalCharges, coerces blanks to NaN, converts to float64.
    - Logs exact missing count (expected 11 rows where tenure == 0).
    - Drops customerID and encodes Churn ('Yes' -> 1, 'No' -> 0).
    """
    cleaned = df.copy()

    # Coerce TotalCharges from string/object with blank spaces to float64
    total_charges_str = cleaned["TotalCharges"].astype(str).str.strip()
    cleaned["TotalCharges"] = pd.to_numeric(
        total_charges_str.replace("", np.nan), errors="coerce"
    ).astype("float64")

    missing_tc = int(cleaned["TotalCharges"].isna().sum())
    zero_tenure_missing = int(
        cleaned.loc[cleaned["TotalCharges"].isna(), "tenure"].eq(0).sum()
    )
    logger.info(
        "TotalCharges cleaning: %d missing values coerced to NaN (%d have tenure == 0).",
        missing_tc,
        zero_tenure_missing,
    )

    if ID_COL in cleaned.columns:
        cleaned = cleaned.drop(columns=[ID_COL])

    if not pd.api.types.is_numeric_dtype(cleaned[TARGET_COL]):
        cleaned[TARGET_COL] = (
            cleaned[TARGET_COL].astype(str).str.strip().map({"Yes": 1, "No": 0})
        )
    cleaned[TARGET_COL] = cleaned[TARGET_COL].astype(int)

    stats = {
        "n_rows": int(cleaned.shape[0]),
        "n_cols": int(cleaned.shape[1]),
        "total_charges_missing": missing_tc,
        "total_charges_missing_zero_tenure": zero_tenure_missing,
        "churn_positive_count": int(cleaned[TARGET_COL].sum()),
        "churn_negative_count": int((cleaned[TARGET_COL] == 0).sum()),
        "churn_rate": float(cleaned[TARGET_COL].mean()),
    }
    return cleaned, stats


def split_and_save_data(
    cleaned_df: pd.DataFrame,
    test_size: float = TEST_SIZE,
    random_state: int = RANDOM_STATE,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Perform stratified 80/20 split BEFORE any imputation, scaling, or encoding."""
    ensure_directories()

    X = cleaned_df.drop(columns=[TARGET_COL])
    y = cleaned_df[TARGET_COL]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        stratify=y,
        random_state=random_state,
    )

    train_df = X_train.copy()
    train_df[TARGET_COL] = y_train
    test_df = X_test.copy()
    test_df[TARGET_COL] = y_test

    train_df.to_csv(TRAIN_DATA_PATH, index=False)
    test_df.to_csv(TEST_DATA_PATH, index=False)

    logger.info(
        "Stratified split saved -> train: %s (churn rate=%.4f), test: %s (churn rate=%.4f)",
        train_df.shape,
        float(y_train.mean()),
        test_df.shape,
        float(y_test.mean()),
    )
    return X_train, X_test, y_train, y_test


class TelcoFeatureEngineer(BaseEstimator, TransformerMixin):
    """Create domain-driven Telco churn features inside an sklearn Pipeline without mutating input."""

    def fit(self, X: pd.DataFrame, y: pd.Series | None = None) -> "TelcoFeatureEngineer":
        """Stateless transformer; records expected output columns."""
        self.feature_names_in_ = list(X.columns) if hasattr(X, "columns") else None
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """Compute engineered features on a copy of the input DataFrame."""
        df = X.copy()

        # Ensure TotalCharges is numeric float64 even if raw strings are passed at inference
        if not pd.api.types.is_numeric_dtype(df["TotalCharges"]):
            df["TotalCharges"] = pd.to_numeric(
                df["TotalCharges"].astype(str).str.strip().replace("", np.nan),
                errors="coerce",
            ).astype("float64")

        tenure = df["tenure"].astype("float64")
        monthly = df["MonthlyCharges"].astype("float64")
        total = df["TotalCharges"].astype("float64")

        # For tenure == 0 customers, cumulative spend is 0.0 when TotalCharges is NaN;
        # otherwise preserve NaN so SimpleImputer inside ColumnTransformer handles imputation leak-free.
        avg_spend = np.where(
            tenure <= 0,
            0.0,
            total / np.maximum(tenure, 1.0),
        )
        df["AvgMonthlySpend"] = pd.Series(avg_spend, index=df.index, dtype="float64")

        df["ChargeToAvgRatio"] = np.where(
            df["AvgMonthlySpend"].isna(),
            np.nan,
            monthly / np.maximum(df["AvgMonthlySpend"].fillna(0.0), 1e-5),
        )

        # Lifecycle cohort bins covering [0, 12], (12, 24], (24, 48], (48, inf)
        df["TenureGroup"] = pd.cut(
            tenure,
            bins=[-1.0, 12.0, 24.0, 48.0, np.inf],
            labels=["0-12m", "13-24m", "25-48m", "49-72m"],
        ).astype(str)

        # Active add-on service count
        df["TotalAddOnServices"] = (
            df[list(ADD_ON_SERVICE_COLS)].eq("Yes").sum(axis=1).astype("int64")
        )

        # Billing, contract, and fiber-support interaction flags
        df["HasAutoPay"] = (
            df["PaymentMethod"]
            .astype(str)
            .str.contains("automatic", case=False, na=False)
            .astype("int64")
        )
        df["IsMonthToMonth"] = (
            df["Contract"].astype(str).eq("Month-to-month").astype("int64")
        )
        df["FiberNoSupport"] = (
            (df["InternetService"].astype(str) == "Fiber optic")
            & (df["TechSupport"].astype(str) != "Yes")
            & (df["OnlineSecurity"].astype(str) != "Yes")
        ).astype("int64")

        return df


def build_preprocessor(scale_numeric: bool = True) -> ColumnTransformer:
    """Build ColumnTransformer for engineered Telco features.

    Parameters
    ----------
    scale_numeric:
        True for linear models (adds StandardScaler); False for tree ensembles so
        SHAP values map directly to interpretable raw feature units.
    """
    num_steps: list[tuple[str, BaseEstimator]] = [
        ("imputer", SimpleImputer(strategy="median")),
    ]
    if scale_numeric:
        num_steps.append(("scaler", StandardScaler()))

    numeric_pipeline = Pipeline(steps=num_steps)

    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            (
                "encoder",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
            ),
        ]
    )

    return ColumnTransformer(
        transformers=[
            ("num", numeric_pipeline, list(NUMERIC_FEATURES)),
            ("cat", categorical_pipeline, list(CATEGORICAL_FEATURES)),
        ],
        remainder="drop",
        verbose_feature_names_out=True,
    )


def get_clean_feature_names(preprocessor: ColumnTransformer) -> list[str]:
    """Extract human-readable feature names without 'num__' / 'cat__' prefixes."""
    raw_names = preprocessor.get_feature_names_out()
    clean_names: list[str] = []
    for name in raw_names:
        cleaned = str(name)
        for prefix in ("num__", "cat__"):
            if cleaned.startswith(prefix):
                cleaned = cleaned[len(prefix) :]
                break
        clean_names.append(cleaned)
    return clean_names


def save_feature_names(feature_names: list[str]) -> None:
    """Persist transformed feature names to data/processed/feature_names.json."""
    ensure_directories()
    with FEATURE_NAMES_PATH.open("w", encoding="utf-8") as f:
        json.dump({"feature_names": feature_names, "count": len(feature_names)}, f, indent=2)
    logger.info("Saved %d transformed feature names to %s", len(feature_names), FEATURE_NAMES_PATH)
