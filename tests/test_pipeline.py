"""Unit and integration tests for data cleaning, feature engineering, no-leakage preprocessing, and inference."""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import joblib
import numpy as np
import pandas as pd
import pytest

from src.config import RAW_DATA_PATH, XGB_OPTUNA_PATH
from src.data_loader import load_raw_data
from src.preprocessing import (
    TelcoFeatureEngineer,
    build_preprocessor,
    clean_raw_dataframe,
    get_clean_feature_names,
)


def _sample_raw_rows() -> pd.DataFrame:
    """Create minimal representative sample rows matching the raw Telco schema."""
    return pd.DataFrame(
        [
            {
                "customerID": "0001-TEST",
                "gender": "Female",
                "SeniorCitizen": 0,
                "Partner": "Yes",
                "Dependents": "No",
                "tenure": 0,
                "PhoneService": "No",
                "MultipleLines": "No phone service",
                "InternetService": "DSL",
                "OnlineSecurity": "Yes",
                "OnlineBackup": "No",
                "DeviceProtection": "Yes",
                "TechSupport": "Yes",
                "StreamingTV": "No",
                "StreamingMovies": "No",
                "Contract": "Two year",
                "PaperlessBilling": "No",
                "PaymentMethod": "Bank transfer (automatic)",
                "MonthlyCharges": 52.55,
                "TotalCharges": " ",
                "Churn": "No",
            },
            {
                "customerID": "0002-TEST",
                "gender": "Male",
                "SeniorCitizen": 1,
                "Partner": "No",
                "Dependents": "No",
                "tenure": 3,
                "PhoneService": "Yes",
                "MultipleLines": "Yes",
                "InternetService": "Fiber optic",
                "OnlineSecurity": "No",
                "OnlineBackup": "No",
                "DeviceProtection": "No",
                "TechSupport": "No",
                "StreamingTV": "Yes",
                "StreamingMovies": "Yes",
                "Contract": "Month-to-month",
                "PaperlessBilling": "Yes",
                "PaymentMethod": "Electronic check",
                "MonthlyCharges": 99.65,
                "TotalCharges": "295.40",
                "Churn": "Yes",
            },
            {
                "customerID": "0003-TEST",
                "gender": "Female",
                "SeniorCitizen": 0,
                "Partner": "Yes",
                "Dependents": "Yes",
                "tenure": 36,
                "PhoneService": "Yes",
                "MultipleLines": "No",
                "InternetService": "No",
                "OnlineSecurity": "No internet service",
                "OnlineBackup": "No internet service",
                "DeviceProtection": "No internet service",
                "TechSupport": "No internet service",
                "StreamingTV": "No internet service",
                "StreamingMovies": "No internet service",
                "Contract": "One year",
                "PaperlessBilling": "No",
                "PaymentMethod": "Credit card (automatic)",
                "MonthlyCharges": 20.15,
                "TotalCharges": "720.50",
                "Churn": "No",
            },
        ]
    )


def test_data_loading_and_zero_nans_after_preprocessing() -> None:
    """Verify raw dataset loading, TotalCharges cleaning, and zero NaNs after ColumnTransformer."""
    if RAW_DATA_PATH.exists():
        raw_df = load_raw_data(auto_download=False)
        assert raw_df.shape == (7043, 21)
    else:
        raw_df = _sample_raw_rows()

    cleaned_df, stats = clean_raw_dataframe(raw_df)
    assert "customerID" not in cleaned_df.columns
    assert cleaned_df["TotalCharges"].dtype == np.float64
    assert set(cleaned_df["Churn"].unique()).issubset({0, 1})

    if RAW_DATA_PATH.exists():
        assert stats["total_charges_missing"] == 11
        assert stats["total_charges_missing_zero_tenure"] == 11

    X = cleaned_df.drop(columns=["Churn"])
    fe = TelcoFeatureEngineer()
    X_eng = fe.fit_transform(X)

    preprocessor = build_preprocessor(scale_numeric=False)
    X_proc = preprocessor.fit_transform(X_eng)
    assert not np.isnan(X_proc).any(), "Preprocessed matrix must contain zero NaNs."

    clean_names = get_clean_feature_names(preprocessor)
    assert len(clean_names) == X_proc.shape[1]
    assert all(not n.startswith("num__") and not n.startswith("cat__") for n in clean_names)


def test_feature_engineer_creates_features_without_mutating_input() -> None:
    """Verify TelcoFeatureEngineer creates all domain features and leaves input DataFrame untouched."""
    cleaned_df, _ = clean_raw_dataframe(_sample_raw_rows())
    X_orig = cleaned_df.drop(columns=["Churn"])
    X_snapshot = X_orig.copy(deep=True)

    fe = TelcoFeatureEngineer()
    X_transformed = fe.fit_transform(X_orig)

    # Input DataFrame must remain completely unmutated
    pd.testing.assert_frame_equal(X_orig, X_snapshot)

    expected_features = {
        "AvgMonthlySpend",
        "ChargeToAvgRatio",
        "TenureGroup",
        "TotalAddOnServices",
        "HasAutoPay",
        "IsMonthToMonth",
        "FiberNoSupport",
    }
    assert expected_features.issubset(set(X_transformed.columns))

    # Row 0: tenure=0, TotalCharges=NaN -> AvgMonthlySpend=0.0, HasAutoPay=1, IsMonthToMonth=0, FiberNoSupport=0
    assert X_transformed.iloc[0]["AvgMonthlySpend"] == pytest.approx(0.0)
    assert X_transformed.iloc[0]["TenureGroup"] == "0-12m"
    assert X_transformed.iloc[0]["HasAutoPay"] == 1
    assert X_transformed.iloc[0]["IsMonthToMonth"] == 0
    assert X_transformed.iloc[0]["FiberNoSupport"] == 0
    assert X_transformed.iloc[0]["TotalAddOnServices"] == 3

    # Row 1: Fiber optic with no TechSupport and no OnlineSecurity, Month-to-month, Electronic check
    assert X_transformed.iloc[1]["FiberNoSupport"] == 1
    assert X_transformed.iloc[1]["IsMonthToMonth"] == 1
    assert X_transformed.iloc[1]["HasAutoPay"] == 0
    assert X_transformed.iloc[1]["TotalAddOnServices"] == 2
    assert X_transformed.iloc[1]["AvgMonthlySpend"] == pytest.approx(295.40 / 3.0)


def test_saved_optuna_pipeline_inference() -> None:
    """Verify saved xgb_optuna_pipeline.joblib loads and returns valid probabilities in [0, 1]."""
    if not XGB_OPTUNA_PATH.exists():
        pytest.skip(f"Trained model artifact not found at {XGB_OPTUNA_PATH}. Run main.py first.")

    pipeline = joblib.load(XGB_OPTUNA_PATH)
    cleaned_df, _ = clean_raw_dataframe(_sample_raw_rows())
    X_sample = cleaned_df.drop(columns=["Churn"])

    probs = pipeline.predict_proba(X_sample)
    assert probs.shape == (len(X_sample), 2)
    assert np.all(np.isfinite(probs))
    assert np.all((probs >= 0.0) & (probs <= 1.0))
    assert np.allclose(probs.sum(axis=1), 1.0, atol=1e-5)

    # High-risk Fiber/Month-to-Month/Electronic-check customer (row 1) should have higher risk than 3-year non-fiber customer (row 2)
    assert probs[1, 1] > probs[2, 1]
