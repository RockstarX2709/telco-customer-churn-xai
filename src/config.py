"""Centralized configuration, paths, and constants for the churn prediction pipeline."""

from pathlib import Path

# Project Root & Directory Structure
PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent
DATA_DIR: Path = PROJECT_ROOT / "data"
RAW_DATA_DIR: Path = DATA_DIR / "raw"
PROCESSED_DATA_DIR: Path = DATA_DIR / "processed"
MODELS_DIR: Path = PROJECT_ROOT / "models"
REPORTS_DIR: Path = PROJECT_ROOT / "reports"
FIGURES_DIR: Path = REPORTS_DIR / "figures"
NOTEBOOKS_DIR: Path = PROJECT_ROOT / "notebooks"

# Key File Paths
RAW_DATA_PATH: Path = RAW_DATA_DIR / "telco_churn.csv"
TRAIN_DATA_PATH: Path = PROCESSED_DATA_DIR / "train.csv"
TEST_DATA_PATH: Path = PROCESSED_DATA_DIR / "test.csv"
FEATURE_NAMES_PATH: Path = PROCESSED_DATA_DIR / "feature_names.json"

BASELINE_LR_PATH: Path = MODELS_DIR / "baseline_lr_pipeline.joblib"
BASELINE_RF_PATH: Path = MODELS_DIR / "baseline_rf_pipeline.joblib"
BASELINE_XGB_PATH: Path = MODELS_DIR / "baseline_xgb_pipeline.joblib"
XGB_OPTUNA_PATH: Path = MODELS_DIR / "xgb_optuna_pipeline.joblib"
OPTUNA_STUDY_PATH: Path = MODELS_DIR / "optuna_study.pkl"

METRICS_SUMMARY_PATH: Path = REPORTS_DIR / "metrics_summary.json"
SHAP_TOP_DRIVERS_PATH: Path = REPORTS_DIR / "shap_top_drivers.json"

# Dataset Source URLs (IBM official sample dataset & reliable mirrors)
DATASET_URLS: tuple[str, ...] = (
    "https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/master/data/Telco-Customer-Churn.csv",
    "https://raw.githubusercontent.com/treselle-systems/customer_churn_analysis/master/WA_Fn-UseC_-Telco-Customer-Churn.csv",
    "https://raw.githubusercontent.com/blastchar/telco-customer-churn/master/WA_Fn-UseC_-Telco-Customer-Churn.csv",
)

EXPECTED_ROW_COUNT: int = 7043
EXPECTED_COL_COUNT: int = 21
EXPECTED_COLUMNS: tuple[str, ...] = (
    "customerID",
    "gender",
    "SeniorCitizen",
    "Partner",
    "Dependents",
    "tenure",
    "PhoneService",
    "MultipleLines",
    "InternetService",
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
    "Contract",
    "PaperlessBilling",
    "PaymentMethod",
    "MonthlyCharges",
    "TotalCharges",
    "Churn",
)

# Reproducibility & Modeling Constants
RANDOM_STATE: int = 42
TEST_SIZE: float = 0.20
CV_FOLDS: int = 5
OPTUNA_N_TRIALS: int = 65
DPI: int = 300

TARGET_COL: str = "Churn"
ID_COL: str = "customerID"

ADD_ON_SERVICE_COLS: tuple[str, ...] = (
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
)

NUMERIC_FEATURES: tuple[str, ...] = (
    "tenure",
    "MonthlyCharges",
    "TotalCharges",
    "AvgMonthlySpend",
    "ChargeToAvgRatio",
    "TotalAddOnServices",
    "SeniorCitizen",
    "HasAutoPay",
    "IsMonthToMonth",
    "FiberNoSupport",
)

CATEGORICAL_FEATURES: tuple[str, ...] = (
    "gender",
    "Partner",
    "Dependents",
    "PhoneService",
    "MultipleLines",
    "InternetService",
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
    "Contract",
    "PaperlessBilling",
    "PaymentMethod",
    "TenureGroup",
)


def ensure_directories() -> None:
    """Create all project output directories if they do not exist."""
    for directory in (
        RAW_DATA_DIR,
        PROCESSED_DATA_DIR,
        MODELS_DIR,
        REPORTS_DIR,
        FIGURES_DIR,
        NOTEBOOKS_DIR,
    ):
        directory.mkdir(parents=True, exist_ok=True)
