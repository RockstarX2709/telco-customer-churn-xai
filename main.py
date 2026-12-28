"""End-to-end CLI orchestrator for Customer Churn Prediction using XGBoost and Explainable AI."""

from __future__ import annotations

import logging
import sys
import time
from pathlib import Path

# Ensure project root is on sys.path when executed directly
PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import ensure_directories
from src.data_loader import load_raw_data
from src.eda import run_eda
from src.evaluate import evaluate_models
from src.explainability import run_shap_explainability
from src.optimize_xgb import optimize_xgboost
from src.preprocessing import clean_raw_dataframe, split_and_save_data
from src.train_benchmark import run_benchmarking


def configure_logging() -> None:
    """Configure structured console logging."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )


def main() -> None:
    """Execute the full end-to-end ML pipeline."""
    configure_logging()
    logger = logging.getLogger("main")
    start_time = time.perf_counter()

    logger.info("============================================================")
    logger.info("Starting Telco Customer Churn Prediction & XAI Pipeline")
    logger.info("============================================================")

    ensure_directories()

    # Step 1: Data Acquisition & Validation
    logger.info("[Step 1/7] Loading and validating raw Telco Churn dataset...")
    raw_df = load_raw_data(auto_download=True)

    # Step 2: Data Cleaning & Exploratory Data Analysis
    logger.info("[Step 2/7] Cleaning raw dataset and generating EDA visualizations...")
    cleaned_df, clean_stats = clean_raw_dataframe(raw_df)
    eda_stats = run_eda(cleaned_df)
    dataset_stats = {**clean_stats, **eda_stats}

    # Step 3: Stratified 80/20 Train/Test Split (strictly before fitting transformers)
    logger.info("[Step 3/7] Performing stratified 80/20 train/test split...")
    X_train, X_test, y_train, y_test = split_and_save_data(cleaned_df)

    # Step 4: 5-Fold CV Benchmarking & Imbalance Strategy Comparison
    logger.info("[Step 4/7] Benchmarking LR, RF, and XGBoost (Class Weighting vs. SMOTE)...")
    benchmark_summary = run_benchmarking(X_train, y_train)

    # Step 5: Optuna Hyperparameter Optimization & OOF Threshold Tuning
    logger.info("[Step 5/7] Running Optuna XGBoost optimization and OOF threshold tuning...")
    optuna_summary = optimize_xgboost(X_train, y_train)

    # Step 6: Holdout Test-Set Evaluation & Diagnostic Curves
    logger.info("[Step 6/7] Evaluating all models on untouched 20%% holdout test set...")
    evaluate_models(
        fitted_pipelines=benchmark_summary["fitted_pipelines"],
        optuna_pipeline=optuna_summary["final_pipeline"],
        X_test=X_test,
        y_test=y_test,
        benchmark_summary=benchmark_summary,
        optuna_summary=optuna_summary,
        dataset_stats=dataset_stats,
    )

    # Step 7: Explainable AI (SHAP TreeExplainer)
    logger.info("[Step 7/7] Generating SHAP global, dependence, and waterfall explanations...")
    run_shap_explainability(
        optuna_pipeline=optuna_summary["final_pipeline"],
        X_test=X_test,
        y_test=y_test,
    )

    elapsed = time.perf_counter() - start_time
    logger.info("============================================================")
    logger.info("Pipeline completed successfully in %.2f seconds.", elapsed)
    logger.info("============================================================")


if __name__ == "__main__":
    main()
