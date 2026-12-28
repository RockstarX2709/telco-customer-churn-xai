"""5-fold Stratified CV benchmarking, imbalance strategy comparison, and hyperparameter search."""

from __future__ import annotations

import logging
from typing import Any

import joblib
import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV, StratifiedKFold, cross_validate
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier

from src.config import (
    BASELINE_LR_PATH,
    BASELINE_RF_PATH,
    BASELINE_XGB_PATH,
    CV_FOLDS,
    RANDOM_STATE,
    ensure_directories,
)
from src.preprocessing import TelcoFeatureEngineer, build_preprocessor

logger = logging.getLogger(__name__)

SCORING = {
    "roc_auc": "roc_auc",
    "pr_auc": "average_precision",
    "precision": "precision",
    "recall": "recall",
    "f1": "f1",
}


def _summarize_cv_results(cv_res: dict[str, np.ndarray]) -> dict[str, dict[str, float]]:
    """Summarize cross_validate test scores into mean and std per metric."""
    summary: dict[str, dict[str, float]] = {}
    for metric in SCORING:
        vals = cv_res[f"test_{metric}"]
        summary[metric] = {
            "mean": round(float(np.mean(vals)), 4),
            "std": round(float(np.std(vals)), 4),
        }
    return summary


def compare_imbalance_strategies(
    X_train: pd.DataFrame,
    y_train: pd.Series,
) -> dict[str, Any]:
    """Compare class weighting vs. in-fold SMOTE across LR, RF, and XGBoost."""
    cv = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)
    neg_count = int((y_train == 0).sum())
    pos_count = int((y_train == 1).sum())
    scale_pos = neg_count / max(pos_count, 1)

    logger.info(
        "Running controlled 5-fold CV comparison: Class Weighting vs. SMOTE (train pos=%d, neg=%d, ratio=%.3f)",
        pos_count,
        neg_count,
        scale_pos,
    )

    class_weight_models = {
        "logistic_regression": Pipeline(
            steps=[
                ("features", TelcoFeatureEngineer()),
                ("preprocessor", build_preprocessor(scale_numeric=True)),
                (
                    "classifier",
                    LogisticRegression(
                        class_weight="balanced",
                        max_iter=2000,
                        random_state=RANDOM_STATE,
                    ),
                ),
            ]
        ),
        "random_forest": Pipeline(
            steps=[
                ("features", TelcoFeatureEngineer()),
                ("preprocessor", build_preprocessor(scale_numeric=False)),
                (
                    "classifier",
                    RandomForestClassifier(
                        n_estimators=300,
                        max_depth=10,
                        class_weight="balanced",
                        random_state=RANDOM_STATE,
                        n_jobs=-1,
                    ),
                ),
            ]
        ),
        "xgboost_baseline": Pipeline(
            steps=[
                ("features", TelcoFeatureEngineer()),
                ("preprocessor", build_preprocessor(scale_numeric=False)),
                (
                    "classifier",
                    XGBClassifier(
                        n_estimators=250,
                        max_depth=4,
                        learning_rate=0.05,
                        scale_pos_weight=scale_pos,
                        eval_metric="logloss",
                        tree_method="hist",
                        random_state=RANDOM_STATE,
                        n_jobs=-1,
                    ),
                ),
            ]
        ),
    }

    smote_models = {
        "logistic_regression": ImbPipeline(
            steps=[
                ("features", TelcoFeatureEngineer()),
                ("preprocessor", build_preprocessor(scale_numeric=True)),
                ("smote", SMOTE(random_state=RANDOM_STATE)),
                (
                    "classifier",
                    LogisticRegression(
                        max_iter=2000,
                        random_state=RANDOM_STATE,
                    ),
                ),
            ]
        ),
        "random_forest": ImbPipeline(
            steps=[
                ("features", TelcoFeatureEngineer()),
                ("preprocessor", build_preprocessor(scale_numeric=False)),
                ("smote", SMOTE(random_state=RANDOM_STATE)),
                (
                    "classifier",
                    RandomForestClassifier(
                        n_estimators=300,
                        max_depth=10,
                        random_state=RANDOM_STATE,
                        n_jobs=-1,
                    ),
                ),
            ]
        ),
        "xgboost_baseline": ImbPipeline(
            steps=[
                ("features", TelcoFeatureEngineer()),
                ("preprocessor", build_preprocessor(scale_numeric=False)),
                ("smote", SMOTE(random_state=RANDOM_STATE)),
                (
                    "classifier",
                    XGBClassifier(
                        n_estimators=250,
                        max_depth=4,
                        learning_rate=0.05,
                        eval_metric="logloss",
                        tree_method="hist",
                        random_state=RANDOM_STATE,
                        n_jobs=-1,
                    ),
                ),
            ]
        ),
    }

    cw_results: dict[str, Any] = {}
    smote_results: dict[str, Any] = {}

    for name, pipe in class_weight_models.items():
        if name == "xgboost_baseline":
            # Compute scale_pos_weight strictly inside each training fold
            fold_scores: dict[str, list[float]] = {f"test_{m}": [] for m in SCORING}
            from sklearn.metrics import (
                average_precision_score,
                f1_score,
                precision_score,
                recall_score,
                roc_auc_score,
            )

            for tr_idx, va_idx in cv.split(X_train, y_train):
                X_tr, X_va = X_train.iloc[tr_idx], X_train.iloc[va_idx]
                y_tr, y_va = y_train.iloc[tr_idx], y_train.iloc[va_idx]
                fold_spw = float((y_tr == 0).sum() / max((y_tr == 1).sum(), 1))
                fold_pipe = clone(pipe)
                fold_pipe.set_params(classifier__scale_pos_weight=fold_spw)
                fold_pipe.fit(X_tr, y_tr)
                y_prob = fold_pipe.predict_proba(X_va)[:, 1]
                y_pred = (y_prob >= 0.5).astype(int)
                fold_scores["test_roc_auc"].append(roc_auc_score(y_va, y_prob))
                fold_scores["test_pr_auc"].append(average_precision_score(y_va, y_prob))
                fold_scores["test_precision"].append(precision_score(y_va, y_pred, zero_division=0))
                fold_scores["test_recall"].append(recall_score(y_va, y_pred, zero_division=0))
                fold_scores["test_f1"].append(f1_score(y_va, y_pred, zero_division=0))
            cw_results[name] = _summarize_cv_results(
                {k: np.array(v) for k, v in fold_scores.items()}
            )
        else:
            res = cross_validate(pipe, X_train, y_train, cv=cv, scoring=SCORING, n_jobs=-1)
            cw_results[name] = _summarize_cv_results(res)

    for name, pipe in smote_models.items():
        res = cross_validate(pipe, X_train, y_train, cv=cv, scoring=SCORING, n_jobs=-1)
        smote_results[name] = _summarize_cv_results(res)

    avg_cw_pr = float(np.mean([cw_results[m]["pr_auc"]["mean"] for m in cw_results]))
    avg_smote_pr = float(np.mean([smote_results[m]["pr_auc"]["mean"] for m in smote_results]))
    avg_cw_roc = float(np.mean([cw_results[m]["roc_auc"]["mean"] for m in cw_results]))
    avg_smote_roc = float(np.mean([smote_results[m]["roc_auc"]["mean"] for m in smote_results]))

    selected_strategy = (
        "class_weighting"
        if (avg_cw_pr + avg_cw_roc) >= (avg_smote_pr + avg_smote_roc)
        else "smote"
    )

    logger.info(
        "Imbalance Strategy Comparison -> Class Weighting avg PR-AUC=%.4f, ROC-AUC=%.4f | "
        "SMOTE avg PR-AUC=%.4f, ROC-AUC=%.4f | Selected: %s",
        avg_cw_pr,
        avg_cw_roc,
        avg_smote_pr,
        avg_smote_roc,
        selected_strategy,
    )

    return {
        "class_weighting": cw_results,
        "smote": smote_results,
        "avg_class_weighting_pr_auc": round(avg_cw_pr, 4),
        "avg_smote_pr_auc": round(avg_smote_pr, 4),
        "avg_class_weighting_roc_auc": round(avg_cw_roc, 4),
        "avg_smote_roc_auc": round(avg_smote_roc, 4),
        "selected_strategy": selected_strategy,
    }


def _build_search_pipeline(
    estimator: Any,
    scale_numeric: bool,
    use_smote: bool,
) -> Pipeline | ImbPipeline:
    """Construct either standard Pipeline or ImbPipeline with SMOTE."""
    steps: list[tuple[str, Any]] = [
        ("features", TelcoFeatureEngineer()),
        ("preprocessor", build_preprocessor(scale_numeric=scale_numeric)),
    ]
    if use_smote:
        steps.append(("smote", SMOTE(random_state=RANDOM_STATE)))
        steps.append(("classifier", estimator))
        return ImbPipeline(steps=steps)
    steps.append(("classifier", estimator))
    return Pipeline(steps=steps)


def run_benchmarking(
    X_train: pd.DataFrame,
    y_train: pd.Series,
) -> dict[str, Any]:
    """Run imbalance comparison, hyperparameter search, 5-fold CV logging, and save models."""
    ensure_directories()
    cv = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)

    imbalance_comparison = compare_imbalance_strategies(X_train, y_train)
    use_smote = imbalance_comparison["selected_strategy"] == "smote"

    neg_count = int((y_train == 0).sum())
    pos_count = int((y_train == 1).sum())
    scale_pos_weight = float(neg_count / max(pos_count, 1))

    # 1. Logistic Regression (GridSearchCV)
    lr_est = LogisticRegression(
        class_weight=None if use_smote else "balanced",
        max_iter=3000,
        random_state=RANDOM_STATE,
    )
    lr_pipe = _build_search_pipeline(lr_est, scale_numeric=True, use_smote=use_smote)
    lr_grid = [
        {
            "classifier__alpha": [0.01, 0.05, 0.1, 0.5, 1.0, 5.0, 10.0, 50.0],
            "classifier__l1_ratio": [0.0],
            "classifier__solver": ["lbfgs"],
        },
        {
            "classifier__alpha": [0.05, 0.1, 0.5, 1.0, 5.0, 10.0, 50.0],
            "classifier__l1_ratio": [1.0],
            "classifier__solver": ["newton-cd"],
        },
    ]
    logger.info("Tuning Logistic Regression via GridSearchCV (scoring=average_precision)...")
    lr_search = GridSearchCV(
        estimator=lr_pipe,
        param_grid=lr_grid,
        scoring="average_precision",
        cv=cv,
        n_jobs=-1,
        refit=True,
    )
    lr_search.fit(X_train, y_train)
    best_lr = lr_search.best_estimator_
    lr_cv = _summarize_cv_results(
        cross_validate(best_lr, X_train, y_train, cv=cv, scoring=SCORING, n_jobs=-1)
    )
    joblib.dump(best_lr, BASELINE_LR_PATH)
    logger.info(
        "Best LR params=%s | CV ROC-AUC=%.4f+/-%.4f | PR-AUC=%.4f+/-%.4f | F1=%.4f+/-%.4f",
        lr_search.best_params_,
        lr_cv["roc_auc"]["mean"],
        lr_cv["roc_auc"]["std"],
        lr_cv["pr_auc"]["mean"],
        lr_cv["pr_auc"]["std"],
        lr_cv["f1"]["mean"],
        lr_cv["f1"]["std"],
    )

    # 2. Random Forest (RandomizedSearchCV)
    rf_est = RandomForestClassifier(
        class_weight=None if use_smote else "balanced",
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )
    rf_pipe = _build_search_pipeline(rf_est, scale_numeric=False, use_smote=use_smote)
    rf_param_dist = {
        "classifier__n_estimators": [200, 300, 500, 700],
        "classifier__max_depth": [6, 8, 10, 14, 18, None],
        "classifier__min_samples_split": [2, 5, 10, 15],
        "classifier__min_samples_leaf": [1, 2, 4, 8],
        "classifier__max_features": ["sqrt", "log2", 0.4, 0.6],
    }
    logger.info("Tuning Random Forest via RandomizedSearchCV (scoring=average_precision)...")
    rf_search = RandomizedSearchCV(
        estimator=rf_pipe,
        param_distributions=rf_param_dist,
        n_iter=24,
        scoring="average_precision",
        cv=cv,
        random_state=RANDOM_STATE,
        n_jobs=-1,
        refit=True,
    )
    rf_search.fit(X_train, y_train)
    best_rf = rf_search.best_estimator_
    rf_cv = _summarize_cv_results(
        cross_validate(best_rf, X_train, y_train, cv=cv, scoring=SCORING, n_jobs=-1)
    )
    joblib.dump(best_rf, BASELINE_RF_PATH)
    logger.info(
        "Best RF params=%s | CV ROC-AUC=%.4f+/-%.4f | PR-AUC=%.4f+/-%.4f | F1=%.4f+/-%.4f",
        rf_search.best_params_,
        rf_cv["roc_auc"]["mean"],
        rf_cv["roc_auc"]["std"],
        rf_cv["pr_auc"]["mean"],
        rf_cv["pr_auc"]["std"],
        rf_cv["f1"]["mean"],
        rf_cv["f1"]["std"],
    )

    # 3. Baseline XGBoost (RandomizedSearchCV)
    xgb_est = XGBClassifier(
        scale_pos_weight=1.0 if use_smote else scale_pos_weight,
        eval_metric="logloss",
        tree_method="hist",
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )
    xgb_pipe = _build_search_pipeline(xgb_est, scale_numeric=False, use_smote=use_smote)
    xgb_param_dist = {
        "classifier__n_estimators": [150, 250, 400, 600],
        "classifier__max_depth": [2, 3, 4, 5, 6],
        "classifier__learning_rate": [0.01, 0.03, 0.05, 0.08, 0.12],
        "classifier__subsample": [0.7, 0.8, 0.9, 1.0],
        "classifier__colsample_bytree": [0.6, 0.75, 0.9, 1.0],
    }
    logger.info("Tuning Baseline XGBoost via RandomizedSearchCV (scoring=average_precision)...")
    xgb_search = RandomizedSearchCV(
        estimator=xgb_pipe,
        param_distributions=xgb_param_dist,
        n_iter=24,
        scoring="average_precision",
        cv=cv,
        random_state=RANDOM_STATE,
        n_jobs=-1,
        refit=True,
    )
    xgb_search.fit(X_train, y_train)
    best_xgb = xgb_search.best_estimator_
    xgb_cv = _summarize_cv_results(
        cross_validate(best_xgb, X_train, y_train, cv=cv, scoring=SCORING, n_jobs=-1)
    )
    joblib.dump(best_xgb, BASELINE_XGB_PATH)
    logger.info(
        "Best Baseline XGB params=%s | CV ROC-AUC=%.4f+/-%.4f | PR-AUC=%.4f+/-%.4f | F1=%.4f+/-%.4f",
        xgb_search.best_params_,
        xgb_cv["roc_auc"]["mean"],
        xgb_cv["roc_auc"]["std"],
        xgb_cv["pr_auc"]["mean"],
        xgb_cv["pr_auc"]["std"],
        xgb_cv["f1"]["mean"],
        xgb_cv["f1"]["std"],
    )

    return {
        "imbalance_comparison": imbalance_comparison,
        "cv_models": {
            "Logistic Regression": {
                "best_params": {k: str(v) for k, v in lr_search.best_params_.items()},
                "cv_metrics": lr_cv,
            },
            "Random Forest": {
                "best_params": {k: str(v) for k, v in rf_search.best_params_.items()},
                "cv_metrics": rf_cv,
            },
            "XGBoost (Baseline)": {
                "best_params": {k: str(v) for k, v in xgb_search.best_params_.items()},
                "cv_metrics": xgb_cv,
            },
        },
        "fitted_pipelines": {
            "Logistic Regression": best_lr,
            "Random Forest": best_rf,
            "XGBoost (Baseline)": best_xgb,
        },
    }
