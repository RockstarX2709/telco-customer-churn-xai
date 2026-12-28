"""Optuna hyperparameter optimization for XGBoost and OOF decision threshold tuning."""

from __future__ import annotations

import logging
from typing import Any

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import optuna
import pandas as pd
import seaborn as sns
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier

from src.config import (
    CV_FOLDS,
    DPI,
    FIGURES_DIR,
    OPTUNA_N_TRIALS,
    OPTUNA_STUDY_PATH,
    RANDOM_STATE,
    XGB_OPTUNA_PATH,
    ensure_directories,
)
from src.preprocessing import (
    TelcoFeatureEngineer,
    build_preprocessor,
    get_clean_feature_names,
    save_feature_names,
)

logger = logging.getLogger(__name__)
optuna.logging.set_verbosity(optuna.logging.WARNING)


def _build_xgb_pipeline(params: dict[str, Any]) -> Pipeline:
    """Create full leakage-free sklearn Pipeline for XGBoost with unscaled numeric features."""
    return Pipeline(
        steps=[
            ("features", TelcoFeatureEngineer()),
            ("preprocessor", build_preprocessor(scale_numeric=False)),
            (
                "classifier",
                XGBClassifier(
                    **params,
                    eval_metric="logloss",
                    tree_method="hist",
                    random_state=RANDOM_STATE,
                    n_jobs=-1,
                ),
            ),
        ]
    )


def optimize_xgboost(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    n_trials: int = OPTUNA_N_TRIALS,
) -> dict[str, Any]:
    """Run Optuna study, tune OOF threshold, plot Optuna diagnostics, and refit final pipeline."""
    ensure_directories()
    cv = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)

    # Precompute fold-specific transformed arrays inside each CV fold cleanly without leakage
    # so Optuna trials run rapidly while strictly fitting preprocessors per fold.
    fold_cache: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []
    fe = TelcoFeatureEngineer()
    for tr_idx, va_idx in cv.split(X_train, y_train):
        X_tr_raw = fe.fit_transform(X_train.iloc[tr_idx])
        X_va_raw = fe.transform(X_train.iloc[va_idx])
        prep = build_preprocessor(scale_numeric=False)
        X_tr_proc = prep.fit_transform(X_tr_raw)
        X_va_proc = prep.transform(X_va_raw)
        y_tr = y_train.iloc[tr_idx].to_numpy()
        y_va = y_train.iloc[va_idx].to_numpy()
        fold_cache.append((X_tr_proc, y_tr, X_va_proc, y_va))

    def objective(trial: optuna.Trial) -> float:
        params = {
            "n_estimators": trial.suggest_int("n_estimators", 100, 1000),
            "max_depth": trial.suggest_int("max_depth", 2, 8),
            "learning_rate": trial.suggest_float("learning_rate", 0.005, 0.2, log=True),
            "subsample": trial.suggest_float("subsample", 0.6, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.5, 1.0),
            "min_child_weight": trial.suggest_int("min_child_weight", 1, 15),
            "gamma": trial.suggest_float("gamma", 0.0, 5.0),
            "reg_alpha": trial.suggest_float("reg_alpha", 1e-8, 10.0, log=True),
            "reg_lambda": trial.suggest_float("reg_lambda", 1e-8, 10.0, log=True),
            "scale_pos_weight": trial.suggest_float("scale_pos_weight", 1.0, 4.0),
        }

        roc_scores: list[float] = []
        pr_scores: list[float] = []

        for X_tr_proc, y_tr, X_va_proc, y_va in fold_cache:
            model = XGBClassifier(
                **params,
                eval_metric="logloss",
                tree_method="hist",
                random_state=RANDOM_STATE,
                n_jobs=-1,
            )
            model.fit(X_tr_proc, y_tr)
            y_prob = model.predict_proba(X_va_proc)[:, 1]
            roc_scores.append(roc_auc_score(y_va, y_prob))
            pr_scores.append(average_precision_score(y_va, y_prob))

        mean_roc = float(np.mean(roc_scores))
        mean_pr = float(np.mean(pr_scores))
        trial.set_user_attr("mean_pr_auc", mean_pr)
        trial.set_user_attr("std_roc_auc", float(np.std(roc_scores)))
        trial.set_user_attr("std_pr_auc", float(np.std(pr_scores)))
        return mean_roc

    logger.info("Starting Optuna study (%d trials, TPESampler seed=%d)...", n_trials, RANDOM_STATE)
    study = optuna.create_study(
        direction="maximize",
        sampler=optuna.samplers.TPESampler(seed=RANDOM_STATE),
        study_name="xgb_telco_churn_optimization",
    )
    study.optimize(objective, n_trials=n_trials, show_progress_bar=False)

    best_params = study.best_params
    best_trial = study.best_trial
    logger.info(
        "Optuna complete | Best Trial #%d: CV ROC-AUC=%.4f (+/-%.4f) | CV PR-AUC=%.4f (+/-%.4f)",
        best_trial.number,
        best_trial.value,
        best_trial.user_attrs["std_roc_auc"],
        best_trial.user_attrs["mean_pr_auc"],
        best_trial.user_attrs["std_pr_auc"],
    )
    logger.info("Best Optuna XGBoost hyperparameters: %s", best_params)

    joblib.dump(study, OPTUNA_STUDY_PATH)
    _plot_optuna_diagnostics(study)

    # Compute Out-Of-Fold (OOF) predicted probabilities strictly on training set
    oof_probs = np.zeros(len(y_train), dtype=np.float64)
    cv_roc_list: list[float] = []
    cv_pr_list: list[float] = []
    cv_prec_list: list[float] = []
    cv_rec_list: list[float] = []
    cv_f1_list: list[float] = []

    for tr_idx, va_idx in cv.split(X_train, y_train):
        X_tr, X_va = X_train.iloc[tr_idx], X_train.iloc[va_idx]
        y_tr, y_va = y_train.iloc[tr_idx], y_train.iloc[va_idx]
        fold_pipe = _build_xgb_pipeline(best_params)
        fold_pipe.fit(X_tr, y_tr)
        probs = fold_pipe.predict_proba(X_va)[:, 1]
        oof_probs[va_idx] = probs
        preds_05 = (probs >= 0.50).astype(int)

        cv_roc_list.append(roc_auc_score(y_va, probs))
        cv_pr_list.append(average_precision_score(y_va, probs))
        cv_prec_list.append(precision_score(y_va, preds_05, zero_division=0))
        cv_rec_list.append(recall_score(y_va, preds_05, zero_division=0))
        cv_f1_list.append(f1_score(y_va, preds_05, zero_division=0))

    threshold_info = _tune_oof_threshold(y_train.to_numpy(), oof_probs)

    # Refit final pipeline on full 80% training set
    final_pipeline = _build_xgb_pipeline(best_params)
    final_pipeline.fit(X_train, y_train)
    joblib.dump(final_pipeline, XGB_OPTUNA_PATH)
    logger.info("Saved final Optuna XGBoost pipeline to %s", XGB_OPTUNA_PATH)

    # Persist clean transformed feature names
    clean_names = get_clean_feature_names(final_pipeline.named_steps["preprocessor"])
    save_feature_names(clean_names)

    return {
        "study": study,
        "final_pipeline": final_pipeline,
        "best_params": best_params,
        "best_trial_number": int(best_trial.number),
        "n_trials": int(len(study.trials)),
        "cv_metrics": {
            "roc_auc": {"mean": round(float(np.mean(cv_roc_list)), 4), "std": round(float(np.std(cv_roc_list)), 4)},
            "pr_auc": {"mean": round(float(np.mean(cv_pr_list)), 4), "std": round(float(np.std(cv_pr_list)), 4)},
            "precision": {"mean": round(float(np.mean(cv_prec_list)), 4), "std": round(float(np.std(cv_prec_list)), 4)},
            "recall": {"mean": round(float(np.mean(cv_rec_list)), 4), "std": round(float(np.std(cv_rec_list)), 4)},
            "f1": {"mean": round(float(np.mean(cv_f1_list)), 4), "std": round(float(np.std(cv_f1_list)), 4)},
        },
        "threshold_tuning": threshold_info,
    }


def _tune_oof_threshold(y_true: np.ndarray, oof_probs: np.ndarray) -> dict[str, Any]:
    """Tune classification threshold on OOF predictions to maximize F1 and inspect recall trade-offs."""
    thresholds = np.linspace(0.15, 0.85, 141)
    records = []
    for thr in thresholds:
        preds = (oof_probs >= thr).astype(int)
        records.append(
            {
                "threshold": float(thr),
                "precision": float(precision_score(y_true, preds, zero_division=0)),
                "recall": float(recall_score(y_true, preds, zero_division=0)),
                "f1": float(f1_score(y_true, preds, zero_division=0)),
            }
        )

    df_thr = pd.DataFrame(records)
    best_row = df_thr.loc[df_thr["f1"].idxmax()]
    optimal_threshold = round(float(best_row["threshold"]), 4)

    # Check high-recall operating point (>= 80% recall with highest F1)
    high_recall_df = df_thr[df_thr["recall"] >= 0.80]
    if not high_recall_df.empty:
        hr_row = high_recall_df.loc[high_recall_df["f1"].idxmax()]
        high_recall_point = {
            "threshold": round(float(hr_row["threshold"]), 4),
            "precision": round(float(hr_row["precision"]), 4),
            "recall": round(float(hr_row["recall"]), 4),
            "f1": round(float(hr_row["f1"]), 4),
        }
    else:
        high_recall_point = None

    logger.info(
        "OOF Threshold Tuning -> Best F1 threshold=%.4f (OOF F1=%.4f, Precision=%.4f, Recall=%.4f)",
        optimal_threshold,
        float(best_row["f1"]),
        float(best_row["precision"]),
        float(best_row["recall"]),
    )

    return {
        "optimal_threshold": optimal_threshold,
        "oof_f1_at_optimal": round(float(best_row["f1"]), 4),
        "oof_precision_at_optimal": round(float(best_row["precision"]), 4),
        "oof_recall_at_optimal": round(float(best_row["recall"]), 4),
        "high_recall_80pct_candidate": high_recall_point,
    }


def _plot_optuna_diagnostics(study: optuna.Study) -> None:
    """Save publication-grade Optuna optimization history and hyperparameter importance charts."""
    sns.set_theme(style="whitegrid", context="notebook", font_scale=1.05)

    # 1. Optimization History
    trials_df = study.trials_dataframe()
    completed = trials_df[trials_df["state"] == "COMPLETE"].sort_values("number")
    best_so_far = completed["value"].cummax()

    fig, ax = plt.subplots(figsize=(9.0, 5.2))
    ax.scatter(
        completed["number"],
        completed["value"],
        color="#2B5B84",
        alpha=0.55,
        s=42,
        label="Trial 5-Fold CV ROC-AUC",
    )
    ax.plot(
        completed["number"],
        best_so_far,
        color="#D95F52",
        linewidth=2.3,
        label=f"Best Value So Far ({best_so_far.iloc[-1]:.4f})",
    )
    ax.set_xlabel("Optuna Trial Number", fontsize=11, fontweight="bold")
    ax.set_ylabel("5-Fold CV ROC-AUC", fontsize=11, fontweight="bold")
    ax.set_title(
        f"Optuna Hyperparameter Optimization History ({len(completed)} Trials)",
        fontsize=13,
        fontweight="bold",
        pad=12,
    )
    ax.legend(frameon=True, loc="lower right")
    sns.despine(ax=ax, top=True, right=True)
    fig.tight_layout()
    hist_path = FIGURES_DIR / "optuna_optimization_history.png"
    fig.savefig(hist_path, dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    logger.info("Saved %s", hist_path)

    # 2. Parameter Importances
    importances = optuna.importance.get_param_importances(study)
    names = list(importances.keys())
    vals = list(importances.values())

    fig, ax = plt.subplots(figsize=(9.0, 5.5))
    y_pos = np.arange(len(names))
    bars = ax.barh(y_pos, vals, color="#2B5B84", alpha=0.88, edgecolor="#1F2933", linewidth=0.7)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(names, fontsize=10.5)
    ax.invert_yaxis()
    ax.set_xlim(0, max(vals) * 1.18)
    ax.set_xlabel("Hyperparameter Importance (fANOVA)", fontsize=11, fontweight="bold")
    ax.set_title("Optuna Hyperparameter Importance for XGBoost", fontsize=13, fontweight="bold", pad=12)
    for bar, v in zip(bars, vals):
        ax.text(
            v + max(vals) * 0.015,
            bar.get_y() + bar.get_height() / 2.0,
            f"{v:.3f}",
            va="center",
            ha="left",
            fontsize=9.5,
            color="#1F2933",
        )
    sns.despine(ax=ax, top=True, right=True)
    fig.tight_layout()
    imp_path = FIGURES_DIR / "optuna_param_importances.png"
    fig.savefig(imp_path, dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    logger.info("Saved %s", imp_path)
