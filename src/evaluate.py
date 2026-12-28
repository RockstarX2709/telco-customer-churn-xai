"""Holdout test-set evaluation, metrics persistence, and diagnostic curve plots."""

from __future__ import annotations

import json
import logging
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)

from src.config import DPI, FIGURES_DIR, METRICS_SUMMARY_PATH, ensure_directories

logger = logging.getLogger(__name__)
sns.set_theme(style="whitegrid", context="notebook", font_scale=1.05)


def compute_classification_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float = 0.50,
) -> dict[str, float]:
    """Compute ROC-AUC, PR-AUC, Precision, Recall, F1, and Specificity."""
    y_pred = (y_prob >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    specificity = float(tn / max(tn + fp, 1))

    return {
        "threshold": round(float(threshold), 4),
        "roc_auc": round(float(roc_auc_score(y_true, y_prob)), 4),
        "pr_auc": round(float(average_precision_score(y_true, y_prob)), 4),
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        "f1": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
        "specificity": round(specificity, 4),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
    }


def evaluate_models(
    fitted_pipelines: dict[str, Any],
    optuna_pipeline: Any,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    benchmark_summary: dict[str, Any],
    optuna_summary: dict[str, Any],
    dataset_stats: dict[str, Any],
) -> dict[str, Any]:
    """Evaluate all baseline and Optuna models on the untouched 20% holdout test set."""
    ensure_directories()
    y_test_arr = y_test.to_numpy()
    tuned_threshold = float(optuna_summary["threshold_tuning"]["optimal_threshold"])

    model_probs: dict[str, np.ndarray] = {}
    test_metrics: dict[str, dict[str, float]] = {}

    for name, pipe in fitted_pipelines.items():
        probs = pipe.predict_proba(X_test)[:, 1]
        model_probs[name] = probs
        test_metrics[name] = compute_classification_metrics(y_test_arr, probs, threshold=0.50)

    optuna_probs = optuna_pipeline.predict_proba(X_test)[:, 1]
    model_probs["XGBoost (Optuna)"] = optuna_probs
    test_metrics["XGBoost (Optuna, thr=0.50)"] = compute_classification_metrics(
        y_test_arr, optuna_probs, threshold=0.50
    )
    test_metrics[f"XGBoost (Optuna, thr={tuned_threshold:.2f})"] = compute_classification_metrics(
        y_test_arr, optuna_probs, threshold=tuned_threshold
    )

    logger.info("=== Holdout Test-Set Evaluation (n=%d) ===", len(y_test_arr))
    for model_name, m in test_metrics.items():
        logger.info(
            "%-34s | ROC-AUC=%.4f | PR-AUC=%.4f | Prec=%.4f | Rec=%.4f | F1=%.4f | Spec=%.4f",
            model_name,
            m["roc_auc"],
            m["pr_auc"],
            m["precision"],
            m["recall"],
            m["f1"],
            m["specificity"],
        )

    _plot_roc_curves(y_test_arr, model_probs)
    _plot_pr_curves(y_test_arr, model_probs)
    _plot_confusion_matrices(y_test_arr, optuna_probs, tuned_threshold)
    _plot_model_comparison(test_metrics)

    # Assemble complete metrics_summary.json
    cv_models = dict(benchmark_summary["cv_models"])
    cv_models["XGBoost (Optuna)"] = {
        "best_params": {k: (round(v, 6) if isinstance(v, float) else v) for k, v in optuna_summary["best_params"].items()},
        "best_trial_number": optuna_summary["best_trial_number"],
        "n_trials": optuna_summary["n_trials"],
        "cv_metrics": optuna_summary["cv_metrics"],
    }

    full_summary = {
        "dataset_stats": dataset_stats,
        "imbalance_strategy_comparison": benchmark_summary["imbalance_comparison"],
        "cv_results": cv_models,
        "oof_threshold_tuning": optuna_summary["threshold_tuning"],
        "test_results": test_metrics,
    }

    with METRICS_SUMMARY_PATH.open("w", encoding="utf-8") as f:
        json.dump(full_summary, f, indent=2)
    logger.info("Saved complete metrics summary to %s", METRICS_SUMMARY_PATH)

    return full_summary


def _plot_roc_curves(y_true: np.ndarray, model_probs: dict[str, np.ndarray]) -> None:
    """Plot overlaid ROC curves with AUC scores in legend."""
    palette = ["#4C72B0", "#55A868", "#DD8452", "#C44E52"]
    fig, ax = plt.subplots(figsize=(8.2, 6.4))

    for (name, probs), color in zip(model_probs.items(), palette):
        fpr, tpr, _ = roc_curve(y_true, probs)
        auc_val = roc_auc_score(y_true, probs)
        lw = 2.6 if "Optuna" in name else 1.9
        ax.plot(fpr, tpr, color=color, linewidth=lw, label=f"{name} (AUC = {auc_val:.4f})")

    ax.plot([0, 1], [0, 1], linestyle="--", color="#6B7280", linewidth=1.3, label="Random Chance (AUC = 0.5000)")
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.02)
    ax.set_xlabel("False Positive Rate (1 - Specificity)", fontsize=11, fontweight="bold")
    ax.set_ylabel("True Positive Rate (Recall)", fontsize=11, fontweight="bold")
    ax.set_title("Holdout Test ROC Curves Across Models", fontsize=13.5, fontweight="bold", pad=12)
    ax.legend(loc="lower right", frameon=True, fontsize=10)
    sns.despine(ax=ax, top=True, right=True)
    fig.tight_layout()

    out_path = FIGURES_DIR / "eval_roc_curves.png"
    fig.savefig(out_path, dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    logger.info("Saved %s", out_path)


def _plot_pr_curves(y_true: np.ndarray, model_probs: dict[str, np.ndarray]) -> None:
    """Plot overlaid Precision-Recall curves with PR-AUC and baseline prevalence line."""
    palette = ["#4C72B0", "#55A868", "#DD8452", "#C44E52"]
    prevalence = float(np.mean(y_true))
    fig, ax = plt.subplots(figsize=(8.2, 6.4))

    for (name, probs), color in zip(model_probs.items(), palette):
        precision, recall, _ = precision_recall_curve(y_true, probs)
        pr_auc = average_precision_score(y_true, probs)
        lw = 2.6 if "Optuna" in name else 1.9
        ax.plot(recall, precision, color=color, linewidth=lw, label=f"{name} (PR-AUC = {pr_auc:.4f})")

    ax.axhline(
        prevalence,
        linestyle="--",
        color="#6B7280",
        linewidth=1.3,
        label=f"Baseline Prevalence ({prevalence:.4f})",
    )
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.02)
    ax.set_xlabel("Recall (Sensitivity)", fontsize=11, fontweight="bold")
    ax.set_ylabel("Precision", fontsize=11, fontweight="bold")
    ax.set_title("Holdout Test Precision-Recall Curves Across Models", fontsize=13.5, fontweight="bold", pad=12)
    ax.legend(loc="upper right", frameon=True, fontsize=9.8)
    sns.despine(ax=ax, top=True, right=True)
    fig.tight_layout()

    out_path = FIGURES_DIR / "eval_pr_curves.png"
    fig.savefig(out_path, dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    logger.info("Saved %s", out_path)


def _plot_confusion_matrices(
    y_true: np.ndarray,
    optuna_probs: np.ndarray,
    tuned_threshold: float,
) -> None:
    """Plot side-by-side confusion matrices for default (0.50) vs OOF-tuned threshold."""
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 5.2))
    configs = [
        (0.50, "Default Threshold (0.50)"),
        (tuned_threshold, f"OOF-Tuned Threshold ({tuned_threshold:.2f})"),
    ]
    labels = ["Retained (0)", "Churned (1)"]

    for ax, (thr, title) in zip(axes, configs):
        preds = (optuna_probs >= thr).astype(int)
        cm = confusion_matrix(y_true, preds, labels=[0, 1])
        cm_pct = cm / cm.sum() * 100.0
        annot = np.array(
            [
                [f"{cm[i, j]:,}\n({cm_pct[i, j]:.1f}%)" for j in range(2)]
                for i in range(2)
            ]
        )
        sns.heatmap(
            cm,
            annot=annot,
            fmt="",
            cmap="Blues",
            cbar=False,
            xticklabels=labels,
            yticklabels=labels,
            linewidths=0.8,
            linecolor="#FFFFFF",
            annot_kws={"size": 12, "weight": "bold"},
            ax=ax,
        )
        ax.set_xlabel("Predicted Label", fontsize=11, fontweight="bold")
        ax.set_ylabel("True Label", fontsize=11, fontweight="bold")
        f1 = f1_score(y_true, preds, zero_division=0)
        rec = recall_score(y_true, preds, zero_division=0)
        prec = precision_score(y_true, preds, zero_division=0)
        ax.set_title(
            f"{title}\nPrec={prec:.3f} | Rec={rec:.3f} | F1={f1:.3f}",
            fontsize=11.5,
            fontweight="bold",
            pad=10,
        )

    fig.suptitle(
        "Optuna-Tuned XGBoost Holdout Confusion Matrices",
        fontsize=14,
        fontweight="bold",
        y=1.02,
    )
    fig.tight_layout()

    out_path = FIGURES_DIR / "eval_confusion_matrix_xgb.png"
    fig.savefig(out_path, dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    logger.info("Saved %s", out_path)


def _plot_model_comparison(test_metrics: dict[str, dict[str, float]]) -> None:
    """Plot grouped bar chart comparing ROC-AUC, PR-AUC, Precision, Recall, and F1."""
    metrics_keys = ["roc_auc", "pr_auc", "precision", "recall", "f1"]
    metric_labels = ["ROC-AUC", "PR-AUC", "Precision", "Recall", "F1-Score"]

    rows = []
    for model_name, vals in test_metrics.items():
        for mk, ml in zip(metrics_keys, metric_labels):
            rows.append({"Model": model_name, "Metric": ml, "Score": vals[mk]})
    df_plot = pd.DataFrame(rows)

    fig, ax = plt.subplots(figsize=(13.0, 6.2))
    sns.barplot(
        data=df_plot,
        x="Metric",
        y="Score",
        hue="Model",
        palette="Set2",
        edgecolor="#222222",
        linewidth=0.6,
        ax=ax,
    )
    for container in ax.containers:
        ax.bar_label(container, fmt="%.2f", fontsize=8.0, padding=2, rotation=45)

    ax.set_ylim(0.0, 1.05)
    ax.set_xlabel("Evaluation Metric", fontsize=11, fontweight="bold")
    ax.set_ylabel("Holdout Test Score", fontsize=11, fontweight="bold")
    ax.set_title(
        "Holdout Test Performance Comparison Across All Models",
        fontsize=13.5,
        fontweight="bold",
        pad=14,
    )
    ax.legend(
        title="Model",
        bbox_to_anchor=(0.5, -0.15),
        loc="upper center",
        ncol=3,
        frameon=True,
        fontsize=9.5,
    )
    sns.despine(ax=ax, top=True, right=True)
    fig.tight_layout()

    out_path = FIGURES_DIR / "eval_model_comparison.png"
    fig.savefig(out_path, dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    logger.info("Saved %s", out_path)
