"""Explainable AI module using SHAP TreeExplainer on the final Optuna XGBoost pipeline."""

from __future__ import annotations

import json
import logging
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap

from src.config import DPI, FIGURES_DIR, SHAP_TOP_DRIVERS_PATH, ensure_directories
from src.preprocessing import get_clean_feature_names

logger = logging.getLogger(__name__)


def _compute_direction_and_stats(
    X_df: pd.DataFrame,
    shap_vals: np.ndarray,
    feature_idx: int,
    feature_name: str,
) -> dict[str, Any]:
    """Summarize mean |SHAP| and directional effect for a single feature."""
    vals = X_df.iloc[:, feature_idx].to_numpy(dtype=float)
    svals = shap_vals[:, feature_idx]
    mean_abs = float(np.mean(np.abs(svals)))

    if np.std(vals) > 1e-12 and np.std(svals) > 1e-12:
        corr = float(np.corrcoef(vals, svals)[0, 1])
    else:
        corr = 0.0

    direction = (
        "Higher values increase churn risk"
        if corr >= 0.05
        else ("Higher values decrease churn risk" if corr <= -0.05 else "Mixed / nonlinear impact")
    )

    return {
        "feature": feature_name,
        "mean_abs_shap": round(mean_abs, 5),
        "shap_value_correlation": round(corr, 4),
        "direction_of_impact": direction,
    }


def _select_case_indices(
    y_true: np.ndarray,
    y_prob: np.ndarray,
) -> tuple[int, int, int]:
    """Pick high-risk (p>0.80, y=1), low-risk (p<0.15, y=0), and borderline (closest to 0.50) rows."""
    high_candidates = np.where((y_prob > 0.80) & (y_true == 1))[0]
    if len(high_candidates) > 0:
        high_idx = int(high_candidates[np.argmax(y_prob[high_candidates])])
    else:
        tp_candidates = np.where(y_true == 1)[0]
        high_idx = int(tp_candidates[np.argmax(y_prob[tp_candidates])])

    low_candidates = np.where((y_prob < 0.15) & (y_true == 0))[0]
    if len(low_candidates) > 0:
        low_idx = int(low_candidates[np.argmin(y_prob[low_candidates])])
    else:
        tn_candidates = np.where(y_true == 0)[0]
        low_idx = int(tn_candidates[np.argmin(y_prob[tn_candidates])])

    borderline_idx = int(np.argmin(np.abs(y_prob - 0.50)))
    return high_idx, low_idx, borderline_idx


def run_shap_explainability(
    optuna_pipeline: Any,
    X_test: pd.DataFrame,
    y_test: pd.Series,
) -> dict[str, Any]:
    """Compute SHAP values on test data, save top 15 drivers JSON, and render all SHAP figures."""
    ensure_directories()

    # Transform test data through feature engineer + ColumnTransformer with clean names
    feature_eng = optuna_pipeline.named_steps["features"]
    preprocessor = optuna_pipeline.named_steps["preprocessor"]
    xgb_model = optuna_pipeline.named_steps["classifier"]

    X_test_eng = feature_eng.transform(X_test)
    X_test_proc = preprocessor.transform(X_test_eng)
    clean_names = get_clean_feature_names(preprocessor)
    X_test_df = pd.DataFrame(X_test_proc, columns=clean_names, index=X_test.index)

    logger.info("Computing SHAP values via TreeExplainer on %d test rows x %d features...", *X_test_df.shape)
    explainer = shap.TreeExplainer(xgb_model)
    shap_explanation = explainer(X_test_df)

    shap_values = shap_explanation.values
    if shap_values.ndim == 3:
        shap_values = shap_values[:, :, 1]
        base_values = shap_explanation.base_values
        if np.ndim(base_values) == 2:
            base_values = base_values[:, 1]
        shap_explanation = shap.Explanation(
            values=shap_values,
            base_values=base_values,
            data=X_test_df.to_numpy(),
            feature_names=clean_names,
        )

    # Rank global drivers by mean |SHAP|
    mean_abs_shap = np.mean(np.abs(shap_values), axis=0)
    ranked_indices = np.argsort(mean_abs_shap)[::-1]
    top_15_drivers = [
        _compute_direction_and_stats(X_test_df, shap_values, int(idx), clean_names[int(idx)])
        for idx in ranked_indices[:15]
    ]
    for rank, item in enumerate(top_15_drivers, start=1):
        item["rank"] = rank

    shap_report = {
        "n_test_samples": int(X_test_df.shape[0]),
        "n_features": int(X_test_df.shape[1]),
        "expected_value": float(np.mean(shap_explanation.base_values)),
        "top_15_drivers": top_15_drivers,
    }
    with SHAP_TOP_DRIVERS_PATH.open("w", encoding="utf-8") as f:
        json.dump(shap_report, f, indent=2)
    logger.info("Saved top 15 SHAP drivers to %s", SHAP_TOP_DRIVERS_PATH)

    # 1. Global Feature Importance (Bar)
    plt.figure(figsize=(10.5, 7.2))
    shap.plots.bar(shap_explanation, max_display=15, show=False)
    plt.title("Global SHAP Feature Importance (Top 15 Mean |SHAP|)", fontsize=13.5, fontweight="bold", pad=12)
    plt.tight_layout()
    bar_path = FIGURES_DIR / "shap_summary_bar.png"
    plt.savefig(bar_path, dpi=DPI, bbox_inches="tight")
    plt.close("all")
    logger.info("Saved %s", bar_path)

    # 2. Global Feature Impact (Beeswarm)
    plt.figure(figsize=(11.0, 7.6))
    shap.plots.beeswarm(shap_explanation, max_display=15, show=False)
    plt.title("Global SHAP Feature Impact Distribution (Beeswarm)", fontsize=13.5, fontweight="bold", pad=12)
    plt.tight_layout()
    bee_path = FIGURES_DIR / "shap_summary_beeswarm.png"
    plt.savefig(bee_path, dpi=DPI, bbox_inches="tight")
    plt.close("all")
    logger.info("Saved %s", bee_path)

    # 3. Top 3 SHAP Dependence Plots (3-panel figure with automatic interaction coloring)
    top3_names = [clean_names[int(i)] for i in ranked_indices[:3]]
    fig, axes = plt.subplots(1, 3, figsize=(18.5, 5.4))
    for ax, feat_name in zip(axes, top3_names):
        shap.dependence_plot(
            feat_name,
            shap_values,
            X_test_df,
            interaction_index="auto",
            ax=ax,
            show=False,
            dot_size=18,
            alpha=0.72,
        )
        ax.set_title(f"SHAP Dependence: {feat_name}", fontsize=11.5, fontweight="bold", pad=10)
    fig.suptitle(
        "SHAP Dependence & Feature Interaction Analysis (Top 3 Churn Drivers)",
        fontsize=14.5,
        fontweight="bold",
        y=1.03,
    )
    fig.tight_layout()
    dep_path = FIGURES_DIR / "shap_dependence_top3.png"
    fig.savefig(dep_path, dpi=DPI, bbox_inches="tight")
    plt.close("all")
    logger.info("Saved %s", dep_path)

    # 4. Individual Waterfall Explanations
    y_test_arr = y_test.to_numpy()
    y_prob = optuna_pipeline.predict_proba(X_test)[:, 1]
    high_idx, low_idx, border_idx = _select_case_indices(y_test_arr, y_prob)

    waterfall_specs = [
        (
            high_idx,
            FIGURES_DIR / "shap_waterfall_high_risk.png",
            f"High-Risk Churner (True={y_test_arr[high_idx]}, P(Churn)={y_prob[high_idx]:.3f})",
        ),
        (
            low_idx,
            FIGURES_DIR / "shap_waterfall_low_risk.png",
            f"Low-Risk Loyal Customer (True={y_test_arr[low_idx]}, P(Churn)={y_prob[low_idx]:.3f})",
        ),
        (
            border_idx,
            FIGURES_DIR / "shap_waterfall_borderline.png",
            f"Borderline Prediction (True={y_test_arr[border_idx]}, P(Churn)={y_prob[border_idx]:.3f})",
        ),
    ]

    case_summaries: dict[str, dict[str, Any]] = {}
    for row_idx, out_path, title in waterfall_specs:
        plt.figure(figsize=(10.5, 6.8))
        shap.plots.waterfall(shap_explanation[row_idx], max_display=12, show=False)
        plt.title(title, fontsize=12.5, fontweight="bold", pad=14)
        plt.tight_layout()
        plt.savefig(out_path, dpi=DPI, bbox_inches="tight")
        plt.close("all")
        logger.info("Saved %s", out_path)
        case_summaries[out_path.stem] = {
            "test_index": int(X_test.index[row_idx]),
            "true_label": int(y_test_arr[row_idx]),
            "predicted_prob": round(float(y_prob[row_idx]), 4),
        }

    shap_report["waterfall_cases"] = case_summaries
    with SHAP_TOP_DRIVERS_PATH.open("w", encoding="utf-8") as f:
        json.dump(shap_report, f, indent=2)

    return shap_report
