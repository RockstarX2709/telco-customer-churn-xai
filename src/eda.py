"""Exploratory Data Analysis summary statistics and publication-grade visualizations."""

from __future__ import annotations

import logging

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from src.config import DPI, FIGURES_DIR, TARGET_COL, ensure_directories

logger = logging.getLogger(__name__)

# Cohesive palette: slate navy for retained (0), coral red for churned (1)
PALETTE = {0: "#2B5B84", 1: "#D95F52"}
sns.set_theme(style="whitegrid", context="notebook", font_scale=1.05)


def run_eda(cleaned_df: pd.DataFrame) -> dict[str, object]:
    """Log dataset statistics and generate 3 publication-grade EDA charts."""
    ensure_directories()

    n_rows, n_cols = cleaned_df.shape
    churn_counts = cleaned_df[TARGET_COL].value_counts().sort_index()
    churn_pct = cleaned_df[TARGET_COL].value_counts(normalize=True).sort_index() * 100.0

    logger.info("=== Exploratory Data Analysis Summary ===")
    logger.info("Cleaned dataset shape: %d rows x %d columns", n_rows, n_cols)
    logger.info(
        "Class balance -> No Churn (0): %d (%.2f%%) | Churn (1): %d (%.2f%%)",
        int(churn_counts.get(0, 0)),
        float(churn_pct.get(0, 0.0)),
        int(churn_counts.get(1, 0)),
        float(churn_pct.get(1, 0.0)),
    )
    logger.info(
        "Numeric summary (mean +/- std): tenure=%.2f+/-%.2f, MonthlyCharges=%.2f+/-%.2f, TotalCharges=%.2f+/-%.2f",
        float(cleaned_df["tenure"].mean()),
        float(cleaned_df["tenure"].std()),
        float(cleaned_df["MonthlyCharges"].mean()),
        float(cleaned_df["MonthlyCharges"].std()),
        float(cleaned_df["TotalCharges"].mean(skipna=True)),
        float(cleaned_df["TotalCharges"].std(skipna=True)),
    )

    _plot_churn_distribution(cleaned_df, churn_counts, churn_pct)
    _plot_churn_by_contract_and_tenure(cleaned_df)
    _plot_numeric_distributions_and_corr(cleaned_df)

    return {
        "n_rows": int(n_rows),
        "n_cols": int(n_cols),
        "retained_count": int(churn_counts.get(0, 0)),
        "churn_count": int(churn_counts.get(1, 0)),
        "churn_rate_pct": round(float(churn_pct.get(1, 0.0)), 2),
        "median_tenure_retained": float(cleaned_df.loc[cleaned_df[TARGET_COL] == 0, "tenure"].median()),
        "median_tenure_churned": float(cleaned_df.loc[cleaned_df[TARGET_COL] == 1, "tenure"].median()),
        "median_monthly_retained": float(cleaned_df.loc[cleaned_df[TARGET_COL] == 0, "MonthlyCharges"].median()),
        "median_monthly_churned": float(cleaned_df.loc[cleaned_df[TARGET_COL] == 1, "MonthlyCharges"].median()),
    }


def _plot_churn_distribution(
    df: pd.DataFrame, churn_counts: pd.Series, churn_pct: pd.Series
) -> None:
    """Plot class balance bar chart with counts and percentages."""
    fig, ax = plt.subplots(figsize=(7.5, 5.2))
    labels = ["Retained (No)", "Churned (Yes)"]
    counts = [int(churn_counts.get(0, 0)), int(churn_counts.get(1, 0))]
    pcts = [float(churn_pct.get(0, 0.0)), float(churn_pct.get(1, 0.0))]
    colors = [PALETTE[0], PALETTE[1]]

    bars = ax.bar(labels, counts, color=colors, width=0.52, edgecolor="#222222", linewidth=0.8)
    for bar, count, pct in zip(bars, counts, pcts):
        ax.text(
            bar.get_x() + bar.get_width() / 2.0,
            bar.get_height() + max(counts) * 0.02,
            f"{count:,}\n({pct:.2f}%)",
            ha="center",
            va="bottom",
            fontsize=11,
            fontweight="bold",
            color="#1F2933",
        )

    ax.set_ylim(0, max(counts) * 1.18)
    ax.set_ylabel("Number of Customers", fontsize=11, fontweight="bold")
    ax.set_title(
        f"Customer Churn Class Distribution (N = {len(df):,})",
        fontsize=13,
        fontweight="bold",
        pad=14,
    )
    sns.despine(ax=ax, top=True, right=True)
    fig.tight_layout()

    out_path = FIGURES_DIR / "eda_churn_distribution.png"
    fig.savefig(out_path, dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    logger.info("Saved %s", out_path)


def _plot_churn_by_contract_and_tenure(df: pd.DataFrame) -> None:
    """Plot 2x2 multi-panel chart of churn rates across Contract, InternetService, PaymentMethod, and tenure."""
    fig, axes = plt.subplots(2, 2, figsize=(14.5, 10.5))

    categorical_panels = [
        ("Contract", "Churn Rate by Contract Type", axes[0, 0]),
        ("InternetService", "Churn Rate by Internet Service", axes[0, 1]),
        ("PaymentMethod", "Churn Rate by Payment Method", axes[1, 0]),
    ]

    for col, title, ax in categorical_panels:
        rates = (
            df.groupby(col, observed=True)[TARGET_COL]
            .agg(["mean", "count"])
            .sort_values("mean", ascending=False)
        )
        y_pos = np.arange(len(rates))
        vals = rates["mean"].values * 100.0
        bars = ax.barh(y_pos, vals, color="#D95F52", alpha=0.88, edgecolor="#222222", linewidth=0.7)
        ax.set_yticks(y_pos)
        ax.set_yticklabels(rates.index, fontsize=10)
        ax.invert_yaxis()
        ax.set_xlim(0, max(vals.max() * 1.24, 55))
        ax.set_xlabel("Churn Rate (%)", fontsize=10, fontweight="bold")
        ax.set_title(title, fontsize=12, fontweight="bold", pad=10)
        ax.axvline(df[TARGET_COL].mean() * 100.0, color="#2B5B84", linestyle="--", linewidth=1.3, label="Overall Mean")

        for bar, val, cnt in zip(bars, vals, rates["count"].values):
            ax.text(
                val + 1.0,
                bar.get_y() + bar.get_height() / 2.0,
                f"{val:.1f}% (n={cnt:,})",
                va="center",
                ha="left",
                fontsize=9.5,
                color="#1F2933",
            )
        ax.legend(loc="lower right", frameon=True, fontsize=9)
        sns.despine(ax=ax, top=True, right=True)

    # Panel 4: Tenure distribution by Churn status
    ax_ten = axes[1, 1]
    for status, label in ((0, "Retained (No)"), (1, "Churned (Yes)")):
        subset = df.loc[df[TARGET_COL] == status, "tenure"]
        sns.histplot(
            subset,
            bins=24,
            stat="density",
            kde=True,
            color=PALETTE[status],
            alpha=0.38,
            label=f"{label} (median={subset.median():.0f}m)",
            ax=ax_ten,
            linewidth=1.5,
        )
    ax_ten.set_xlabel("Tenure (Months)", fontsize=10, fontweight="bold")
    ax_ten.set_ylabel("Density", fontsize=10, fontweight="bold")
    ax_ten.set_title("Customer Tenure Distribution by Churn Status", fontsize=12, fontweight="bold", pad=10)
    ax_ten.legend(frameon=True, fontsize=9.5)
    sns.despine(ax=ax_ten, top=True, right=True)

    fig.suptitle(
        "Key Categorical & Lifecycle Churn Drivers",
        fontsize=15,
        fontweight="bold",
        y=1.01,
    )
    fig.tight_layout()

    out_path = FIGURES_DIR / "eda_churn_by_contract_and_tenure.png"
    fig.savefig(out_path, dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    logger.info("Saved %s", out_path)


def _plot_numeric_distributions_and_corr(df: pd.DataFrame) -> None:
    """Plot MonthlyCharges, TotalCharges, tenure distributions by churn + numeric correlation heatmap."""
    fig, axes = plt.subplots(2, 2, figsize=(14.5, 10.5))

    dist_specs = [
        ("MonthlyCharges", "Monthly Charges ($)", axes[0, 0]),
        ("TotalCharges", "Total Charges ($)", axes[0, 1]),
        ("tenure", "Tenure (Months)", axes[1, 0]),
    ]

    for col, xlabel, ax in dist_specs:
        for status, label in ((0, "Retained (No)"), (1, "Churned (Yes)")):
            vals = df.loc[df[TARGET_COL] == status, col].dropna()
            sns.kdeplot(
                vals,
                fill=True,
                color=PALETTE[status],
                alpha=0.35,
                linewidth=2.0,
                label=f"{label} (med={vals.median():.1f})",
                ax=ax,
            )
        ax.set_xlabel(xlabel, fontsize=10, fontweight="bold")
        ax.set_ylabel("Density", fontsize=10, fontweight="bold")
        ax.set_title(f"{col} Distribution by Churn", fontsize=12, fontweight="bold", pad=10)
        ax.legend(frameon=True, fontsize=9.5)
        sns.despine(ax=ax, top=True, right=True)

    # Correlation heatmap on numeric columns + Churn
    ax_corr = axes[1, 1]
    corr_cols = ["tenure", "MonthlyCharges", "TotalCharges", "SeniorCitizen", TARGET_COL]
    corr_df = df[corr_cols].dropna().corr()
    mask = np.triu(np.ones_like(corr_df, dtype=bool), k=1)
    sns.heatmap(
        corr_df,
        mask=mask,
        annot=True,
        fmt=".2f",
        cmap="RdBu_r",
        center=0.0,
        vmin=-1.0,
        vmax=1.0,
        square=True,
        linewidths=0.6,
        cbar_kws={"shrink": 0.8},
        ax=ax_corr,
    )
    ax_corr.set_title("Numeric Feature & Target Correlation Matrix", fontsize=12, fontweight="bold", pad=10)

    fig.suptitle(
        "Numeric Feature Distributions & Correlation Structure",
        fontsize=15,
        fontweight="bold",
        y=1.01,
    )
    fig.tight_layout()

    out_path = FIGURES_DIR / "eda_numeric_distributions_and_corr.png"
    fig.savefig(out_path, dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    logger.info("Saved %s", out_path)
