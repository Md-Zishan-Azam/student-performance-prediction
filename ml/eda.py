"""Exploratory Data Analysis (objective 1.4). Run:  python ml/eda.py

Saves charts and a text summary to reports/eda/ - use them as figures in your report.
Re-run it after replacing the dataset with your real data.
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from ml.train_pipeline import CATEGORICAL_FEATURES, DEFAULT_CSV, NUMERIC_FEATURES, TARGET_COLUMN  # noqa: E402

OUT = ROOT / "reports" / "eda"
BLUE, RED, AMBER, GREEN = "#14507a", "#b42318", "#d9902f", "#177245"


def main(csv_path=DEFAULT_CSV) -> Path:
    OUT.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(csv_path)

    # 1. Target distribution with the risk thresholds from Table 3.2
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.hist(df[TARGET_COLUMN].dropna(), bins=25, color=BLUE, edgecolor="white")
    ax.axvline(50, color=RED, ls="--", label="High risk below 50")
    ax.axvline(70, color=GREEN, ls="--", label="Low risk from 70")
    ax.set(title="Distribution of final scores", xlabel="Final score", ylabel="Number of students")
    ax.legend(); fig.tight_layout(); fig.savefig(OUT / "1_score_distribution.png", dpi=150); plt.close(fig)

    # 2. Correlation heatmap of numeric columns
    cols = NUMERIC_FEATURES + [TARGET_COLUMN]
    corr = df[cols].corr()
    fig, ax = plt.subplots(figsize=(7, 6))
    im = ax.imshow(corr, cmap="RdBu_r", vmin=-1, vmax=1)
    ax.set_xticks(range(len(cols)), cols, rotation=45, ha="right"); ax.set_yticks(range(len(cols)), cols)
    for i in range(len(cols)):
        for j in range(len(cols)):
            ax.text(j, i, f"{corr.iloc[i, j]:.2f}", ha="center", va="center", fontsize=8)
    fig.colorbar(im, ax=ax, shrink=0.8); ax.set_title("Correlation between numeric features and final score")
    fig.tight_layout(); fig.savefig(OUT / "2_correlation_heatmap.png", dpi=150); plt.close(fig)

    # 3. Key predictors vs final score
    fig, axes = plt.subplots(2, 3, figsize=(13, 7))
    for ax, col in zip(axes.flat[:4], ["previous_grade", "attendance_rate", "assignment_score", "study_hours_weekly"]):
        ax.scatter(df[col], df[TARGET_COLUMN], s=8, alpha=0.4, color=BLUE)
        ax.set(xlabel=col, ylabel="final_score", title=f"{col} vs final score")
    for ax, col in zip(axes.flat[4:], ["parental_support", "past_failures"]):
        order = ["Low", "Medium", "High"] if col == "parental_support" else sorted(df[col].dropna().unique())
        groups = [df.loc[df[col] == k, TARGET_COLUMN].dropna() for k in order]
        ax.boxplot(groups, tick_labels=[str(k) for k in order])
        ax.set(xlabel=col, ylabel="final_score", title=f"final score by {col}")
    fig.tight_layout(); fig.savefig(OUT / "3_features_vs_score.png", dpi=150); plt.close(fig)

    # 4. Actual risk-tier mix (based on real final scores)
    tiers = pd.cut(df[TARGET_COLUMN], [-0.1, 49.999, 69.999, 100], labels=["High Risk", "Moderate Risk", "Low Risk"]).value_counts()
    tiers = tiers.reindex(["High Risk", "Moderate Risk", "Low Risk"])
    fig, ax = plt.subplots(figsize=(5.5, 4))
    ax.bar(tiers.index, tiers.values, color=[RED, AMBER, GREEN])
    ax.set(title="Students per support level (from actual scores)", ylabel="Students")
    fig.tight_layout(); fig.savefig(OUT / "4_risk_tier_mix.png", dpi=150); plt.close(fig)

    # Text summary
    with open(OUT / "eda_summary.txt", "w", encoding="utf-8") as f:
        f.write(f"Rows: {len(df)}   Columns: {len(df.columns)}\n\nMissing values per column:\n{df.isna().sum().to_string()}\n\n")
        f.write(f"Numeric summary:\n{df[cols].describe().round(2).to_string()}\n\n")
        for c in CATEGORICAL_FEATURES:
            f.write(f"{c} counts:\n{df[c].value_counts(dropna=False).to_string()}\n\n")
        f.write("Correlation with final_score:\n" + corr[TARGET_COLUMN].drop(TARGET_COLUMN).sort_values(ascending=False).round(3).to_string() + "\n")
        f.write(f"\nStudents per support level:\n{tiers.to_string()}\n")
    print(f"EDA charts and summary saved to {OUT}")
    return OUT


if __name__ == "__main__":
    main()
