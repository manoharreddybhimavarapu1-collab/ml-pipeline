"""
Exploratory Data Analysis — Customer Churn Dataset
Usage: python src/eda.py --data_path data/churn.csv
"""

import argparse
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

OUTPUT_DIR = Path("outputs/plots")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def run_eda(data_path: str):
    df = pd.read_csv(data_path)
    print(f"✅ Loaded dataset: {df.shape[0]} rows, {df.shape[1]} columns")
    print("\n── Data Types ──────────────────────────")
    print(df.dtypes)
    print("\n── Missing Values ──────────────────────")
    print(df.isnull().sum()[df.isnull().sum() > 0])
    print("\n── Class Distribution ──────────────────")
    print(df["churn"].value_counts(normalize=True).round(3))

    # ── Plot 1: Target distribution ──────────────
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    df["churn"].value_counts().plot(kind="bar", ax=axes[0], color=["#1976d2", "#d32f2f"])
    axes[0].set_title("Churn Distribution")
    axes[0].set_xlabel("Churned")
    axes[0].set_ylabel("Count")

    # ── Plot 2: Correlation heatmap ───────────────
    numeric = df.select_dtypes(include=[np.number])
    sns.heatmap(numeric.corr(), ax=axes[1], cmap="coolwarm", annot=False, linewidths=0.5)
    axes[1].set_title("Feature Correlation Heatmap")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "eda_overview.png", dpi=150, bbox_inches="tight")
    print(f"\n✅ EDA plot saved to {OUTPUT_DIR}/eda_overview.png")

    # ── Plot 3: Monthly charges by churn ─────────
    fig2, ax = plt.subplots(figsize=(8, 4))
    df.boxplot(column="monthly_charges", by="churn", ax=ax)
    ax.set_title("Monthly Charges by Churn")
    ax.set_xlabel("Churned")
    ax.set_ylabel("Monthly Charges ($)")
    plt.suptitle("")
    plt.savefig(OUTPUT_DIR / "monthly_charges_churn.png", dpi=150, bbox_inches="tight")
    print(f"✅ Charges plot saved to {OUTPUT_DIR}/monthly_charges_churn.png")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_path", default="data/churn.csv")
    args = parser.parse_args()
    run_eda(args.data_path)
