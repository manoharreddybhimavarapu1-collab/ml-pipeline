"""
Model Evaluation — AUC-ROC, PR curve, classification report, SHAP analysis
Usage: python src/evaluate.py --data_path data/features.csv
"""

import argparse
import joblib
import json
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import shap
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    roc_auc_score, roc_curve, average_precision_score,
    precision_recall_curve, classification_report, confusion_matrix
)
from pathlib import Path

PLOTS_DIR   = Path("outputs/plots")
REPORTS_DIR = Path("outputs/reports")
PLOTS_DIR.mkdir(parents=True, exist_ok=True)
REPORTS_DIR.mkdir(parents=True, exist_ok=True)


def main(args):
    df    = pd.read_csv(args.data_path)
    X     = df.drop(columns=["churn"])
    y     = df["churn"]
    _, X_test, _, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)

    model = joblib.load("outputs/models/xgb_churn_v1.pkl")
    probs = model.predict_proba(X_test)[:, 1]
    preds = model.predict(X_test)

    # ── Classification Report ─────────────────────
    report = classification_report(y_test, preds, target_names=["Not Churned", "Churned"])
    print("\n── Classification Report ───────────────────")
    print(report)
    with open(REPORTS_DIR / "classification_report.txt", "w") as f:
        f.write(report)

    # ── ROC + PR Curves ───────────────────────────
    fpr, tpr, _ = roc_curve(y_test, probs)
    auc          = roc_auc_score(y_test, probs)
    pre, rec, _  = precision_recall_curve(y_test, probs)
    ap           = average_precision_score(y_test, probs)

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    axes[0].plot(fpr, tpr, color="#1976d2", lw=2, label=f"AUC = {auc:.4f}")
    axes[0].plot([0,1], [0,1], "k--", lw=1)
    axes[0].set_title("ROC Curve")
    axes[0].set_xlabel("False Positive Rate")
    axes[0].set_ylabel("True Positive Rate")
    axes[0].legend()

    axes[1].plot(rec, pre, color="#388e3c", lw=2, label=f"AP = {ap:.4f}")
    axes[1].set_title("Precision-Recall Curve")
    axes[1].set_xlabel("Recall")
    axes[1].set_ylabel("Precision")
    axes[1].legend()

    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "roc_pr_curves.png", dpi=150, bbox_inches="tight")
    print(f"✅ ROC/PR curves saved")

    # ── SHAP Analysis ─────────────────────────────
    print("\n⏳ Computing SHAP values...")
    explainer   = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X_test)

    plt.figure(figsize=(10, 6))
    shap.summary_plot(shap_values, X_test, plot_type="bar", show=False)
    plt.title("SHAP Feature Importance")
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "shap_importance.png", dpi=150, bbox_inches="tight")
    print(f"✅ SHAP plot saved")

    # ── Confusion Matrix ──────────────────────────
    cm = confusion_matrix(y_test, preds)
    fig2, ax = plt.subplots(figsize=(5, 4))
    import seaborn as sns
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=ax,
                xticklabels=["Not Churned", "Churned"],
                yticklabels=["Not Churned", "Churned"])
    ax.set_title("Confusion Matrix")
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "confusion_matrix.png", dpi=150, bbox_inches="tight")
    print(f"✅ Confusion matrix saved")
    print(f"\n🎯 Final AUC-ROC: {auc:.4f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_path", default="data/features.csv")
    main(parser.parse_args())
