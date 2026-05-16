"""
Model Training — XGBoost with Optuna hyperparameter tuning
Usage: python src/train.py --data_path data/features.csv
"""

import argparse
import json
import joblib
import pandas as pd
import numpy as np
import optuna
import xgboost as xgb
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, accuracy_score, f1_score
from pathlib import Path

optuna.logging.set_verbosity(optuna.logging.WARNING)
MODELS_DIR = Path("outputs/models")
MODELS_DIR.mkdir(parents=True, exist_ok=True)


def objective(trial, X_train, y_train):
    params = {
        "n_estimators":        trial.suggest_int("n_estimators", 200, 1000),
        "max_depth":           trial.suggest_int("max_depth", 3, 8),
        "learning_rate":       trial.suggest_float("learning_rate", 0.01, 0.1, log=True),
        "subsample":           trial.suggest_float("subsample", 0.6, 1.0),
        "colsample_bytree":    trial.suggest_float("colsample_bytree", 0.6, 1.0),
        "reg_alpha":           trial.suggest_float("reg_alpha", 0.0, 1.0),
        "reg_lambda":          trial.suggest_float("reg_lambda", 0.5, 3.0),
        "use_label_encoder":   False,
        "eval_metric":         "auc",
        "random_state":        42,
    }
    model = xgb.XGBClassifier(**params)
    cv    = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    score = cross_val_score(model, X_train, y_train, cv=cv, scoring="roc_auc").mean()
    return score


def compare_models(X_train, X_test, y_train, y_test):
    models = {
        "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42),
        "Random Forest":       RandomForestClassifier(n_estimators=200, random_state=42),
        "XGBoost (default)":   xgb.XGBClassifier(use_label_encoder=False, eval_metric="auc", random_state=42),
    }
    print("\n── Model Comparison ────────────────────────────────────")
    print(f"{'Model':<30} {'AUC-ROC':>8} {'Accuracy':>10} {'F1':>8}")
    print("-" * 60)
    for name, m in models.items():
        m.fit(X_train, y_train)
        preds = m.predict(X_test)
        probs = m.predict_proba(X_test)[:, 1]
        print(f"{name:<30} {roc_auc_score(y_test, probs):>8.4f} {accuracy_score(y_test, preds):>10.4f} {f1_score(y_test, preds):>8.4f}")


def main(args):
    df      = pd.read_csv(args.data_path)
    X       = df.drop(columns=["churn"])
    y       = df["churn"]
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)

    print(f"✅ Train: {X_train.shape}, Test: {X_test.shape}")
    compare_models(X_train, X_test, y_train, y_test)

    print(f"\n🔍 Running Optuna tuning ({args.n_trials} trials)...")
    study = optuna.create_study(direction="maximize")
    study.optimize(lambda t: objective(t, X_train, y_train), n_trials=args.n_trials, show_progress_bar=True)

    best_params = study.best_params
    print(f"\n✅ Best AUC: {study.best_value:.4f}")
    print(f"Best params: {json.dumps(best_params, indent=2)}")

    final_model = xgb.XGBClassifier(**best_params, use_label_encoder=False, eval_metric="auc", random_state=42)
    final_model.fit(X_train, y_train, eval_set=[(X_test, y_test)], verbose=False)

    preds = final_model.predict(X_test)
    probs = final_model.predict_proba(X_test)[:, 1]
    print(f"\n── Final Model Results ──────────────────────────────────")
    print(f"AUC-ROC  : {roc_auc_score(y_test, probs):.4f}")
    print(f"Accuracy : {accuracy_score(y_test, preds):.4f}")
    print(f"F1-Score : {f1_score(y_test, preds):.4f}")

    joblib.dump(final_model, MODELS_DIR / "xgb_churn_v1.pkl")
    with open(MODELS_DIR / "best_params.json", "w") as f:
        json.dump(best_params, f, indent=2)
    print(f"\n✅ Model saved to {MODELS_DIR}/xgb_churn_v1.pkl")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_path", default="data/features.csv")
    parser.add_argument("--n_trials",  type=int, default=200)
    main(parser.parse_args())
