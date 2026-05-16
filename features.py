"""
Feature Engineering Pipeline — Customer Churn Dataset
Usage: python src/features.py --input data/churn.csv --output data/features.csv
"""

import argparse
import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.feature_selection import SelectKBest, f_classif
import joblib
from pathlib import Path

ARTIFACTS_DIR = Path("outputs/models")
ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    # ── Date / tenure features ────────────────────
    if "tenure_months" in df.columns:
        df["tenure_bucket"]      = pd.cut(df["tenure_months"], bins=[0, 6, 12, 24, 48, 999],
                                           labels=["0-6m", "6-12m", "1-2yr", "2-4yr", "4yr+"])
        df["is_new_customer"]    = (df["tenure_months"] <= 3).astype(int)
        df["is_loyal_customer"]  = (df["tenure_months"] >= 24).astype(int)

    # ── Charge-based features ─────────────────────
    if "monthly_charges" in df.columns and "tenure_months" in df.columns:
        df["total_spend_est"]    = df["monthly_charges"] * df["tenure_months"]
        df["charge_per_product"] = df["monthly_charges"] / (df.get("num_products_subscribed", pd.Series(1)) + 1)

    # ── Engagement features ───────────────────────
    if "num_support_tickets_90d" in df.columns:
        df["high_support_user"]  = (df["num_support_tickets_90d"] >= 3).astype(int)

    # ── Encode categoricals ───────────────────────
    cat_cols = df.select_dtypes(include=["object", "category"]).columns.tolist()
    if "churn" in cat_cols:
        cat_cols.remove("churn")

    le = LabelEncoder()
    for col in cat_cols:
        df[col] = le.fit_transform(df[col].astype(str))

    # ── Encode target ─────────────────────────────
    if "churn" in df.columns and df["churn"].dtype == object:
        df["churn"] = (df["churn"].str.lower() == "yes").astype(int)

    return df


def select_features(X: pd.DataFrame, y: pd.Series, k: int = 15) -> pd.DataFrame:
    selector = SelectKBest(f_classif, k=min(k, X.shape[1]))
    selector.fit(X, y)
    selected = X.columns[selector.get_support()].tolist()
    print(f"✅ Selected {len(selected)} features: {selected}")
    joblib.dump(selector, ARTIFACTS_DIR / "feature_selector.pkl")
    return X[selected]


def main(args):
    df = pd.read_csv(args.input)
    print(f"✅ Loaded {df.shape[0]} rows")

    df = engineer_features(df)

    X = df.drop(columns=["churn", "customer_id"], errors="ignore")
    y = df["churn"]

    X = select_features(X, y, k=15)

    scaler = StandardScaler()
    X_scaled = pd.DataFrame(scaler.fit_transform(X), columns=X.columns)
    joblib.dump(scaler, ARTIFACTS_DIR / "scaler.pkl")

    out_df = pd.concat([X_scaled, y.reset_index(drop=True)], axis=1)
    out_df.to_csv(args.output, index=False)
    print(f"✅ Features saved to {args.output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input",  default="data/churn.csv")
    parser.add_argument("--output", default="data/features.csv")
    main(parser.parse_args())
