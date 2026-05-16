"""
End-to-End ML Pipeline Runner
Usage: python pipeline.py
"""

import subprocess
import sys


STEPS = [
    ("EDA",                  ["python", "src/eda.py",      "--data_path", "data/churn.csv"]),
    ("Feature Engineering",  ["python", "src/features.py", "--input",     "data/churn.csv", "--output", "data/features.csv"]),
    ("Model Training",       ["python", "src/train.py",    "--data_path", "data/features.csv", "--n_trials", "200"]),
    ("Evaluation & SHAP",    ["python", "src/evaluate.py", "--data_path", "data/features.csv"]),
]


def run_step(name, cmd):
    print(f"\n{'='*60}")
    print(f"▶  {name}")
    print(f"{'='*60}")
    result = subprocess.run(cmd, capture_output=False)
    if result.returncode != 0:
        print(f"❌ Step '{name}' failed. Aborting pipeline.")
        sys.exit(1)
    print(f"✅ {name} complete.")


if __name__ == "__main__":
    print("🚀 Starting ML Pipeline — Customer Churn Prediction")
    for name, cmd in STEPS:
        run_step(name, cmd)
    print("\n🎉 Pipeline complete! Check outputs/ for results.")
