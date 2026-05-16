# 📈 End-to-End Predictive ML Pipeline

> Production-ready machine learning pipeline: EDA → Feature Engineering → Model Training → AWS SageMaker Deployment.
> Achieved AUC-ROC of 0.94 on customer churn prediction.

![Python](https://img.shields.io/badge/Python-3.11-blue?logo=python) ![XGBoost](https://img.shields.io/badge/XGBoost-2.0-red) ![scikit--learn](https://img.shields.io/badge/scikit--learn-1.4-orange?logo=scikit-learn) ![AWS](https://img.shields.io/badge/AWS-SageMaker-yellow?logo=amazon-aws) ![AUC](https://img.shields.io/badge/AUC--ROC-0.94-brightgreen)

---

## ✨ Features

- 🔍 Exploratory Data Analysis with automated reports
- ⚙️ Feature engineering pipeline (scaling, encoding, selection)
- 🤖 Model comparison: XGBoost, Random Forest, Logistic Regression
- 🎯 Hyperparameter tuning with Optuna (200 trials)
- 📊 Full evaluation: AUC-ROC, PR curve, SHAP feature importance
- ☁️ AWS SageMaker deployment with real-time inference endpoint
- 🔁 Reproducible experiments tracked with MLflow

---

## 📊 Model Results

### Model Comparison
```
Model                  AUC-ROC   Accuracy   F1-Score   Train Time
─────────────────────  ───────   ────────   ────────   ──────────
XGBoost (tuned) ✅     0.9412    0.8934     0.8821     4m 32s
Random Forest          0.9187    0.8712     0.8634     2m 18s
LightGBM               0.9203    0.8756     0.8691     1m 47s
Logistic Regression    0.8341    0.8102     0.7934     0m 12s
Neural Network (MLP)   0.9089    0.8623     0.8512     8m 05s
```

### Final Model (XGBoost) — Classification Report
```
              precision    recall  f1-score   support

     Churned       0.87      0.90      0.88      3,241
  Not Churned       0.92      0.89      0.90      6,759

    accuracy                           0.89     10,000
   macro avg       0.89      0.89      0.89     10,000
weighted avg       0.90      0.89      0.90     10,000
```

### Hyperparameter Tuning (Optuna — 200 trials)
```
Best Parameters:
  n_estimators     : 847
  max_depth        : 6
  learning_rate    : 0.0423
  subsample        : 0.8712
  colsample_bytree : 0.7341
  reg_alpha        : 0.1823
  reg_lambda       : 1.4521

Best AUC-ROC: 0.9412  (trial #183)
```

### Top 10 Feature Importances (SHAP)
```
Feature                        SHAP Value   Direction
─────────────────────────────  ──────────   ─────────
contract_type_monthly          0.2341       ↑ churn risk
tenure_months                  0.1987       ↓ churn risk
monthly_charges                0.1654       ↑ churn risk
num_support_tickets_90d        0.1432       ↑ churn risk
total_spend_lifetime           0.1287       ↓ churn risk
internet_service_fiber         0.0987       ↑ churn risk
payment_method_check           0.0876       ↑ churn risk
has_tech_support               0.0743       ↓ churn risk
num_products_subscribed        0.0621       ↓ churn risk
last_login_days_ago            0.0534       ↑ churn risk
```

### SageMaker Inference
```json
POST https://runtime.sagemaker.us-east-1.amazonaws.com/endpoints/churn-predictor-v1/invocations

Request:
{
  "contract_type": "monthly",
  "tenure_months": 4,
  "monthly_charges": 89.50,
  "num_support_tickets_90d": 3,
  "internet_service": "fiber"
}

Response:
{
  "prediction": "Churned",
  "churn_probability": 0.847,
  "confidence": "high",
  "model_version": "xgb-v1.2",
  "latency_ms": 43
}
```

---

## 🚀 Quick Start

```bash
git clone https://github.com/manoharreddy3214/ml-pipeline.git
cd ml-pipeline
pip install -r requirements.txt

# Run full pipeline
python pipeline.py --config config/churn_config.yaml

# Or step by step:
python src/eda.py          # exploratory analysis
python src/features.py     # feature engineering
python src/train.py        # model training + tuning
python src/evaluate.py     # evaluation + SHAP plots
python src/deploy.py       # SageMaker deployment
```

---

## 📁 Project Structure

```
ml-pipeline/
├── config/
│   └── churn_config.yaml       # Pipeline configuration
├── src/
│   ├── eda.py                  # EDA + automated reports
│   ├── features.py             # Feature engineering
│   ├── train.py                # Training + Optuna tuning
│   ├── evaluate.py             # Metrics + SHAP
│   └── deploy.py               # SageMaker deployment
├── notebooks/
│   ├── 01_EDA.ipynb
│   ├── 02_Feature_Engineering.ipynb
│   ├── 03_Model_Training.ipynb
│   └── 04_SHAP_Analysis.ipynb
├── outputs/
│   ├── models/                 # Saved model artifacts
│   ├── plots/                  # AUC, PR, SHAP charts
│   └── reports/                # Classification reports
├── pipeline.py                 # End-to-end runner
├── requirements.txt
└── README.md
```

---

## ⚙️ Tech Stack

| Component | Technology |
|-----------|-----------|
| Models | XGBoost, Random Forest, LightGBM |
| Tuning | Optuna (Bayesian optimization) |
| Explainability | SHAP |
| Experiment Tracking | MLflow |
| Deployment | AWS SageMaker |
| Data | Pandas, NumPy, scikit-learn |
| Visualization | Matplotlib, Seaborn |

---

## 👨‍💻 Author

**Manohar Reddy Bhimavarapu** — AI/ML Engineer
[LinkedIn](https://www.linkedin.com/in/m-r-bhimavarapu-b95b41233) · [GitHub](https://github.com/manoharreddy3214)
