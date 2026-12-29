# Customer Churn Prediction using XGBoost and Explainable AI

An end-to-end, leakage-free machine learning system that predicts telecommunications customer churn, calibrates operating thresholds for retention ROI, and explains both global and individual customer risk drivers using **XGBoost**, **Optuna**, and **SHAP (`TreeExplainer`)**.

---

## Executive Summary & Business Context

Customer acquisition in subscription telecommunications costs 5–7x more than retaining an existing subscriber. On the **IBM Telco Customer Churn** dataset (**7,043 customers**, **26.54% churn rate**), identifying at-risk subscribers early—and understanding *why* each customer is likely to leave—enables targeted, cost-effective retention offers instead of blanket discounts.

Key highlights from this pipeline:
- **Zero Data Leakage**: Stratified 80/20 split (`5,634` train / `1,409` holdout test) is performed *prior* to imputation, scaling, one-hot encoding, and class imbalance handling.
- **Controlled Class Imbalance Strategy**: Benchmarked **class weighting** vs. **in-fold SMOTE** (`imblearn.pipeline.Pipeline`) across 5-fold Stratified CV; class weighting achieved higher average CV PR-AUC (**0.6602** vs. **0.6493**) and ROC-AUC (**0.8450** vs. **0.8427**) and was selected cleanly.
- **Best Holdout Performance**: **Optuna-tuned XGBoost** achieved **0.8475 ROC-AUC** and **0.6662 PR-AUC** on the untouched holdout test set. Calibrating the decision threshold on **Out-Of-Fold (OOF)** training probabilities (`0.38`) lifted holdout **F1-score from 0.6088 to 0.6408** and **Recall from 57.22% to 72.99%** (capturing 59 additional true churners vs. the default `0.50` cutoff) while maintaining **80.19% specificity**.
- **Actionable Explainability**: SHAP `TreeExplainer` pinpoints month-to-month contracts (`IsMonthToMonth`, mean `|SHAP| = 0.464`), low customer tenure (`tenure`, `0.420`), fiber-optic service (`0.206`), absence of online security (`0.198`), and electronic check billing (`0.156`) as the dominant churn catalysts.

---

## Pipeline Architecture

```text
Raw CSV (7,043 x 21)
  │
  ▼  src/data_loader.py & src/preprocessing.py
Schema Validation & Coercion (11 blank TotalCharges -> NaN for tenure==0)
  │
  ▼  Stratified 80/20 Split (random_state=42)
  ├──► Train Set (5,634 rows, 26.54% churn)
  │      │
  │      ├──► TelcoFeatureEngineer (7 domain features, input-immutable)
  │      ├──► ColumnTransformer (median impute [+ StandardScaler for LR], OHE -> 55 clean features)
  │      ├──► 5-Fold Stratified CV: Class Weighting vs. In-Fold SMOTE
  │      ├──► Hyperparameter Search: LR (GridSearchCV), RF & Baseline XGB (RandomizedSearchCV)
  │      ├──► Optuna TPE Study (65 trials) + OOF Decision Threshold Tuning (thr = 0.38)
  │      └──► Refit Final XGBoost Pipeline -> models/xgb_optuna_pipeline.joblib
  │
  └──► Untouched Holdout Test Set (1,409 rows, 26.54% churn)
         │
         ├──► src/evaluate.py -> ROC, PR, Confusion Matrices, metrics_summary.json
         └──► src/explainability.py -> SHAP TreeExplainer (Bar, Beeswarm, Dependence, Waterfalls)
```

---

## Repository Structure

```text
telco-customer-churn-xai/
├── data/
│   ├── raw/                  # telco_churn.csv (7,043 rows, 21 columns)
│   └── processed/            # train.csv, test.csv, feature_names.json
├── models/                   # Serialized sklearn/XGBoost pipelines & optuna_study.pkl
├── notebooks/
│   └── 01_eda_and_modeling.ipynb  # Executed end-to-end narrative notebook
├── reports/
│   ├── figures/              # 15 publication-grade 300 DPI PNG figures
│   ├── metrics_summary.json  # Complete CV, OOF threshold, and holdout test metrics
│   └── shap_top_drivers.json # Top 15 SHAP drivers + waterfall case metadata
├── src/
│   ├── config.py
│   ├── data_loader.py
│   ├── eda.py
│   ├── preprocessing.py
│   ├── train_benchmark.py
│   ├── optimize_xgb.py
│   ├── evaluate.py
│   └── explainability.py
├── tests/
│   └── test_pipeline.py
├── main.py
├── requirements.txt
└── README.md
```

---

## Model Performance Results

### 5-Fold Stratified Cross-Validation (Training Set, `n = 5,634`)

| Model | CV ROC-AUC | CV PR-AUC | CV Precision | CV Recall | CV F1-Score |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Logistic Regression (`newton-cd`, L1) | 0.8461 ± 0.0112 | 0.6634 ± 0.0131 | 0.5177 ± 0.0156 | 0.7960 ± 0.0342 | 0.6272 ± 0.0197 |
| Random Forest (`balanced`) | 0.8478 ± 0.0094 | 0.6624 ± 0.0193 | 0.5226 ± 0.0120 | 0.7893 ± 0.0193 | 0.6287 ± 0.0107 |
| XGBoost (Baseline) | 0.8496 ± 0.0110 | 0.6670 ± 0.0204 | 0.5207 ± 0.0146 | **0.8007 ± 0.0235** | **0.6308 ± 0.0153** |
| **XGBoost (Optuna, 65 trials)** | **0.8505 ± 0.0116** | **0.6695 ± 0.0213** | **0.6555 ± 0.0324** | 0.5706 ± 0.0387 | 0.6096 ± 0.0316 |

### Holdout Test-Set Evaluation (Untouched 20% Split, `n = 1,409`)

| Model | Threshold | ROC-AUC | PR-AUC | Precision | Recall | F1-Score | Specificity |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Logistic Regression | 0.50 | 0.8427 | 0.6368 | 0.4992 | 0.7914 | 0.6122 | 0.7130 |
| Random Forest | 0.50 | 0.8440 | 0.6534 | 0.5237 | 0.7968 | 0.6320 | 0.7382 |
| XGBoost (Baseline) | 0.50 | **0.8475** | 0.6647 | 0.5155 | **0.7995** | 0.6268 | 0.7285 |
| XGBoost (Optuna) | 0.50 | **0.8475** | **0.6662** | **0.6505** | 0.5722 | 0.6088 | **0.8889** |
| **XGBoost (Optuna, OOF-Tuned)** | **0.38** | **0.8475** | **0.6662** | 0.5711 | 0.7299 | **0.6408** | 0.8019 |

> **Threshold Trade-Off Insight**: At the OOF-tuned threshold of `0.38`, Optuna XGBoost achieves the highest overall holdout F1-score (**0.6408**), correctly flagging **273 of 374** churners (`TP=273, FP=205, FN=101, TN=830`). For aggressive retention campaigns requiring `>=80%` recall, the OOF candidate threshold of `0.30` reaches **80.54% OOF recall** at **0.6359 F1**.

---

## Visual Diagnostics & Explainable AI (SHAP)

### Exploratory Data Analysis
| Class Distribution | Churn Drivers & Tenure |
| :---: | :---: |
| ![Churn Distribution](reports/figures/eda_churn_distribution.png) | ![Contract and Tenure Drivers](reports/figures/eda_churn_by_contract_and_tenure.png) |

### Model Evaluation & Threshold Calibration
| ROC Curves | Precision-Recall Curves |
| :---: | :---: |
| ![ROC Curves](reports/figures/eval_roc_curves.png) | ![PR Curves](reports/figures/eval_pr_curves.png) |

| Optuna XGBoost Confusion Matrices (0.50 vs. 0.38) | Multi-Model Metric Comparison |
| :---: | :---: |
| ![Confusion Matrices](reports/figures/eval_confusion_matrix_xgb.png) | ![Model Comparison](reports/figures/eval_model_comparison.png) |

### Global & Local SHAP Explanations
| Global SHAP Beeswarm | Top 3 Feature Dependence Interactions |
| :---: | :---: |
| ![SHAP Beeswarm](reports/figures/shap_summary_beeswarm.png) | ![SHAP Dependence Top 3](reports/figures/shap_dependence_top3.png) |

| High-Risk Churner (`P = 0.929`) | Low-Risk Loyal Customer (`P = 0.006`) |
| :---: | :---: |
| ![High Risk Waterfall](reports/figures/shap_waterfall_high_risk.png) | ![Low Risk Waterfall](reports/figures/shap_waterfall_low_risk.png) |

---

## Top Churn Drivers & Business Recommendations

Ranked by **mean `|SHAP|` value** across the 1,409 holdout test customers:

| Rank | Feature | Mean `\|SHAP\|` | Direction of Impact | Business Interpretation |
| :---: | :--- | :---: | :--- | :--- |
| 1 | `IsMonthToMonth` | 0.46405 | Increases risk (`r = +0.998`) | Lack of contract lock-in is the #1 churn catalyst |
| 2 | `tenure` | 0.41986 | Decreases risk (`r = -0.899`) | Early-tenure subscribers (`0–12m`, median churn tenure = 10m) are most fragile |
| 3 | `InternetService_Fiber optic` | 0.20636 | Increases risk (`r = +0.991`) | Fiber subscribers experience high churn, especially without support add-ons |
| 4 | `OnlineSecurity_No` | 0.19790 | Increases risk (`r = +0.991`) | Customers without security add-ons have lower switching friction |
| 5 | `Contract_Two year` | 0.17790 | Decreases risk (`r = -0.996`) | Two-year agreements strongly anchor long-term retention |
| 6 | `PaymentMethod_Electronic check` | 0.15583 | Increases risk (`r = +0.995`) | Manual electronic check billing correlates with higher churn vs. autopay |
| 7 | `AvgMonthlySpend` | 0.12796 | Increases risk (`r = +0.835`) | Higher average monthly billing amplifies price sensitivity |
| 8 | `MonthlyCharges` | 0.12445 | Increases risk (`r = +0.790`) | Churned median monthly bill (`$79.65`) exceeds retained median (`$64.43`) |

### Actionable Retention Recommendations
1. **Convert High-Risk Month-to-Month Subscribers to Annual Plans**: Target month-to-month customers flagged above the `0.38` threshold—especially within their first 12 months—with 1-year contract upgrade incentives (e.g., 10–15% loyalty discount or waived upgrade fees).
2. **Bundle Security & Tech Support for Fiber Optic Customers**: Because `InternetService_Fiber optic` (`0.206`), `OnlineSecurity_No` (`0.198`), `TechSupport_No` (`0.123`), and `FiberNoSupport` (`0.098`) compound churn risk, offer a complimentary 3-month Online Security + Tech Support trial to unbundled fiber subscribers.
3. **Incentivize Autopay Migration**: Electronic check payers (`0.156`) exhibit elevated churn; introduce a small recurring bill credit (`$5/month`) for switching from electronic check to bank or credit-card autopay.
4. **Tiered Intervention by Predicted Risk**: Deploy automated low-cost nudges for borderline accounts (`0.38 <= P < 0.60`) and proactive concierge retention outreach for high-risk accounts (`P >= 0.75`).

---

## Setup, Execution & Testing

### 1. Clone & Environment Setup (Python 3.12)
```zsh
git clone https://github.com/RockstarX2709/telco-customer-churn-xai.git
cd telco-customer-churn-xai
python3.12 -m venv .venv
.venv/bin/pip install -r requirements.txt
```

### 2. Run Unit & Integration Tests
```zsh
.venv/bin/pytest -v
```

### 3. Run End-to-End Pipeline
```zsh
.venv/bin/python main.py
```

### 4. Execute Narrative Notebook
```zsh
.venv/bin/jupyter nbconvert --to notebook --execute --inplace notebooks/01_eda_and_modeling.ipynb
```
