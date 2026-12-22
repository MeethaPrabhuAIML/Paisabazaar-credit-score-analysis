# Paisabazaar-credit-score-analysis

An end-to-end, leakage-safe machine learning pipeline and exploratory data analysis for classifying borrower creditworthiness (Good, Standard, Poor) using monthly financial, debt, and repayment-behavior snapshots.

# 📌 Project Overview

Accurate credit risk classification helps financial marketplaces make informed loan approval decisions, manage default exposure, and deliver targeted financial recommendations. This project analyzes customer credit profiles from dataset-2.csv across repeated monthly observations and packages a production-ready preprocessing-and-classification pipeline for downstream deployment.

Task Type: Multi-Class Classification (Credit_Score)

Dataset Scale: 100,000 rows × 28 columns

Panel Structure: 12,500 unique Customer_ID records with 8 monthly snapshots (Month 1–8) per borrower

Data Integrity: 0 raw null values and 0 exact duplicate rows

<img width="847" height="292" alt="image" src="https://github.com/user-attachments/assets/bd6999f8-5ded-49eb-8f4e-5b0b24c0132a" />

Because the classes are moderately imbalanced, Macro F1-score is used as the primary evaluation metric alongside per-class precision, recall, F1, weighted F1, and accuracy so minority tiers (Good and Poor) are weighted equally with Standard.


# 🔍 Key Analytical & Statistical InsightsStrong Delinquency Separation:

Payment delay increases sharply as credit quality worsens—mean Delay_from_due_date rises from 10.96 days (Good) to 19.76 days (Standard) to 29.73 days (Poor).Debt & Leverage Burden: Mean Outstanding_Debt rises from 801.26 (Good) to 1,278.42 (Standard) to 2,081.47 (Poor), and mean Debt_to_Income_Ratio more than quadruples from 0.0229 (Good) to 0.0990 (Poor).Collinearity Findings: Annual_Income and Monthly_Inhand_Salary are nearly collinear ($r = 0.9982$), while Outstanding_Debt and Delay_from_due_date show moderate-to-strong positive co-movement ($r = 0.5722$).Statistical Hypothesis Validation:One-Way ANOVA (Outstanding_Debt vs. Credit_Score): Statistically significant difference in mean debt across tiers ($p < 0.05$).Kruskal-Wallis H-Test (Delay_from_due_date vs. Credit_Score): Statistically significant difference in delay distributions across tiers ($p < 0.05$).Chi-Square Test (Credit_Mix vs. Credit_Score): Strong statistical association between credit mix and credit score tier ($p < 0.05$).


# 🛠️ Methodology & Pipeline Architecture

## 1. Data Wrangling & Feature Engineering
   
Standardized whitespace across categorical fields while preserving all 100,000 panel records.

Added explicit anomaly and availability indicators (Age_under_18_flag, Has_Loan_Data).

Decomposed Payment_Behaviour into Spending_Level and Payment_Size.

Engineered zero-guarded financial burden ratios:

Debt_to_Income_Ratio

EMI_to_Monthly_Salary

Investment_to_Salary

Balance_to_Salary

Total_Accounts

Excluded PII and identifiers (ID, Name, SSN, Customer_ID) and target columns from model features.

# 2. Leakage-Safe Validation Strategy

Because each customer appears across 8 monthly snapshots, a random row split would leak borrower identity between training and testing sets. To prevent this:

Holdout Split: GroupShuffleSplit (80/20, random_state=42) grouped strictly on Customer_ID (~10,000 train customers / ~2,500 test customers).

Cross-Validation & Tuning: GroupKFold inside RandomizedSearchCV optimizing f1_macro.

Imbalance Handling: Preserved the empirical class distribution (no SMOTE/oversampling) to maintain calibrated probability estimates and panel integrity.

# 3. Modeling & Preprocessing

Baseline Model: LogisticRegression pipeline with StandardScaler (numeric) and OneHotEncoder(handle_unknown="ignore") (categorical).

Primary Model: Tuned XGBClassifier (objective="multi:softprob", tree_method="hist", with HistGradientBoostingClassifier fallback) using 

OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1) inside a ColumnTransformer pipeline.

Explainability: Compatible with SHAP (TreeExplainer) for global and borrower-level feature attributions.

Note: dataset-2.csv is excluded from version control via .gitignore to keep the repository lightweight.

# 🚀 How to Run

Option 1: Google Colab (Recommended)

Upload dataset-2.csv to a Google Drive folder named paisabazaar_credit_score/.

Open Paisabazaar_Credit_Score_Analysis.ipynb in Google Colab.

Verify Notebook settings allows saving cell outputs.

Run Runtime → Run all to mount Drive, execute EDA, hypothesis tests, modeling, and persist the artifact to create_model.joblid

# Model Artifact & Reproduction

- **Model file:** `credit_model.joblib` (excluded from Git via `.gitignore` due to its ~93.7 MB size; not committed in the repository).
- **How to generate it:** Run `train_model.py` (or execute `Copy_of_Sample_ML_Submission_Template.ipynb`) locally with `dataset-2.csv` in the `paisabazar/` folder to create `credit_model.joblib` for `app.py`[cite: 1, 2].

# 🔮 Future Work

Add SHAP summary and waterfall visualizations directly into the automated reporting pipeline.

Monitor probability calibration (log_loss and reliability curves) alongside Macro F1.

Wrap the persisted joblib artifact inside a lightweight REST API (FastAPI/Flask) or interactive scoring dashboard (Streamlit/Gradio).
