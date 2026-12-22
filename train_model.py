import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, OneHotEncoder
from xgboost import XGBClassifier

# 1. Load dataset
df = pd.read_csv("dataset-2.csv")
print(f"Loaded dataset: {df.shape[0]} rows, {df.shape[1]} columns")

# 2. Simple feature engineering
# Avoid division by zero safely
df["Debt_to_Income"] = df["Outstanding_Debt"] / (df["Annual_Income"] + 1e-5)
df["EMI_to_Salary"] = df["Total_EMI_per_month"] / (df["Monthly_Inhand_Salary"] + 1e-5)


def count_loan_types(val):
    if pd.isna(val) or val in ["No Data", "Not Specified"]:
        return 0
    return len([x.strip() for x in str(val).replace(" and ", ", ").split(",") if x.strip() and x.strip() != "Not Specified"])


df["Loan_Type_Count"] = df["Type_of_Loan"].apply(count_loan_types)

# 3. Drop IDs and raw high-cardinality text column
drop_cols = ["ID", "Name", "SSN", "Type_of_Loan"]
df = df.drop(columns=drop_cols)

# 4. Define features (X), target (y), and groups (Customer_ID)
groups = df["Customer_ID"]
X = df.drop(columns=["Customer_ID", "Credit_Score"])
y_raw = df["Credit_Score"]

le = LabelEncoder()
y = le.fit_transform(y_raw)  # ['Good', 'Poor', 'Standard'] -> [0, 1, 2]

# 5. Group split by Customer_ID (no customer appears in both train & test)
gss = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
train_idx, test_idx = next(gss.split(X, y, groups=groups))

X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
y_train, y_test = y[train_idx], y[test_idx]

print(f"Train rows: {len(X_train)} | Test rows: {len(X_test)}")

# 6. Preprocessing pipeline for numeric & categorical columns
cat_cols = X_train.select_dtypes(include="object").columns.tolist()
num_cols = X_train.select_dtypes(exclude="object").columns.tolist()

preprocessor = ColumnTransformer(
    transformers=[
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat_cols),
        ("num", "passthrough", num_cols),
    ]
)

# 7. Train & compare Random Forest vs. XGBoost
models = {
    "Random Forest": RandomForestClassifier(
        n_estimators=150, max_depth=16, random_state=42, n_jobs=-1
    ),
    "XGBoost": XGBClassifier(
        n_estimators=200,
        max_depth=6,
        learning_rate=0.1,
        random_state=42,
        n_jobs=-1,
        eval_metric="mlogloss",
    ),
}

best_name, best_pipe, best_f1 = None, None, -1

for name, clf in models.items():
    pipe = Pipeline([("prep", preprocessor), ("model", clf)])
    print(f"\nTraining {name}...")
    pipe.fit(X_train, y_train)
    preds = pipe.predict(X_test)

    acc = accuracy_score(y_test, preds)
    macro_f1 = f1_score(y_test, preds, average="macro")
    print(f"{name} -> Accuracy: {acc:.4f} | Macro F1: {macro_f1:.4f}")
    print(classification_report(y_test, preds, target_names=le.classes_))

    if macro_f1 > best_f1:
        best_f1 = macro_f1
        best_name = name
        best_pipe = pipe

# 8. Save the winning pipeline and metadata
artifact = {
    "model_name": best_name,
    "pipeline": best_pipe,
    "label_encoder": le,
    "feature_columns": X_train.columns.tolist(),
    "cat_cols": cat_cols,
    "num_cols": num_cols,
}
joblib.dump(artifact, "credit_model.joblib")
print(f"\nSaved best model ({best_name}, Macro F1={best_f1:.4f}) to credit_model.joblib")