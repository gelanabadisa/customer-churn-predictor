"""
train_model.py
----------------
Trains a customer churn prediction model on the Telco Customer Churn dataset
and saves the trained pipeline to disk so the Streamlit app can load it.

USAGE:
    python train_model.py

Make sure the full dataset CSV (e.g. WA_Fn-UseC_-Telco-Customer-Churn.csv)
is in the same folder as this script, or update the DATA_PATH below.
"""

import pandas as pd
import numpy as np
import joblib

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, roc_auc_score

# ---------------------------------------------------------------------------
# 1. CONFIG
# ---------------------------------------------------------------------------
DATA_PATH = "WA_Fn-UseC_-Telco-Customer-Churn.csv"  # <- put the full dataset here
MODEL_OUTPUT_PATH = "churn_model.pkl"
RANDOM_STATE = 42

# ---------------------------------------------------------------------------
# 2. LOAD DATA
# ---------------------------------------------------------------------------
print("Loading data...")
df = pd.read_csv(DATA_PATH)

# Drop the customer ID - it's just an identifier, not a predictive feature
df = df.drop(columns=["customerID"])

# TotalCharges is sometimes stored as a string with blank values for new
# customers (tenure = 0). Convert to numeric and fill missing with 0.
df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
df["TotalCharges"] = df["TotalCharges"].fillna(0)

# Target column: Yes/No -> 1/0
df["Churn"] = df["Churn"].map({"Yes": 1, "No": 0})

# ---------------------------------------------------------------------------
# 3. SPLIT FEATURES / TARGET
# ---------------------------------------------------------------------------
X = df.drop(columns=["Churn"])
y = df["Churn"]

numeric_features = ["tenure", "MonthlyCharges", "TotalCharges", "SeniorCitizen"]
categorical_features = [c for c in X.columns if c not in numeric_features]

print(f"Numeric features:     {numeric_features}")
print(f"Categorical features: {categorical_features}")

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y
)

# ---------------------------------------------------------------------------
# 4. PREPROCESSING + MODEL PIPELINE
# ---------------------------------------------------------------------------
numeric_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler()),
])

categorical_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("onehot", OneHotEncoder(handle_unknown="ignore")),
])

preprocessor = ColumnTransformer(transformers=[
    ("num", numeric_transformer, numeric_features),
    ("cat", categorical_transformer, categorical_features),
])

# Random Forest is a strong default for this kind of tabular data:
# it handles mixed categorical/numeric features (once encoded) well,
# needs little tuning, and gives feature importances for free.
model = RandomForestClassifier(
    n_estimators=300,
    max_depth=10,
    min_samples_leaf=2,
    class_weight="balanced",   # dataset is imbalanced (more "No" than "Yes")
    random_state=RANDOM_STATE,
    n_jobs=-1,
)

pipeline = Pipeline(steps=[
    ("preprocessor", preprocessor),
    ("classifier", model),
])

# ---------------------------------------------------------------------------
# 5. TRAIN
# ---------------------------------------------------------------------------
print("Training model...")
pipeline.fit(X_train, y_train)

# ---------------------------------------------------------------------------
# 6. EVALUATE
# ---------------------------------------------------------------------------
y_pred = pipeline.predict(X_test)
y_proba = pipeline.predict_proba(X_test)[:, 1]

print("\nClassification report:")
print(classification_report(y_test, y_pred, target_names=["No Churn", "Churn"]))
print(f"ROC AUC score: {roc_auc_score(y_test, y_proba):.4f}")

# ---------------------------------------------------------------------------
# 7. SAVE THE TRAINED PIPELINE
# ---------------------------------------------------------------------------
joblib.dump(
    {
        "pipeline": pipeline,
        "numeric_features": numeric_features,
        "categorical_features": categorical_features,
        "feature_columns": list(X.columns),
        # Store the allowed category values so the Streamlit app can build
        # dropdowns dynamically without hardcoding them.
        "category_values": {
            col: sorted(X[col].dropna().unique().tolist())
            for col in categorical_features
        },
    },
    MODEL_OUTPUT_PATH,
)
print(f"\nModel saved to {MODEL_OUTPUT_PATH}")
