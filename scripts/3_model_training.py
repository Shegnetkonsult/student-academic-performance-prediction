"""
3_model_training.py
-------------------
Trains classification models for student academic performance prediction.
Saves trained models and feature schema for web inference.
"""

import os
import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier


# ===============================
# PATHS
# ===============================
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

DATA_PATH = os.path.join(BASE_DIR, "data", "processed", "merged_dataset.csv")
MODEL_DIR = os.path.join(BASE_DIR, "models")

os.makedirs(MODEL_DIR, exist_ok=True)


# ===============================
# LOAD DATA
# ===============================
df = pd.read_csv(DATA_PATH)

if "pass_fail" not in df.columns:
    raise ValueError("Target column 'pass_fail' not found in dataset.")


# ===============================
# TARGET VARIABLE
# ===============================
y = df["pass_fail"]

# Ensure binary labels
y = y.astype(int)


# ===============================
# FEATURE PREPARATION
# ===============================
X = df.drop(columns=["pass_fail"], errors="ignore")

# Remove identifier / leakage columns (CRITICAL)
NON_FEATURE_COLUMNS = [
    "student_id",
    "Student_ID",
    "matric_number",
    "reg_no",
    "application_id",
    "applicant_id"
]

X = X.drop(columns=[c for c in NON_FEATURE_COLUMNS if c in X.columns])

# One-hot encode categorical features
X = pd.get_dummies(X, drop_first=True)


# ===============================
# SAVE FEATURE SCHEMA (FOR FLASK)
# ===============================
feature_columns_path = os.path.join(MODEL_DIR, "feature_columns.pkl")
joblib.dump(X.columns.tolist(), feature_columns_path)


# ===============================
# TRAIN / TEST SPLIT
# ===============================
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)


# ===============================
# MODELS TO TRAIN
# ===============================
models = {
    "logistic": LogisticRegression(max_iter=1000, solver="lbfgs"),
    "random_forest": RandomForestClassifier(
        n_estimators=200,
        random_state=42
    ),
    "gradient_boosting": GradientBoostingClassifier(
        random_state=42
    )
}


# ===============================
# TRAIN & SAVE MODELS
# ===============================
for name, model in models.items():
    print(f"Training {name} model...")
    model.fit(X_train, y_train)

    model_path = os.path.join(MODEL_DIR, f"{name}_model.pkl")
    joblib.dump(model, model_path)

print("\nAll models trained successfully.")
print(f"Feature schema saved to: {feature_columns_path}")
