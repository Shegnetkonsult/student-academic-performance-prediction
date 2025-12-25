"""
4_model_evaluation.py
---------------------
Evaluates trained classification models on student academic performance data.
Computes standard classification metrics and saves results.
"""

import os
import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix
)


# ===============================
# PATHS
# ===============================
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

DATA_PATH = os.path.join(BASE_DIR, "data", "processed", "merged_dataset.csv")
MODEL_DIR = os.path.join(BASE_DIR, "models")
OUTPUT_DIR = os.path.join(BASE_DIR, "outputs")

os.makedirs(OUTPUT_DIR, exist_ok=True)


# ===============================
# LOAD DATA
# ===============================
df = pd.read_csv(DATA_PATH)

if "pass_fail" not in df.columns:
    raise ValueError("Target column 'pass_fail' not found in dataset.")

y = df["pass_fail"].astype(int)
X = df.drop(columns=["pass_fail"], errors="ignore")


# ===============================
# REMOVE NON-FEATURE COLUMNS
# ===============================
NON_FEATURE_COLUMNS = [
    "student_id",
    "Student_ID",
    "matric_number",
    "reg_no",
    "application_id",
    "applicant_id"
]

X = X.drop(columns=[c for c in NON_FEATURE_COLUMNS if c in X.columns])


# ===============================
# ENCODE FEATURES
# ===============================
X = pd.get_dummies(X, drop_first=True)


# ===============================
# ALIGN FEATURES WITH TRAINING
# ===============================
feature_columns = joblib.load(os.path.join(MODEL_DIR, "feature_columns.pkl"))
X = X.reindex(columns=feature_columns, fill_value=0)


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
# LOAD MODELS
# ===============================
model_files = {
    "Logistic Regression": "logistic_model.pkl",
    "Random Forest": "random_forest_model.pkl",
    "Gradient Boosting": "gradient_boosting_model.pkl"
}


results = []


# ===============================
# EVALUATE MODELS
# ===============================
for model_name, filename in model_files.items():
    model_path = os.path.join(MODEL_DIR, filename)

    if not os.path.exists(model_path):
        print(f"Model not found: {filename}")
        continue

    model = joblib.load(model_path)
    y_pred = model.predict(X_test)

    metrics = {
        "Model": model_name,
        "Accuracy": accuracy_score(y_test, y_pred),
        "Precision": precision_score(y_test, y_pred, zero_division=0),
        "Recall": recall_score(y_test, y_pred, zero_division=0),
        "F1_Score": f1_score(y_test, y_pred, zero_division=0),
        "Confusion_Matrix": confusion_matrix(y_test, y_pred).tolist()
    }

    results.append(metrics)

    # Print classification report
    print(f"\n=== {model_name} ===")
    print(classification_report(y_test, y_pred, target_names=["Fail", "Pass"]))


# ===============================
# SAVE RESULTS
# ===============================
results_df = pd.DataFrame(results)
results_path = os.path.join(OUTPUT_DIR, "model_evaluation_results.csv")
results_df.to_csv(results_path, index=False)

print("\nEvaluation completed successfully.")
print(f"Results saved to: {results_path}")
