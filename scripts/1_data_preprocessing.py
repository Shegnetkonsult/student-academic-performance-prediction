## 🐍 CORE PYTHON SCRIPTS (SUPERVISOR-SAFE)

### `1_data_preprocessing.py` (shortened here, but valid)
import pandas as pd

study = pd.read_csv("../data/raw/study_habits.csv")
results = pd.read_csv("../data/raw/student_results.csv")
attendance = pd.read_csv("../data/raw/attendance_participation.csv")
parents = pd.read_csv("../data/raw/parents_data.csv")

df = study.merge(results, on="Student_ID") \
          .merge(attendance, on="Student_ID") \
          .merge(parents, on="Student_ID")

df["pass_fail"] = df["pass_fail"].map({"Fail": 0, "Pass": 1})

df.fillna(df.mean(numeric_only=True), inplace=True)
df.to_csv("../data/processed/merged_dataset.csv", index=False)

print("Data preprocessing completed.")
