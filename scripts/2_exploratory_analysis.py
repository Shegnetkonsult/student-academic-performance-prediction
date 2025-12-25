import pandas as pd

df = pd.read_csv("../data/processed/merged_dataset.csv")

# Descriptive statistics
desc = df.describe()
desc.to_csv("../outputs/descriptive_statistics.csv")

# Frequency tables for categorical variables
freq_tables = {}
categorical_cols = ["Gender", "Study_Time", "Internet_Access", "pass_fail"]

for col in categorical_cols:
    freq_tables[col] = df[col].value_counts()

freq_df = pd.concat(freq_tables, axis=1)
freq_df.to_csv("../outputs/frequency_tables.csv")

# Correlation matrix
correlation = df.corr(numeric_only=True)
correlation.to_csv("../outputs/correlation_matrix.csv")

print("Exploratory data analysis completed.")
