
import pandas as pd
import numpy as np

# Load dataset
df = pd.read_csv("cough_features.csv")

print("========== DATASET QUALITY CHECK ==========")

# 1. Dataset size
print("\n1. DATASET SIZE")
print("Total recordings:", len(df))
print("Total columns:", len(df.columns))

# 2. Label distribution
print("\n2. LABEL DISTRIBUTION")
print(df["label"].value_counts())

# 3. Missing values
print("\n3. MISSING VALUES")
print("Total missing values:", df.isnull().sum().sum())

if df.isnull().sum().sum() > 0:
    print(df.isnull().sum()[df.isnull().sum() > 0])

# 4. Duplicate recordings
print("\n4. DUPLICATE RECORDINGS")
print("Duplicate filenames:", df["filename"].duplicated().sum())

# 5. Duplicate feature rows
feature_columns = df.drop(
    columns=["filename", "label"]
)

print(
    "Duplicate feature rows:",
    feature_columns.duplicated().sum()
)

# 6. Invalid numerical values
print("\n5. INVALID FEATURE VALUES")

numeric_values = feature_columns.to_numpy()

print("Infinite values:", np.isinf(numeric_values).sum())
print("NaN values:", np.isnan(numeric_values).sum())

# 7. Feature ranges
print("\n6. FEATURE VALUE RANGES")

print(feature_columns.describe().loc[["min", "max"]].T)

# 8. Feature averages by category
print("\n7. AVERAGE FEATURES BY CATEGORY")

print(
    df.groupby("label")[feature_columns.columns].mean().round(3)
)

# Final result
print("\n========== CHECK COMPLETED ==========")
