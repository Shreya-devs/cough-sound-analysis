
import pandas as pd
import numpy as np

df = pd.read_csv("cough_features.csv")

print("========== SILENT AUDIO CHECK ==========")

# Check RMS energy
print("\n1. RMS ENERGY CHECK")

print("Zero RMS mean:", (df["rms_mean"] == 0).sum())
print("Very low RMS mean:", (df["rms_mean"] < 0.001).sum())

# Check MFCC standard deviation
print("\n2. MFCC VARIATION CHECK")

mfcc_std_columns = [
    f"mfcc_std_{i}" for i in range(1, 14)
]

zero_mfcc = (df[mfcc_std_columns] == 0).all(axis=1)

print("Recordings with all MFCC std values zero:", zero_mfcc.sum())

# Check recordings with all-zero features
feature_columns = df.drop(
    columns=["filename", "label"]
)

all_zero = (feature_columns == 0).all(axis=1)

print("Recordings with all features zero:", all_zero.sum())

# Check results by category
print("\n3. CHECK BY CATEGORY")

for label in ["healthy", "symptomatic", "COVID-19"]:

    subset = df[df["label"] == label]

    print("\n", label)
    print("Zero RMS:", (subset["rms_mean"] == 0).sum())
    print("Very low RMS:", (subset["rms_mean"] < 0.001).sum())

print("\n========== CHECK COMPLETED ==========")
