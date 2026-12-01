
import pandas as pd

# STEP 1: LOAD DATASET

df = pd.read_csv("cough_features.csv")

# STEP 2: DISPLAY DATASET INFORMATION

print("\nDATASET INFORMATION")

print("Total recordings:", len(df))
print("Total columns:", len(df.columns))

# STEP 3: CHECK LABEL DISTRIBUTION

print("\nLABEL DISTRIBUTION")

print(df["label"].value_counts())

# STEP 4: CHECK MISSING VALUES

print("\nMISSING VALUES")

print(df.isnull().sum().sum())

# STEP 5: DISPLAY FIRST FIVE RECORDINGS

print("\nFIRST FIVE RECORDINGS")

print(df.head())

# STEP 6: DISPLAY FINAL RESULT

print("\nDATASET CHECK COMPLETED!")
