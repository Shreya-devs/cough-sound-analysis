
import pandas as pd
import numpy as np
import joblib

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix
)

# ==========================================
# 1. LOAD DATASET
# ==========================================

print("Loading dataset...")

df = pd.read_csv("cough_features_improved.csv")

df = df[df["rms_mean"] >= 0.001].copy()

df["label"] = df["label"].replace({
    "COVID-19": "symptomatic"
})

X = df.drop(columns=["filename", "label"])
y = df["label"]

print("Dataset loaded:", len(df))
print("\nClass distribution:")
print(y.value_counts())

# ==========================================
# 2. SPLIT DATA: 60% / 20% / 20%
# ==========================================

X_train, X_temp, y_train, y_temp = train_test_split(
    X, y,
    test_size=0.40,
    random_state=42,
    stratify=y
)

X_val, X_test, y_val, y_test = train_test_split(
    X_temp, y_temp,
    test_size=0.50,
    random_state=42,
    stratify=y_temp
)

print("\nTraining recordings:", len(X_train))
print("Validation recordings:", len(X_val))
print("Testing recordings:", len(X_test))

# ==========================================
# 3. FIND TOP 120 FEATURES
# ==========================================

print("\nCalculating feature importance...")

X_subtrain, X_importance, y_subtrain, y_importance = train_test_split(
    X_train,
    y_train,
    test_size=0.20,
    random_state=21,
    stratify=y_train
)

importance_model = RandomForestClassifier(
    n_estimators=300,
    max_depth=15,
    min_samples_split=5,
    min_samples_leaf=2,
    max_features="log2",
    class_weight=None,
    random_state=42,
    n_jobs=-1
)

importance_model.fit(X_subtrain, y_subtrain)

importance_result = permutation_importance(
    importance_model,
    X_importance,
    y_importance,
    n_repeats=5,
    random_state=42,
    scoring="balanced_accuracy",
    n_jobs=-1
)

importance_df = pd.DataFrame({
    "feature": X.columns,
    "importance": importance_result.importances_mean
})

importance_df = importance_df.sort_values(
    by="importance",
    ascending=False
)

selected_features = importance_df.head(120)["feature"].tolist()

print("Selected features:", len(selected_features))

# ==========================================
# 4. TRAIN FINAL CANDIDATE MODEL
# ==========================================

print("\nTraining final 120-feature model...")

final_model = RandomForestClassifier(
    n_estimators=300,
    max_depth=15,
    min_samples_split=5,
    min_samples_leaf=2,
    max_features="log2",
    class_weight=None,
    random_state=42,
    n_jobs=-1
)

final_model.fit(
    X_train[selected_features],
    y_train
)

# ==========================================
# 5. FIND BEST THRESHOLD USING VALIDATION DATA
# ==========================================

print("\nFinding best threshold...")

positive_index = list(final_model.classes_).index("symptomatic")

val_probabilities = final_model.predict_proba(
    X_val[selected_features]
)[:, positive_index]

best_threshold = 0
best_val_score = 0

for threshold in np.arange(0.30, 0.81, 0.01):

    val_predictions = np.where(
        val_probabilities >= threshold,
        "symptomatic",
        "healthy"
    )

    score = balanced_accuracy_score(
        y_val,
        val_predictions
    )

    if score > best_val_score:
        best_val_score = score
        best_threshold = threshold

print("\nBest threshold:", round(best_threshold, 2))
print("Validation balanced accuracy:",
      round(best_val_score * 100, 2), "%")

# ==========================================
# 6. FINAL TEST EVALUATION
# ==========================================

print("\n=========================================")
print("FINAL TEST RESULTS")
print("=========================================")

test_probabilities = final_model.predict_proba(
    X_test[selected_features]
)[:, positive_index]

test_predictions = np.where(
    test_probabilities >= best_threshold,
    "symptomatic",
    "healthy"
)

accuracy = accuracy_score(y_test, test_predictions)
balanced_accuracy = balanced_accuracy_score(
    y_test,
    test_predictions
)

print("\nTest accuracy:", round(accuracy * 100, 2), "%")

print(
    "Test balanced accuracy:",
    round(balanced_accuracy * 100, 2),
    "%"
)

print("\nClassification report:")
print(
    classification_report(
        y_test,
        test_predictions,
        labels=["healthy", "symptomatic"],
        zero_division=0
    )
)

print("\nConfusion matrix:")
print(
    confusion_matrix(
        y_test,
        test_predictions,
        labels=["healthy", "symptomatic"]
    )
)

# ==========================================
# 7. SAVE FINAL MODEL
# ==========================================

model_bundle = {
    "model": final_model,
    "features": selected_features,
    "threshold": best_threshold,
    "classes": list(final_model.classes_)
}

joblib.dump(
    model_bundle,
    "cough_final_model.pkl"
)

print("\n=========================================")
print("FINAL MODEL SAVED SUCCESSFULLY!")
print("File: cough_final_model.pkl")
print("Features: 120")
print("=========================================")
