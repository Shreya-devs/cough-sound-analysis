
import pandas as pd
import numpy as np
import joblib

from sklearn.ensemble import RandomForestClassifier

from sklearn.model_selection import (
    train_test_split,
    RandomizedSearchCV,
    StratifiedKFold
)

from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix
)

# 1. Load dataset
df = pd.read_csv("cough_features_improved.csv")

print("Dataset loaded:", len(df))

# 2. Remove silent recordings
df = df[df["rms_mean"] >= 0.001].copy()

# 3. Convert into binary classes
df["label"] = df["label"].replace({
    "COVID-19": "symptomatic"
})

print("\nCLASS DISTRIBUTION:")
print(df["label"].value_counts())

# 4. Separate features and labels
X = df.drop(columns=["filename", "label"])

y = df["label"].map({
    "healthy": 0,
    "symptomatic": 1
})

print("\nTotal features:", X.shape[1])

# 5. Split into training, validation and testing
X_train, X_temp, y_train, y_temp = train_test_split(
    X,
    y,
    test_size=0.40,
    random_state=42,
    stratify=y
)

X_val, X_test, y_val, y_test = train_test_split(
    X_temp,
    y_temp,
    test_size=0.50,
    random_state=42,
    stratify=y_temp
)

print("\nDATA SPLIT:")
print("Training:", len(X_train))
print("Validation:", len(X_val))
print("Testing:", len(X_test))

# 6. Create Random Forest model
model = RandomForestClassifier(
    random_state=42,
    n_jobs=1
)

# 7. Parameters to test
parameter_grid = {
    "n_estimators": [200, 300, 400],
    "max_depth": [10, 15, 20, 25, None],
    "min_samples_split": [2, 5, 10],
    "min_samples_leaf": [1, 2, 4],
    "max_features": ["sqrt", "log2", 0.5],
    "class_weight": ["balanced", "balanced_subsample", None]
}

# 8. Cross-validation
cv = StratifiedKFold(
    n_splits=3,
    shuffle=True,
    random_state=42
)

search = RandomizedSearchCV(
    estimator=model,
    param_distributions=parameter_grid,
    n_iter=8,
    scoring="balanced_accuracy",
    cv=cv,
    verbose=1,
    random_state=42,
    n_jobs=-1
)

# 9. Train model
print("\nTraining improved Random Forest...")

search.fit(X_train, y_train)

best_model = search.best_estimator_

print("\nBEST CROSS-VALIDATION BALANCED ACCURACY:")
print(round(search.best_score_ * 100, 2), "%")

print("\nBEST PARAMETERS:")
print(search.best_params_)

# 10. Find the best threshold using validation data
val_probabilities = best_model.predict_proba(X_val)[:, 1]

best_threshold = 0.50
best_val_score = 0

for threshold in np.arange(0.20, 0.81, 0.01):

    val_predictions = (
        val_probabilities >= threshold
    ).astype(int)

    score = balanced_accuracy_score(
        y_val,
        val_predictions
    )

    if score > best_val_score:
        best_val_score = score
        best_threshold = threshold

print("\nVALIDATION RESULTS:")
print("Best threshold:", round(best_threshold, 2))
print(
    "Validation balanced accuracy:",
    round(best_val_score * 100, 2),
    "%"
)

# 11. Final testing using selected threshold
test_probabilities = best_model.predict_proba(X_test)[:, 1]

y_pred = (
    test_probabilities >= best_threshold
).astype(int)

accuracy = accuracy_score(y_test, y_pred)

balanced_accuracy = balanced_accuracy_score(
    y_test,
    y_pred
)

print("\nFINAL TEST RESULTS:")
print("Threshold:", round(best_threshold, 2))
print("Accuracy:", round(accuracy * 100, 2), "%")
print(
    "Balanced accuracy:",
    round(balanced_accuracy * 100, 2),
    "%"
)

print("\nCLASSIFICATION REPORT:")
print(
    classification_report(
        y_test,
        y_pred,
        labels=[0, 1],
        target_names=["healthy", "symptomatic"]
    )
)

print("\nCONFUSION MATRIX:")
print(confusion_matrix(y_test, y_pred))

# 12. Save improved model separately
joblib.dump(
    best_model,
    "cough_random_forest_v2_model.pkl"
)

joblib.dump(
    best_threshold,
    "cough_random_forest_v2_threshold.pkl"
)

print("\nImproved model saved successfully!")
