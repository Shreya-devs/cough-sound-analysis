
import pandas as pd
import numpy as np

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix
)

# 1. Load dataset
df = pd.read_csv("cough_features_improved.csv")

# 2. Remove silent recordings
df = df[df["rms_mean"] >= 0.001].copy()

# 3. Convert labels into binary classes
df["label"] = df["label"].replace({
    "COVID-19": "symptomatic"
})

# 4. Separate features and labels
X = df.drop(columns=["filename", "label"])

y = df["label"].map({
    "healthy": 0,
    "symptomatic": 1
})

# 5. Same 60/20/20 split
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

# 6. Use the same best parameters for both models
common_params = {
    "n_estimators": 300,
    "max_depth": 15,
    "min_samples_split": 5,
    "min_samples_leaf": 2,
    "max_features": "log2",
    "random_state": 42,
    "n_jobs": -1
}

models = {
    "Without class weighting": RandomForestClassifier(
        **common_params,
        class_weight=None
    ),

    "With class weighting": RandomForestClassifier(
        **common_params,
        class_weight="balanced"
    )
}

results = []

# 7. Train and evaluate both models
for name, model in models.items():

    print("\n" + "=" * 55)
    print(name.upper())
    print("=" * 55)

    model.fit(X_train, y_train)

    # Validation probabilities
    val_prob = model.predict_proba(X_val)[:, 1]

    # Select threshold using validation data
    best_threshold = 0.50
    best_score = -1

    for threshold in np.arange(0.20, 0.81, 0.01):

        val_pred = (val_prob >= threshold).astype(int)

        score = balanced_accuracy_score(
            y_val,
            val_pred
        )

        if score > best_score:
            best_score = score
            best_threshold = threshold

    # Final test evaluation
    test_prob = model.predict_proba(X_test)[:, 1]

    test_pred = (
        test_prob >= best_threshold
    ).astype(int)

    accuracy = accuracy_score(y_test, test_pred)

    balanced_acc = balanced_accuracy_score(
        y_test,
        test_pred
    )

    print("Best threshold:", round(best_threshold, 2))
    print("Validation balanced accuracy:",
          round(best_score * 100, 2), "%")

    print("Test accuracy:", round(accuracy * 100, 2), "%")
    print("Test balanced accuracy:",
          round(balanced_acc * 100, 2), "%")

    print("\nCLASSIFICATION REPORT:")
    print(classification_report(
        y_test,
        test_pred,
        labels=[0, 1],
        target_names=["healthy", "symptomatic"]
    ))

    print("CONFUSION MATRIX:")
    print(confusion_matrix(y_test, test_pred))

    results.append({
        "Model": name,
        "Threshold": best_threshold,
        "Accuracy": round(accuracy * 100, 2),
        "Balanced Accuracy": round(balanced_acc * 100, 2)
    })

# 8. Compare results
print("\n\nFINAL COMPARISON")
print("=" * 55)

results_df = pd.DataFrame(results)
print(results_df.to_string(index=False))

results_df.to_csv(
    "class_weight_comparison.csv",
    index=False
)

print("\nComparison saved successfully!")
