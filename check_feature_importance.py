
import joblib
import pandas as pd
import matplotlib.pyplot as plt

# Load your existing trained model
model = joblib.load("cough_random_forest_model.pkl")

# Load your existing dataset
df = pd.read_csv("cough_features_improved.csv")

# Get the exact feature names used during training
feature_names = model.feature_names_in_

# Get feature importance
importance = model.feature_importances_

# Create a table
importance_df = pd.DataFrame({
    "Feature": feature_names,
    "Importance": importance
})

# Sort from highest to lowest
importance_df = importance_df.sort_values(
    by="Importance",
    ascending=False
)

print("\nTOP 20 IMPORTANT FEATURES")
print("=========================")
print(importance_df.head(20).to_string(index=False))

# Save results
importance_df.to_csv(
    "feature_importance.csv",
    index=False
)

# Plot top 20 features
top_features = importance_df.head(20).sort_values(
    by="Importance"
)

plt.figure(figsize=(10, 7))
plt.barh(
    top_features["Feature"],
    top_features["Importance"]
)

plt.xlabel("Importance")
plt.title("Top 20 Random Forest Features")
plt.tight_layout()

plt.savefig("feature_importance.png")
plt.show()

print("\nFeature importance analysis completed!")
