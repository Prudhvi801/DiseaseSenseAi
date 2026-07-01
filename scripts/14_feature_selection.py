import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
from sklearn.ensemble import RandomForestRegressor

ROOT = Path(__file__).resolve().parents[1]

print("=" * 60)
print("DiseaseSense AI - Feature Selection")
print("=" * 60)

# Load dataset
df = pd.read_csv(ROOT / "data" / "processed" / "master_dataset.csv")

print("\nDataset Shape")
print(df.shape)

# Features
X = df[
    [
        "Rainfall_mm",
        "Temperature_C",
        "Environmental_Risk",
        "Previous_Month_Cases",
        "Season",
        "Rainfall_Category",
        "Temperature_Category",
    ]
]

# Target
y = df["Dengue_Cases"]

# One-hot encoding
X = pd.get_dummies(
    X,
    columns=[
        "Season",
        "Rainfall_Category",
        "Temperature_Category",
    ],
    drop_first=True,
)

# Train model
model = RandomForestRegressor(random_state=42)
model.fit(X, y)

# Feature importance
feature_df = pd.DataFrame(
    {
        "Feature": X.columns,
        "Importance": model.feature_importances_,
    }
)

feature_df = feature_df.sort_values(
    by="Importance",
    ascending=False,
)

print("\nFeature Importance")
print(feature_df)

# Save results
feature_df.to_csv(
    ROOT / "outputs" / "feature_importance.csv",
    index=False,
)

# Plot
plt.figure(figsize=(10, 6))
plt.barh(feature_df["Feature"], feature_df["Importance"])
plt.gca().invert_yaxis()
plt.xlabel("Importance")
plt.title("Random Forest Feature Importance")
plt.tight_layout()
plt.show()

print("\nFeature importance saved successfully.")