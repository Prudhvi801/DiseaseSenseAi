from pathlib import Path

import pandas as pd
import numpy as np
import joblib
import shap
import matplotlib.pyplot as plt

# ============================================================
# Project Root
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

print("=" * 60)
print("DiseaseSense AI - Explain Final Model")
print("=" * 60)

# ============================================================
# Load Dataset
# ============================================================

df = pd.read_csv(
    ROOT / "data/processed/engineered_dataset.csv"
)

print("\nDataset Shape")
print(df.shape)

# ============================================================
# Create Feature Matrix
# ============================================================

X = df.drop(
    columns=[
        "Ward_ID",
        "Date",
        "Dengue_Cases"
    ]
)

# ============================================================
# One Hot Encoding
# ============================================================

X = pd.get_dummies(
    X,
    columns=[
        "Season",
        "Rainfall_Category",
        "Temperature_Category"
    ],
    drop_first=True
)

print("\nFeature Matrix Shape")
print(X.shape)

print("\nEncoded Columns")
print(X.columns.tolist())

# ============================================================
# Convert Everything to Float
# ============================================================

X = X.astype(float)

# ============================================================
# Load Best Model
# ============================================================

model = joblib.load(
    ROOT / "models" / "best_final_model.pkl"
)

print("\nBest Model Loaded Successfully")

# ============================================================
# Create SHAP Explainer
# ============================================================

explainer = shap.TreeExplainer(model)

# ============================================================
# Calculate SHAP Values
# ============================================================

print("\nCalculating SHAP Values...")

shap_values = explainer.shap_values(X)

print("\nSHAP Values Shape")
print(np.array(shap_values).shape)

# ============================================================
# Global Feature Importance
# ============================================================

importance = pd.DataFrame({

    "Feature": X.columns,

    "SHAP": np.abs(shap_values).mean(axis=0)

})

importance = importance.sort_values(
    by="SHAP",
    ascending=False
)

print("\nGlobal SHAP Importance")

print(importance)

# ============================================================
# Save Importance CSV
# ============================================================

importance.to_csv(
    ROOT / "outputs" / "final_shap_importance.csv",
    index=False
)

print("\nFeature Importance Saved Successfully")

# ============================================================
# SHAP Summary Plot
# ============================================================

plt.figure()

shap.summary_plot(
    shap_values,
    X,
    show=False
)

plt.savefig(
    ROOT / "outputs" / "shap_summary.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()

print("Summary Plot Saved")

# ============================================================
# SHAP Bar Plot
# ============================================================

plt.figure()

shap.summary_plot(
    shap_values,
    X,
    plot_type="bar",
    show=False
)

plt.savefig(
    ROOT / "outputs" / "shap_bar.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()

print("Bar Plot Saved")

# ============================================================
# Waterfall Plot (First Prediction)
# ============================================================

print("\nGenerating Waterfall Plot")

waterfall = shap.Explanation(

    values=shap_values[0],

    base_values=explainer.expected_value,

    data=X.iloc[0],

    feature_names=X.columns

)

plt.figure()

shap.waterfall_plot(
    waterfall,
    show=False
)

plt.savefig(
    ROOT / "outputs" / "waterfall_plot.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()

print("Waterfall Plot Saved")

# ============================================================
# Finished
# ============================================================

print("\n" + "=" * 60)

print("Explainable AI Completed Successfully")

print("=" * 60)

print("\nFiles Generated:")

print(ROOT / "outputs" / "final_shap_importance.csv")

print(ROOT / "outputs" / "shap_summary.png")

print(ROOT / "outputs" / "shap_bar.png")

print(ROOT / "outputs" / "waterfall_plot.png")