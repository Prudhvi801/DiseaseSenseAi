import pandas as pd
import numpy as np
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

print("=" * 60)
print("DiseaseSense AI - Feature Engineering")
print("=" * 60)

# Load dataset
df = pd.read_csv(
    ROOT / "data" / "processed" / "master_dataset.csv"
)

print("\nOriginal Dataset Shape")
print(df.shape)

# ==============================
# Interaction Features
# ==============================

df["Rainfall_Temperature"] = (
    df["Rainfall_mm"] * df["Temperature_C"]
)

df["Rainfall_Risk"] = (
    df["Rainfall_mm"] * df["Environmental_Risk"]
)


df["Rainfall_per_Risk"] = (
    df["Rainfall_mm"] / (df["Environmental_Risk"] + 1)
)

df["Temperature_Risk"] = (
    df["Temperature_C"] * df["Environmental_Risk"]
)

# ==============================
# Polynomial Features
# ==============================

df["Rainfall_Squared"] = (
    df["Rainfall_mm"] ** 2
)

df["Temperature_Squared"] = (
    df["Temperature_C"] ** 2
)


# ==============================
# Log Feature
# ==============================

df["Log_Rainfall"] = np.log1p(
    df["Rainfall_mm"]
)

print("\nNew Dataset Shape")
print(df.shape)

# Save
output_path = ROOT / "data" / "processed" / "engineered_dataset.csv"
df.to_csv(output_path, index=False)

print("\nEngineered dataset saved successfully.")
print(output_path)
print(df.columns.tolist())