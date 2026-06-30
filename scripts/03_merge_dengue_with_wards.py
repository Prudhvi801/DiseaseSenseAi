from pathlib import Path

import pandas as pd
import geopandas as gpd

ROOT = Path(__file__).resolve().parents[1]

# -------------------------
# Load datasets
# -------------------------

wards = gpd.read_file(
    ROOT /
    "data/raw/wards/BBMP.geojson"
)

dengue = pd.read_csv(
    ROOT /
    "data/raw/dengue/bengaluru_dengue_ward_dataset.csv"
)

# -------------------------
# Average dengue per ward
# -------------------------

avg_cases = (
    dengue
    .groupby("Ward_ID")["Dengue_Cases"]
    .mean()
    .reset_index()
)

print(avg_cases.head())

# -------------------------
# Create temporary ward number
# -------------------------

avg_cases["KGISWardNo"] = (
    avg_cases["Ward_ID"]
    .str.replace("Ward_", "")
    .astype(int)
)
print("\nBefore Conversion")
print("------------------")

print("GeoJSON dtype:")
print(wards["KGISWardNo"].dtype)

print("CSV dtype:")
print(avg_cases["KGISWardNo"].dtype)


# -------------------------
# Convert GeoJSON ward numbers
# -------------------------

wards["KGISWardNo"] = (
    wards["KGISWardNo"]
    .astype(str)
    .str.strip()
)

wards["KGISWardNo"] = pd.to_numeric(
    wards["KGISWardNo"],
    errors="coerce"
)

print("\nAfter Conversion")
print("------------------")

print("GeoJSON dtype:")
print(wards["KGISWardNo"].dtype)

print("CSV dtype:")
print(avg_cases["KGISWardNo"].dtype)
# -------------------------
# Merge
# -------------------------

merged = wards.merge(
    avg_cases,
    on="KGISWardNo",
    how="left"
)

print()

print("Merged Shape")

print(merged.shape)

print()

print(
    merged[
        [
            "KGISWardNo",
            "KGISWardName",
            "Dengue_Cases"
        ]
    ].head(20)
)

# -------------------------
# Save merged dataset
# -------------------------

output_file = ROOT / "data" / "interim" / "merged_wards.geojson"

merged.to_file(
    output_file,
    driver="GeoJSON"
)

print("\nMerged GeoJSON saved successfully!")

print(output_file)