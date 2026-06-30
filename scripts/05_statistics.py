from pathlib import Path

import geopandas as gpd

ROOT = Path(__file__).resolve().parents[1]

merged = gpd.read_file(
    ROOT /
    "data/interim/merged_wards.geojson"
)

print("="*60)
print("DiseaseSense AI Statistics")
print("="*60)

print("\nHighest Average Cases")

highest = merged.nlargest(
    10,
    "Dengue_Cases"
)

print(
    highest[
        [
            "KGISWardName",
            "Dengue_Cases"
        ]
    ]
)

print("\nLowest Average Cases")

lowest = merged.nsmallest(
    10,
    "Dengue_Cases"
)

print(
    lowest[
        [
            "KGISWardName",
            "Dengue_Cases"
        ]
    ]
)

print("\nOverall Average")

print(
    merged["Dengue_Cases"].mean()
)