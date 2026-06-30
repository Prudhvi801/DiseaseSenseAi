import geopandas as gpd
from pathlib import Path

# Project root
ROOT = Path(__file__).resolve().parents[1]

# Load ward boundaries
ward_file = ROOT / "data" / "raw" / "wards" / "BBMP.geojson"

wards = gpd.read_file(ward_file)

print("=" * 50)
print("DiseaseSense AI - Ward Loader")
print("=" * 50)

print(f"\nTotal Wards : {len(wards)}")

print("\nColumns:")
print(wards.columns.tolist())

print("\nCoordinate Reference System (CRS):")
print(wards.crs)

print("\nFirst 10 Wards:")
print(wards[["KGISWardNo", "KGISWardName"]].head(10))