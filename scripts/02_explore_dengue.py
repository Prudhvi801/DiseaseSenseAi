from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]

dengue_file = ROOT / "data" / "raw" / "dengue" / "bengaluru_dengue_ward_dataset.csv"

df = pd.read_csv("C:/Users/dommi/OneDrive/Desktop/DiseaseSenseAi/scripts/bengaluru_dengue_ward_dataset.csv")

print("=" * 60)
print("DiseaseSense AI - Dengue Dataset Exploration")
print("=" * 60)

print("\nShape")
print(df.shape)

print("\nColumns")
print(df.columns.tolist())

print("\nData Types")
print(df.dtypes)

print("\nFirst 5 Rows")
print(df.head())

print("\nMissing Values")
print(df.isnull().sum())

print("\nUnique Wards")
print(df["Ward_ID"].nunique())

print("\nDate Range")
print(df["Date"].min())
print(df["Date"].max())

print("\nSummary Statistics")
print(df.describe())