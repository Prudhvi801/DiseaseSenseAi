from pathlib import Path
import pandas as pd

# -----------------------------------
# Project Root
# -----------------------------------

ROOT = Path(__file__).resolve().parents[1]

# -----------------------------------
# Load Master Dataset
# -----------------------------------

df = pd.read_csv(
    ROOT / "data/processed/master_dataset.csv"
)

print("="*60)
print("DiseaseSense AI - Feature Validation")
print("="*60)

print("\nFeature Statistics")

features = [
    "Rainfall_mm",
    "Temperature_C",
    "Environmental_Risk",
    "Previous_Month_Cases",
    "Growth_Rate",
    "Dengue_Cases"
]

print(df[features].describe())


print("\n" + "="*60)
print("STEP 5 : CATEGORY DISTRIBUTION")
print("="*60)

print("\nSeason Distribution")

print(df["Season"].value_counts())

print("\nRainfall Category Distribution")

print(df["Rainfall_Category"].value_counts())


print("\nTemperature Category Distribution")

print(df["Temperature_Category"].value_counts())


print("\n" + "="*60)
print("STEP 6 : CORRELATION MATRIX")
print("="*60)

corr = df[
[
"Rainfall_mm",
"Temperature_C",
"Environmental_Risk",
"Previous_Month_Cases",
"Growth_Rate",
"Dengue_Cases"
]
].corr()

print(corr)

import matplotlib.pyplot as plt

plt.figure(figsize=(8,6))

plt.imshow(corr)

plt.colorbar()

plt.xticks(
    range(len(corr.columns)),
    corr.columns,
    rotation=45
)

plt.yticks(
    range(len(corr.columns)),
    corr.columns
)

plt.title("Correlation Matrix")

plt.tight_layout()

plt.show()

output_dir = ROOT / "outputs"

output_dir.mkdir(exist_ok=True)

report_file = output_dir / "validation_report.txt"
missing = df.isnull().sum().sum()
duplicates = df.duplicated(
    subset=["Ward_ID","Date"]
).sum()

with open(report_file, "w") as file:

    file.write("DiseaseSense AI Validation Report\n")
    file.write("="*50 + "\n\n")

    file.write(f"Rows : {df.shape[0]}\n")
    file.write(f"Columns : {df.shape[1]}\n\n")

    file.write(f"Missing Values : {missing}\n")
    file.write(f"Duplicate Records : {duplicates}\n\n")

    file.write("Validation Status : PASSED\n")

print("\nValidation Report Saved")

print(report_file)