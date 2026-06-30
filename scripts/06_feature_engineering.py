from pathlib import Path
import pandas as pd


# Project root
ROOT = Path(__file__).resolve().parents[1]

# Load dengue dataset
df = pd.read_csv(
    ROOT / "data/raw/dengue/bengaluru_dengue_ward_dataset.csv"
)

print("=" * 60)
print("DiseaseSense AI - Feature Engineering")
print("=" * 60)

# Shape
print("\nShape:")
print(df.shape)

# Columns
print("\nColumns:")
print(df.columns.tolist())

# Data Types
print("\nData Types:")
print(df.dtypes)

# Missing Values
print("\nMissing Values:")
print(df.isnull().sum())

# -------------------------
# Convert Date Column
# -------------------------

df["Date"] = pd.to_datetime(df["Date"])

print("\nDate Conversion Successful!")

print("Date Data Type:")
print(df["Date"].dtype)

print("\nDate Range:")
print(df["Date"].min())
print(df["Date"].max())

# -------------------------
# Create Season Feature
# -------------------------

def get_season(month):

    if month in [12,1,2]:
        return "Winter"

    elif month in [3,4,5]:
        return "Summer"

    elif month in [6,7,8,9]:
        return "Monsoon"

    else:
        return "Post-Monsoon"

df["Season"] = df["Month"].apply(get_season)

print("\nSeason Distribution")

print(df["Season"].value_counts())

# -------------------------
# Environmental Risk Index
# -------------------------

df["Environmental_Risk"] = (

    df["Garbage_Complaints"]

    +

    df["Sanitation_Complaints"]

    +

    df["Waterlogging_Complaints"]

)

print("\nEnvironmental Risk")

print(df["Environmental_Risk"].describe())


# -------------------------
# Rainfall Category
# -------------------------

def rainfall_category(r):

    if r < 25:
        return "Low"

    elif r < 100:
        return "Moderate"

    else:
        return "Heavy"

df["Rainfall_Category"] = df["Rainfall_mm"].apply(rainfall_category)

print("\nRainfall Categories")

print(df["Rainfall_Category"].value_counts())

# -------------------------
# Temperature Category
# -------------------------

def temperature_category(t):

    if t < 25:
        return "Cool"

    elif t <= 30:
        return "Moderate"

    else:
        return "Hot"

df["Temperature_Category"] = df["Temperature_C"].apply(temperature_category)

print("\nTemperature Categories")

print(df["Temperature_Category"].value_counts())

# -------------------------
# Previous Month Cases
# -------------------------

df = df.sort_values(

    by=["Ward_ID","Date"]

)

df["Previous_Month_Cases"] = (

    df.groupby("Ward_ID")["Dengue_Cases"]

    .shift(1)

)

df["Previous_Month_Cases"] = (

    df["Previous_Month_Cases"]

    .fillna(0)

)


# -------------------------
# Growth Rate
# -------------------------

df["Growth_Rate"] = (

    df["Dengue_Cases"]

    -

    df["Previous_Month_Cases"]

)


# -------------------------
# Save Dataset
# -------------------------

output = ROOT / "data/processed/master_dataset.csv"

df.to_csv(

    output,

    index=False

)

print("\nMaster Dataset Saved!")

print(output)

print("\nFinal Shape")

print(df.shape)

print("\nColumns")

print(df.columns.tolist())