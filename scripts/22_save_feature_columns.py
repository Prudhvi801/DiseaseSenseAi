import pandas as pd
import joblib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

master = pd.read_csv(
    ROOT / "data" / "processed" / "engineered_dataset.csv"
)

X = master.drop(
    columns=[
        "Ward_ID",
        "Date",
        "Dengue_Cases"
    ]
)

X = pd.get_dummies(
    X,
    columns=[
        "Season",
        "Rainfall_Category",
        "Temperature_Category"
    ],
    drop_first=True
)

joblib.dump(
    X.columns.tolist(),
    ROOT / "models" / "feature_columns.pkl"
)

print("Feature columns saved successfully.")