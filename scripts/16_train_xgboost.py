import pandas as pd

import joblib

from pathlib import Path

from sklearn.model_selection import train_test_split

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

from xgboost import XGBRegressor

ROOT = Path(__file__).resolve().parents[1]
print("="*60)

print("DiseaseSense AI - XGBoost Training")

print("="*60)

df = pd.read_csv(

ROOT /

"data/processed/engineered_dataset.csv"

)
print("\nColumns in Dataset\n")
print(df.columns.tolist())

print()

print("Dataset Shape")

print(df.shape)

X = df.drop(
    columns=[
        "Dengue_Cases",
        "Ward_ID",
        "Date"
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
print()

print("Feature Matrix Shape")
print(X.shape)

print()

print("Encoded Columns")

print(X.columns.tolist())


y = df["Dengue_Cases"]
X_train, X_test, y_train, y_test = train_test_split(

X,

y,

test_size=0.2,

random_state=42

)

model = XGBRegressor(

n_estimators=500,

learning_rate=0.05,

max_depth=6,

subsample=0.8,

colsample_bytree=0.8,

random_state=42

)


model.fit(

X_train,

y_train

)

predictions = model.predict(

X_test

)

mae = mean_absolute_error(

y_test,

predictions

)

import numpy as np

mse = mean_squared_error(
    y_test,
    predictions
)

rmse = np.sqrt(mse)

r2 = r2_score(

y_test,

predictions

)

print()

print("MAE :", round(mae,2))

print("RMSE :", round(rmse,2))

print("R² :", round(r2,3))

joblib.dump(

model,

ROOT /

"models/best_xgboost_model.pkl"

)

model = joblib.load(

ROOT /

"models/best_xgboost_model.pkl"

)


importance = pd.DataFrame({
    "Feature": X.columns,
    "Importance": model.feature_importances_
})

importance = importance.sort_values(
    by="Importance",
    ascending=False
)

print("\nFeature Importance")
print(importance)