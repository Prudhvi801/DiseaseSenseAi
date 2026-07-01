from pathlib import Path

import pandas as pd

import numpy as np

import joblib

from sklearn.model_selection import train_test_split

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

from sklearn.ensemble import (
    RandomForestRegressor,
    GradientBoostingRegressor,
    ExtraTreesRegressor
)

from xgboost import XGBRegressor

from lightgbm import LGBMRegressor

from catboost import CatBoostRegressor

ROOT = Path(__file__).resolve().parents[1]

print("="*60)

print("DiseaseSense AI - Final Model Selection")

print("="*60)

df = pd.read_csv(
    ROOT /
    "data/processed/engineered_dataset.csv"
)

X = df.drop(
    columns=[
        "Ward_ID",
        "Date",
        "Dengue_Cases"
    ]
)

y = df["Dengue_Cases"]

X = pd.get_dummies(
    X,
    columns=[
        "Season",
        "Rainfall_Category",
        "Temperature_Category"
    ],
    drop_first=True
)


X_train,\
X_test,\
y_train,\
y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

models = {

"Random Forest":
RandomForestRegressor(
random_state=42
),

"Gradient Boosting":
GradientBoostingRegressor(
random_state=42
),

"Extra Trees":
ExtraTreesRegressor(
random_state=42
),

"XGBoost":
XGBRegressor(

random_state=42,

objective="reg:squarederror"

),

"LightGBM":
LGBMRegressor(
random_state=42
),

"CatBoost":
CatBoostRegressor(

verbose=False,

random_seed=42

)

}

results = []

for name, model in models.items():
    model.fit(
    X_train,
    y_train
    )
    prediction = model.predict(
        X_test
    )
    mae = mean_absolute_error(
        y_test,
        prediction
    )
    rmse = np.sqrt(
        mean_squared_error(
            y_test,
            prediction
        )
    )
    r2 = r2_score(
        y_test,
        prediction
    )

    results.append({

    "Model":name,

    "MAE":mae,

    "RMSE":rmse,

    "R2":r2

    })

comparison = pd.DataFrame(
    results
)

comparison = comparison.sort_values(
    by="R2",
    ascending=False
)

print()

print(comparison)

best_model_name = comparison.iloc[0]["Model"]

print()

print("Best Model")

print(best_model_name)


best_model = models[best_model_name]
joblib.dump(

best_model,

ROOT/

"models"/

"best_final_model.pkl"

)

