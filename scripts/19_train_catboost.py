from pathlib import Path

import pandas as pd

import joblib

import numpy as np

from catboost import CatBoostRegressor

from sklearn.model_selection import train_test_split

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

ROOT = Path(__file__).resolve().parents[1]

print("="*60)

print("DiseaseSense AI - CatBoost")

print("="*60)

df = pd.read_csv(

ROOT/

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


print("\nEncoded Columns")

print(X.columns.tolist())

X_train,X_test,y_train,y_test = train_test_split(

X,

y,

test_size=0.2,

random_state=42

)
model = CatBoostRegressor(

iterations=500,

learning_rate=0.05,

depth=6,

loss_function="RMSE",

random_seed=42,

verbose=False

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

rmse = np.sqrt(
    mean_squared_error(
        y_test,
        predictions
    )
)

r2 = r2_score(

y_test,

predictions

)

print("\nModel Performance")

print("MAE :", round(mae,2))

print("RMSE :", round(rmse,2))

print("R² :", round(r2,3))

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

joblib.dump(

model,

ROOT/

"models"/

"catboost_model.pkl"

)

print("\nCatBoost Model Saved Successfully")

