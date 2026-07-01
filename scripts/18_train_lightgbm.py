from pathlib import Path

import pandas as pd

import joblib

from lightgbm import LGBMRegressor

from sklearn.model_selection import train_test_split

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

ROOT = Path(__file__).resolve().parents[1]

df = pd.read_csv(

    ROOT /

    "data/processed/engineered_dataset.csv"

)

print("="*60)
print("DiseaseSense AI - LightGBM")
print("="*60)

print("\nDataset Shape")

print(df.shape)

y = df["Dengue_Cases"]

X = df.drop(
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

print("\nFeature Matrix Shape")

print(X.shape)

print("\nEncoded Columns")

print(X.columns.tolist())

X_train, X_test, y_train, y_test = train_test_split(

    X,

    y,

    test_size=0.20,

    random_state=42

)

model = LGBMRegressor(

    n_estimators=200,

    learning_rate=0.05,

    max_depth=5,

    random_state=42

)

model.fit(

    X_train,

    y_train

)

print("\nLightGBM Trained Successfully")


predictions = model.predict(

    X_test

)
mae = mean_absolute_error(

    y_test,

    predictions

)

rmse = mean_squared_error(

    y_test,

    predictions

) ** 0.5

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

importance.to_csv(

    ROOT /

    "outputs/lightgbm_feature_importance.csv",

    index=False

)

joblib.dump(

    model,

    ROOT /

    "models/lightgbm_model.pkl"

)

print("\nLightGBM Model Saved Successfully")