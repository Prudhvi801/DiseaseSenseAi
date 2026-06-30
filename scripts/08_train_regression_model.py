from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]

df = pd.read_csv(
    ROOT / "data/processed/master_dataset.csv"
)

print("="*60)
print("DiseaseSense AI - Train Regression Model")
print("="*60)

print("\nDataset Shape")
print(df.shape)

print("\nColumns")
print(df.columns.tolist())

X = df[
[
"Rainfall_mm",
"Temperature_C",
"Environmental_Risk",
"Season",
"Rainfall_Category",
"Temperature_Category",
"Previous_Month_Cases"
]
]

y = df["Dengue_Cases"]

print("\nFeature Matrix Shape")
print(X.shape)

print("\nTarget Shape")
print(y.shape)


X = pd.get_dummies(
    X,
    columns=[
        "Season",
        "Rainfall_Category",
        "Temperature_Category"
    ],
    drop_first=True
)

print("\nEncoded Features")

print(X.columns.tolist())

from sklearn.model_selection import train_test_split

X_train,X_test,y_train,y_test = train_test_split(

    X,

    y,

    test_size=0.2,

    random_state=42

)

print("\nTraining Samples")

print(len(X_train))

print("\nTesting Samples")

print(len(X_test))

from sklearn.ensemble import RandomForestRegressor
model = RandomForestRegressor(

    n_estimators=200,

    random_state=42

)
model.fit(

    X_train,

    y_train

)

print("\nRandom Forest Trained Successfully")


predictions = model.predict(

    X_test

)

print("\nFirst 10 Predictions")

print(predictions[:10])

from sklearn.metrics import (

    mean_absolute_error,

    mean_squared_error,

    r2_score

)

import numpy as np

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

print(f"MAE : {mae:.2f}")

print(f"RMSE : {rmse:.2f}")

print(f"R² Score : {r2:.3f}")


importance = pd.DataFrame(

{

"Feature":X.columns,

"Importance":model.feature_importances_

}

)

importance = importance.sort_values(

"Importance",

ascending=False

)

print("\nFeature Importance")

print(importance)

import joblib

model_path = ROOT / "models"

model_path.mkdir(exist_ok=True)

joblib.dump(

    model,

    model_path / "random_forest_model.pkl"

)

print("\nModel Saved Successfully")



results = pd.DataFrame({

"Actual":y_test,

"Predicted":predictions

})

results.to_csv(

ROOT/"outputs"/"prediction_results.csv",

index=False

)

print("\nPrediction Results Saved")
