from pathlib import Path

import pandas as pd

import joblib

from xgboost import XGBRegressor

from sklearn.model_selection import (
    train_test_split,
    GridSearchCV
)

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
print("DiseaseSense AI - Hyperparameter Tuning")
print("="*60)

print("\nDataset Shape")

print(df.shape)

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
print("\nEncoded Features")

print(X.columns.tolist())

X_train, X_test, y_train, y_test = train_test_split(

    X,

    y,

    test_size=0.20,

    random_state=42

)

xgb = XGBRegressor(

    objective="reg:squarederror",

    random_state=42

)

param_grid = {

    "n_estimators":[
        100,
        200,
        300
    ],

    "max_depth":[
        3,
        5,
        7
    ],

    "learning_rate":[
        0.01,
        0.05,
        0.1
    ],

    "subsample":[
        0.8,
        1.0
    ],

    "colsample_bytree":[
        0.8,
        1.0
    ]

}

grid = GridSearchCV(

    estimator=xgb,

    param_grid=param_grid,

    scoring="r2",

    cv=5,

    n_jobs=-1,

    verbose=2

)

print("\nSearching Best Parameters...")

grid.fit(

    X_train,

    y_train

)

print("\nBest Parameters")

print(grid.best_params_)

print("\nBest CV Score")

print(round(grid.best_score_,3))

best_model = grid.best_estimator_

predictions = best_model.predict(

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

joblib.dump(

    best_model,

    ROOT /

    "models" /

    "best_xgboost_tuned.pkl"

)

print("\nBest Tuned Model Saved Successfully")

