from pathlib import Path

import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.model_selection import GridSearchCV

from sklearn.ensemble import RandomForestRegressor

ROOT = Path(__file__).resolve().parents[1]

df = pd.read_csv(
    ROOT / "data/processed/master_dataset.csv"
)

print("=" * 60)
print("DiseaseSense AI - Hyperparameter Tuning")
print("=" * 60)

print("\nDataset Shape")
print(df.shape)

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

X = pd.get_dummies(
    X,
    columns=[
        "Season",
        "Rainfall_Category",
        "Temperature_Category"
    ],
    drop_first=True
)

X_train, X_test, y_train, y_test = train_test_split(

    X,

    y,

    test_size=0.2,

    random_state=42
)

param_grid = {

    "n_estimators":[100,200,300],

    "max_depth":[10,20,30,None],

    "min_samples_split":[2,5,10],

    "min_samples_leaf":[1,2,4]

}

grid = GridSearchCV(

    estimator=RandomForestRegressor(random_state=42),

    param_grid=param_grid,

    cv=5,

    scoring="r2",

    n_jobs=-1,

    verbose=2

)

grid.fit(

    X_train,

    y_train

)

print("\nBest Parameters")

print(grid.best_params_)

print("\nBest Cross Validation Score")

print(grid.best_score_)

import joblib

joblib.dump(

    grid.best_estimator_,

    ROOT/"models"/"best_regression_model.pkl"

)

print("\nBest Model Saved")

