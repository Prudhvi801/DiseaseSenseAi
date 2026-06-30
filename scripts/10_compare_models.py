from pathlib import Path

import pandas as pd

import numpy as np

from sklearn.model_selection import train_test_split

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

from sklearn.linear_model import LinearRegression

from sklearn.tree import DecisionTreeRegressor

from sklearn.ensemble import (
    RandomForestRegressor,
    GradientBoostingRegressor,
    ExtraTreesRegressor
)

ROOT = Path(__file__).resolve().parents[1]

df = pd.read_csv(
    ROOT/"data/processed/master_dataset.csv"
)

print("="*60)
print("DiseaseSense AI - Model Comparison")
print("="*60)

print()

print("Dataset Shape")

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

    test_size=0.20,

    random_state=42

)

models = {

    "Linear Regression":

        LinearRegression(),

    "Decision Tree":

        DecisionTreeRegressor(
            random_state=42
        ),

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
        )

}

results = []

for name, model in models.items():

    print()

    print("="*50)

    print(name)

    print("="*50)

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
    print("MAE :", round(mae,2))

    print("RMSE :", round(rmse,2))

    print("R² :", round(r2,3))


    results.append({

        "Model":name,

        "MAE":round(mae,2),

        "RMSE":round(rmse,2),

        "R2":round(r2,3)

    })


results_df = pd.DataFrame(

    results

)

results_df = results_df.sort_values(

    by="R2",

    ascending=False

)

print()

print("="*60)

print("FINAL MODEL COMPARISON")

print("="*60)

print(results_df)

results_df.to_csv(

    ROOT/"outputs"/"model_comparison.csv",

    index=False

)

best_model = results_df.iloc[0]

print()

print("Best Model")

print(best_model)

