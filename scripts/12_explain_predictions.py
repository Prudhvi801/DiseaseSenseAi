from pathlib import Path

import pandas as pd

import joblib

import shap

import matplotlib.pyplot as plt
ROOT = Path(__file__).resolve().parents[1]

df = pd.read_csv(

ROOT/

"data/processed/master_dataset.csv"

)

print("="*60)

print("DiseaseSense AI - Explainable AI")

print("="*60)

print()

print(df.shape)

model = joblib.load(

ROOT/

"models"/

"best_regression_model.pkl"

)

print()

print("Model Loaded Successfully")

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

X = pd.get_dummies(
    X,
    columns=[
        "Season",
        "Rainfall_Category",
        "Temperature_Category"
    ],
    drop_first=True
)

# Convert all columns to numeric
X = X.astype(float)


print("="*60)
print("Data Types")
print("="*60)

print(X.dtypes)
explainer = shap.Explainer(model, X)

shap_values = explainer(X)

print()

print("SHAP Values Shape")

print(len(shap_values))

shap.summary_plot(

shap_values,

X,

show=False

)

plt.savefig(

ROOT/

"outputs"/

"shap_summary.png",

dpi=300,

bbox_inches="tight"

)

plt.close()

shap.summary_plot(

shap_values,

X,

plot_type="bar",

show=False

)

plt.savefig(

ROOT/

"outputs"/

"feature_importance.png",

dpi=300,

bbox_inches="tight"

)

plt.close()

sample = X.iloc[[0]]

sample_shap = explainer.shap_values(

sample

)

shap.force_plot(

explainer.expected_value,

sample_shap,

sample,

matplotlib=True,

show=False

)

plt.savefig(

ROOT/

"outputs"/

"sample_explanation.png",

dpi=300,

bbox_inches="tight"

)

plt.close()

importance = pd.DataFrame({
    "Feature": X.columns,
    "SHAP": sample_shap[0]
})

importance["Abs_SHAP"] = importance["SHAP"].abs()

importance = importance.sort_values(
    by="Abs_SHAP",
    ascending=False
)

print(importance[["Feature", "SHAP"]])

print()

print(

importance.head(10)

)

importance.to_csv(

ROOT/

"outputs"/

"sample_shap_values.csv",

index=False

)

with open(

ROOT/

"outputs"/

"shap_report.txt",

"w"

) as file:

    file.write(

"DiseaseSense AI Explainability Report\n\n"

)

    file.write(

"Top Influential Features\n"

)

    file.write(

importance.to_string()

)
    
