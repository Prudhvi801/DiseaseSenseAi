from pathlib import Path

import pandas as pd

import numpy as np

import joblib
ROOT = Path(__file__).resolve().parents[1]
regression_model = joblib.load(

ROOT/

"models"/

"best_regression_model.pkl"

)
classification_model = joblib.load(

ROOT/

"models"/

"risk_classifier.pkl"

)

print("="*60)

print("DiseaseSense AI Prediction Pipeline")

print("="*60)

print()

print("Models Loaded Successfully")

new_data = {

"Rainfall_mm":[220],

"Temperature_C":[28],

"Environmental_Risk":[520],

"Previous_Month_Cases":[45],

"Season":["Monsoon"],

"Rainfall_Category":["Heavy"],

"Temperature_Category":["Moderate"]

}

new_df = pd.DataFrame(new_data)

print()

print("New Input")

print(new_df)

new_df = pd.get_dummies(

new_df,

columns=[

"Season",

"Rainfall_Category",

"Temperature_Category"

],

drop_first=True

)

master = pd.read_csv(

ROOT/

"data/processed/master_dataset.csv"

)

train_X = master[

[

"Rainfall_mm",

"Temperature_C",

"Environmental_Risk",

"Previous_Month_Cases",

"Season",

"Rainfall_Category",

"Temperature_Category"

]

]

train_X = pd.get_dummies(

train_X,

columns=[

"Season",

"Rainfall_Category",

"Temperature_Category"

],

drop_first=True

)

new_df = new_df.reindex(

columns=train_X.columns,

fill_value=0

)

print()

print("Prepared Input")

print(new_df)

predicted_cases = regression_model.predict(

new_df

)

print()

print("Predicted Cases")

print(round(predicted_cases[0],2))

predicted_risk = classification_model.predict(

new_df

)
print()

print("Predicted Risk")

print(predicted_risk[0])

probabilities = classification_model.predict_proba(

new_df

)

classes = classification_model.classes_

print()

print("Risk Probabilities")

for label,prob in zip(classes,probabilities[0]):

    print(label,"=",round(prob*100,2),"%")

recommendations = {

    "High":[
        "Immediate Fogging",
        "Deploy Mobile Clinics",
        "Increase Platelet Stock",
        "Daily Surveillance",
        "SMS Alerts",
        "Larvicide Campaign"
    ],

    "Medium":[
        "Weekly Monitoring",
        "Community Awareness",
        "Drainage Inspection",
        "Larval Survey"
    ],

    "Low":[
        "Routine Monitoring",
        "Monthly Inspection",
        "Preventive Awareness"
    ]

}

print()
print("="*60)
print("Recommendation")
print("="*60)

for item in recommendations[predicted_risk[0]]:
    print("•", item)

result = pd.DataFrame({

"Predicted_Cases":[round(predicted_cases[0],2)],

"Predicted_Risk":[predicted_risk[0]]

})

result.to_csv(

ROOT/

"outputs"/

"live_prediction.csv",

index=False

)

print()

print("Prediction Saved")

print(

ROOT/

"outputs"/

"live_prediction.csv"

)

