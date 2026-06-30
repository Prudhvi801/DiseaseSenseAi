from pathlib import Path

import pandas as pd

import joblib

from sklearn.model_selection import train_test_split

from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (

    accuracy_score,

    classification_report,

    confusion_matrix

)

ROOT = Path(__file__).resolve().parents[1]

df = pd.read_csv(

ROOT/"data/processed/master_dataset.csv"

)

print("="*60)

print("DiseaseSense AI - Classification")

print("="*60)

print()

print(df.shape)

def risk(cases):

    if cases<=20:

        return "Low"

    elif cases<=40:

        return "Medium"

    else:

        return "High"
    
df["Risk_Level"] = df["Dengue_Cases"].apply(

risk
)

print()

print("Risk Distribution")

print(

df["Risk_Level"].value_counts()

)

X=df[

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

y=df["Risk_Level"]

X=pd.get_dummies(

X,

columns=[

"Season",

"Rainfall_Category",

"Temperature_Category"

],

drop_first=True

)

X_train,X_test,y_train,y_test=train_test_split(

X,

y,

test_size=0.20,

random_state=42,

stratify=y

)

model=RandomForestClassifier(

n_estimators=300,

random_state=42

)

model.fit(

X_train,

y_train

)

predictions=model.predict(

X_test

)

accuracy=accuracy_score(

y_test,

predictions

)

print()

print("Accuracy")

print(

round(

accuracy,

3

)

)

print()

print(

classification_report(

y_test,

predictions

)

)

cm=confusion_matrix(

y_test,

predictions

)

print()

print(cm)

joblib.dump(

model,

ROOT/

"models"/

"risk_classifier.pkl"

)

print()

print("Classifier Saved")

results=pd.DataFrame(

{

"Actual":y_test,

"Predicted":predictions

}

)

results.to_csv(

ROOT/

"outputs"/

"classification_results.csv",

index=False

)