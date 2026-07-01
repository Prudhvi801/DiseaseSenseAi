from pathlib import Path

import pandas as pd

import joblib

from sklearn.model_selection import train_test_split

from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)
ROOT = Path(__file__).resolve().parents[1]
print("="*60)
print("DiseaseSense AI - Classification V2")
print("="*60)

df = pd.read_csv(

    ROOT /
    "data" /
    "processed" /
    "engineered_dataset.csv"

)

print()

print("Dataset Shape")

print(df.shape)

def risk_level(cases):

    if cases < 20:

        return "Low"

    elif cases < 50:

        return "Medium"

    else:

        return "High"
df["Risk_Level"] = df["Dengue_Cases"].apply(risk_level)
X = df.drop(

    columns=[

        "Ward_ID",

        "Date",

        "Dengue_Cases",

        "Risk_Level"

    ]

)
y = df["Risk_Level"]

X = pd.get_dummies(

    X,

    columns=[

        "Season",

        "Rainfall_Category",

        "Temperature_Category"

    ],

    drop_first=True

)


joblib.dump(

    X.columns.tolist(),

    ROOT /
    "models" /
    "classifier_feature_columns.pkl"

)

X_train,\
X_test,\
y_train,\
y_test = train_test_split(

    X,

    y,

    test_size=0.20,

    random_state=42,

    stratify=y

)

model = RandomForestClassifier(

    n_estimators=200,

    random_state=42

)
model.fit(

    X_train,

    y_train

)

prediction = model.predict(

    X_test

)

accuracy = accuracy_score(

    y_test,

    prediction

)

precision = precision_score(

    y_test,

    prediction,

    average="weighted"

)

recall = recall_score(

    y_test,

    prediction,

    average="weighted"

)

f1 = f1_score(

    y_test,

    prediction,

    average="weighted"

)

cm = confusion_matrix(

    y_test,

    prediction

)

print()

print("Classification Report")

print(

    classification_report(

        y_test,

        prediction

    )

)

print()

print("Accuracy :", round(accuracy,3))

print("Precision :", round(precision,3))

print("Recall :", round(recall,3))

print("F1 Score :", round(f1,3))

print()

print("Confusion Matrix")

print(cm)

joblib.dump(

    model,

    ROOT /

    "models" /

    "risk_classifier.pkl"

)

print()

print("Random Forest Classifier Saved Successfully")

