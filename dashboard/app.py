import streamlit as st
import pandas as pd
import joblib
from pathlib import Path
from datetime import datetime

ROOT = Path(__file__).resolve().parents[1]

# -----------------------------------------------------
# Load Models
# -----------------------------------------------------

regression_model = joblib.load(
    ROOT / "models" / "best_regression_model.pkl"
)

classification_model = joblib.load(
    ROOT / "models" / "risk_classifier.pkl"
)

# -----------------------------------------------------
# Streamlit Settings
# -----------------------------------------------------

st.set_page_config(
    page_title="DiseaseSense AI",
    page_icon="🦟",
    layout="wide"
)

st.title("🦟 DiseaseSense AI")
st.subheader("AI-based Dengue Prediction System")

# -----------------------------------------------------
# Sidebar Inputs
# -----------------------------------------------------

st.sidebar.header("Prediction Inputs")

rainfall = st.sidebar.number_input(
    "Rainfall (mm)",
    0.0,
    500.0,
    220.0
)

temperature = st.sidebar.number_input(
    "Temperature (°C)",
    15.0,
    45.0,
    28.0
)

environmental_risk = st.sidebar.slider(
    "Environmental Risk",
    0,
    1000,
    520
)

previous_cases = st.sidebar.number_input(
    "Previous Month Cases",
    0,
    200,
    45
)

season = st.sidebar.selectbox(
    "Season",
    [
        "Winter",
        "Summer",
        "Monsoon",
        "Post-Monsoon"
    ]
)

rainfall_category = st.sidebar.selectbox(
    "Rainfall Category",
    [
        "Low",
        "Moderate",
        "Heavy"
    ]
)

temperature_category = st.sidebar.selectbox(
    "Temperature Category",
    [
        "Cool",
        "Moderate",
        "Hot"
    ]
)

predict = st.sidebar.button("Predict Dengue Risk")

# -----------------------------------------------------
# Prediction
# -----------------------------------------------------

if predict:

    new_df = pd.DataFrame({
        "Rainfall_mm": [rainfall],
        "Temperature_C": [temperature],
        "Environmental_Risk": [environmental_risk],
        "Previous_Month_Cases": [previous_cases],
        "Season": [season],
        "Rainfall_Category": [rainfall_category],
        "Temperature_Category": [temperature_category]
    })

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
        ROOT / "data" / "processed" / "master_dataset.csv"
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

    predicted_cases = regression_model.predict(new_df)[0]

    predicted_risk = classification_model.predict(new_df)[0]

    probabilities = classification_model.predict_proba(new_df)[0]

    # -------------------------------------------------
    # Main Metrics
    # -------------------------------------------------

    st.divider()

    col1, col2 = st.columns(2)

    with col1:
        st.metric(
            "Predicted Dengue Cases",
            round(predicted_cases, 2)
        )

    with col2:

        if predicted_risk == "High":
            st.error(f"Risk Level : {predicted_risk}")

        elif predicted_risk == "Medium":
            st.warning(f"Risk Level : {predicted_risk}")

        else:
            st.success(f"Risk Level : {predicted_risk}")

    # -------------------------------------------------
    # Probability Table
    # -------------------------------------------------

    st.subheader("Risk Probabilities")

    prob_df = pd.DataFrame({
        "Risk": classification_model.classes_,
        "Probability (%)": (probabilities * 100).round(2)
    })

    st.dataframe(
        prob_df,
        use_container_width=True
    )

    st.bar_chart(
        prob_df.set_index("Risk")
    )

    st.subheader("Probability Confidence")

    for risk, prob in zip(classification_model.classes_, probabilities):
        st.write(f"**{risk} : {prob*100:.2f}%**")
        st.progress(float(prob))

    # -------------------------------------------------
    # Recommendations
    # -------------------------------------------------

    recommendations = {

        "High": [
            "Immediate Fogging",
            "Deploy Mobile Clinics",
            "Increase Platelet Stock",
            "Daily Surveillance",
            "SMS Alerts",
            "Larvicide Campaign"
        ],

        "Medium": [
            "Weekly Monitoring",
            "Community Awareness",
            "Drainage Inspection",
            "Larval Survey"
        ],

        "Low": [
            "Routine Monitoring",
            "Monthly Inspection",
            "Preventive Awareness"
        ]
    }

    st.divider()

    st.subheader("Recommended Actions")

    for action in recommendations[predicted_risk]:
        st.success(action)

    # -------------------------------------------------
    # Prediction Summary
    # -------------------------------------------------

    st.divider()

    st.subheader("Prediction Summary")

    summary = pd.DataFrame({

        "Prediction Time": [
            datetime.now().strftime("%d-%m-%Y %H:%M")
        ],

        "Predicted Cases": [
            round(predicted_cases, 2)
        ],

        "Risk Level": [
            predicted_risk
        ],

        "Rainfall (mm)": [
            rainfall
        ],

        "Temperature (°C)": [
            temperature
        ],

        "Environmental Risk": [
            environmental_risk
        ],

        "Previous Cases": [
            previous_cases
        ]

    })

    st.table(summary)

    # -------------------------------------------------
    # Download
    # -------------------------------------------------

    csv = summary.to_csv(index=False)

    st.download_button(
        "⬇ Download Prediction",
        csv,
        "prediction.csv",
        "text/csv"
    )

    # -------------------------------------------------
    # Save Prediction History
    # -------------------------------------------------

    history_file = ROOT / "outputs" / "prediction_history.csv"

    summary.to_csv(
        history_file,
        mode="a",
        header=not history_file.exists(),
        index=False
    )

    st.success("Prediction saved successfully.")

    # -------------------------------------------------
    # Confidence
    # -------------------------------------------------

    confidence = max(probabilities) * 100

    st.info(
        f"Overall Prediction Confidence : {confidence:.2f}%"
    )

    # -------------------------------------------------
    # Footer
    # -------------------------------------------------

    st.caption(
        "DiseaseSense AI • AI-powered Dengue Surveillance Dashboard"
    )