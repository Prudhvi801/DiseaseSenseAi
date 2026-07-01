
import streamlit as st
import pandas as pd
import numpy as np
import joblib
from pathlib import Path
from datetime import datetime
import plotly.express as px
import plotly.graph_objects as go
from PIL import Image

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

# Insert project root FIRST in Python search path
sys.path.insert(0, str(ROOT))

print(sys.path)
print(ROOT)
from utils.preprocess import engineer_features


# =====================================================
# Streamlit Settings
# =====================================================

st.set_page_config(
    page_title="DiseaseSense AI",
    page_icon="🦟",
    layout="wide",
    initial_sidebar_state="expanded"
)

# =====================================================
# Custom CSS
# =====================================================

st.markdown("""
<style>

.main{
    background-color:#f5f7fb;
}

h1,h2,h3{
    color:#0B5ED7;
}

.block-container{
    padding-top:2rem;
}

.css-1d391kg{
    background:#FFFFFF;
}

</style>
""", unsafe_allow_html=True)

# =====================================================
# Title
# =====================================================

st.title("🦟 DiseaseSense AI")

st.markdown(
"""
### AI Powered Dengue Surveillance Platform

This system predicts

- Expected Dengue Cases
- Risk Level
- Confidence Score
- Public Health Recommendations
- Explainable AI Results
"""
)

st.divider()

# =====================================================
# Load Models
# =====================================================

regression_model = joblib.load(
    ROOT /
    "models" /
    "best_final_model.pkl"
)

classification_model = joblib.load(
    ROOT /
    "models" /
    "risk_classifier.pkl"
)

# =====================================================
# Sidebar
# =====================================================

st.sidebar.title("Prediction Inputs")

st.sidebar.markdown(
"Enter environmental information below."
)

rainfall = st.sidebar.number_input(
    "Rainfall (mm)",
    min_value=0.0,
    max_value=500.0,
    value=220.0,
    step=1.0
)

temperature = st.sidebar.number_input(
    "Temperature (°C)",
    min_value=15.0,
    max_value=45.0,
    value=28.0,
    step=0.5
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
    300,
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

predict = st.sidebar.button(
    "🚀 Predict Dengue Risk",
    use_container_width=True
)

st.sidebar.divider()

st.sidebar.info(
"""
Model Used

Regression : Gradient Boosting

Classification : Random Forest
"""
)


# =====================================================
# Prediction Engine
# =====================================================

if predict:

    # -----------------------------------------------
    # Create Input DataFrame
    # -----------------------------------------------

    input_df = pd.DataFrame({

        "Rainfall_mm":[rainfall],

        "Temperature_C":[temperature],

        "Environmental_Risk":[environmental_risk],

        "Previous_Month_Cases":[previous_cases],

        "Season":[season],

        "Rainfall_Category":[rainfall_category],

        "Temperature_Category":[temperature_category]

    })

    # -----------------------------------------------
    # Feature Engineering
    # -----------------------------------------------
    
    input_df = engineer_features(input_df)

    # Month and Year
    current_date = datetime.now()

    input_df["Month"] = current_date.month

    input_df["Year"] = current_date.year

    # Complaint columns (not available in UI)
    input_df["Garbage_Complaints"] = 0
    input_df["Sanitation_Complaints"] = 0
    input_df["Waterlogging_Complaints"] = 0

    # -----------------------------------------------
    # Load Training Dataset
    # -----------------------------------------------

    feature_columns = joblib.load(
    ROOT / "models" / "feature_columns.pkl"
)

    # -----------------------------------------------
    # Encode User Input
    # -----------------------------------------------

    input_df = pd.get_dummies(

        input_df,

        columns=[
            "Season",
            "Rainfall_Category",
            "Temperature_Category"
        ],

        drop_first=True

    )

    input_df = input_df.reindex(
    columns=feature_columns,
    fill_value=0
)

    # -----------------------------------------------
    # Predictions
    # -----------------------------------------------

    predicted_cases = regression_model.predict(
        input_df
    )[0]

    predicted_risk = classification_model.predict(
        input_df
    )[0]

    probabilities = classification_model.predict_proba(
        input_df
    )[0]

    confidence = np.max(probabilities) * 100

    # =====================================================
    # Dashboard Metrics
    # =====================================================

    st.divider()

    st.subheader("Prediction Results")

    c1, c2, c3 = st.columns(3)

    with c1:

        st.metric(

            "Predicted Cases",

            round(predicted_cases,2)

        )

    with c2:

        if predicted_risk == "High":

            st.error(predicted_risk)

        elif predicted_risk == "Medium":

            st.warning(predicted_risk)

        else:

            st.success(predicted_risk)

    with c3:

        st.metric(

            "Confidence",

            f"{confidence:.2f}%"

        )

    # =====================================================
    # Probability Table
    # =====================================================

    st.divider()

    st.subheader("Prediction Probabilities")

    probability_df = pd.DataFrame({

        "Risk Level":

        classification_model.classes_,

        "Probability (%)":

        (probabilities*100).round(2)

    })

    st.dataframe(

        probability_df,

        use_container_width=True

    )

    # =====================================================
    # Probability Bar Chart
    # =====================================================

    fig = px.bar(

        probability_df,

        x="Risk Level",

        y="Probability (%)",

        text="Probability (%)",

        color="Risk Level",

        title="Risk Probability Distribution"

    )

    fig.update_layout(

        height=420,

        showlegend=False

    )

    st.plotly_chart(

        fig,

        use_container_width=True

    )

    # =====================================================
    # Probability Progress Bars
    # =====================================================

    st.subheader("Confidence for Each Class")

    for risk, prob in zip(

        classification_model.classes_,

        probabilities

    ):

        st.write(f"**{risk} : {prob*100:.2f}%**")

        st.progress(float(prob))
            # =====================================================
    # Recommendations
    # =====================================================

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

    st.divider()

    st.subheader("Recommended Public Health Actions")

    for action in recommendations[predicted_risk]:
        st.markdown(f"✅ {action}")

    # =====================================================
    # Prediction Summary
    # =====================================================

    st.divider()

    st.subheader("Prediction Summary")

    summary = pd.DataFrame({

        "Prediction Time":[

            datetime.now().strftime("%d-%m-%Y %H:%M")

        ],

        "Predicted Cases":[

            round(predicted_cases,2)

        ],

        "Risk Level":[

            predicted_risk

        ],

        "Confidence (%)":[

            round(confidence,2)

        ],

        "Rainfall":[

            rainfall

        ],

        "Temperature":[

            temperature

        ],

        "Environmental Risk":[

            environmental_risk

        ],

        "Previous Cases":[

            previous_cases

        ]

    })

    st.dataframe(

        summary,

        use_container_width=True

    )

    # =====================================================
    # Download Prediction
    # =====================================================

    csv = summary.to_csv(index=False)

    st.download_button(

        label="Download Prediction Report",

        data=csv,

        file_name="prediction_report.csv",

        mime="text/csv"

    )

    # =====================================================
    # Save Prediction History
    # =====================================================

    history_file = (

        ROOT /

        "outputs" /

        "prediction_history.csv"

    )

    summary.to_csv(

        history_file,

        mode="a",

        header=not history_file.exists(),

        index=False

    )

    st.success("Prediction stored successfully.")

    # =====================================================
    # View Prediction History
    # =====================================================

    st.divider()

    st.subheader("Prediction History")

    if history_file.exists():

        history = pd.read_csv(history_file)

        st.dataframe(

            history.tail(15),

            use_container_width=True

        )

    else:

        st.info("No previous predictions found.")

    # =====================================================
    # Explainable AI
    # =====================================================

    st.divider()

    st.header("Explainable AI")

    shap_file = (

        ROOT /

        "outputs" /

        "final_shap_importance.csv"

    )

    if shap_file.exists():

        shap_df = pd.read_csv(

            shap_file

        )

        st.subheader("Global Feature Importance")

        st.dataframe(

            shap_df,

            use_container_width=True

        )

        fig = px.bar(

            shap_df.head(10),

            x="SHAP",

            y="Feature",

            orientation="h",

            title="Top 10 Most Important Features"

        )

        fig.update_layout(

            yaxis=dict(

                autorange="reversed"

            )

        )

        st.plotly_chart(

            fig,

            use_container_width=True

        )

    else:

        st.warning(

            "Run 21_explain_final_model.py first."

        )

    # =====================================================
    # SHAP Images
    # =====================================================

    st.subheader("SHAP Summary Plot")

    summary_plot = (

        ROOT /

        "outputs" /

        "shap_summary.png"

    )

    if summary_plot.exists():

        st.image(

            Image.open(summary_plot),

            use_container_width=True

        )

    st.subheader("SHAP Bar Plot")

    bar_plot = (

        ROOT /

        "outputs" /

        "shap_bar.png"

    )

    if bar_plot.exists():

        st.image(

            Image.open(bar_plot),

            use_container_width=True

        )

    st.subheader("SHAP Waterfall Plot")

    waterfall = (

        ROOT /

        "outputs" /

        "waterfall_plot.png"

    )

    if waterfall.exists():

        st.image(

            Image.open(waterfall),

            use_container_width=True

        )
            # =====================================================
    # Analytics Dashboard
    # =====================================================

    st.divider()

    st.header("Prediction Analytics Dashboard")

    if history_file.exists():

        history = pd.read_csv(history_file)

        # ---------------------------------------
        # Cases Trend
        # ---------------------------------------

        st.subheader("Predicted Cases Trend")

        fig = px.line(

            history,

            x="Prediction Time",

            y="Predicted Cases",

            markers=True,

            title="Prediction Trend"

        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

        # ---------------------------------------
        # Risk Distribution
        # ---------------------------------------

        st.subheader("Risk Level Distribution")

        risk_count = history["Risk Level"].value_counts()

        pie = px.pie(

            values=risk_count.values,

            names=risk_count.index,

            hole=0.45,

            title="Distribution of Predicted Risk Levels"

        )

        st.plotly_chart(

            pie,

            use_container_width=True

        )

        # ---------------------------------------
        # Rainfall Distribution
        # ---------------------------------------

        st.subheader("Rainfall Distribution")

        fig = px.histogram(

            history,

            x="Rainfall",

            nbins=15,

            title="Rainfall Values"

        )

        st.plotly_chart(

            fig,

            use_container_width=True

        )

        # ---------------------------------------
        # Temperature Distribution
        # ---------------------------------------

        st.subheader("Temperature Distribution")

        fig = px.histogram(

            history,

            x="Temperature",

            nbins=15,

            title="Temperature Values"

        )

        st.plotly_chart(

            fig,

            use_container_width=True

        )

        # ---------------------------------------
        # Scatter Plot
        # ---------------------------------------

        st.subheader("Rainfall vs Predicted Cases")

        fig = px.scatter(

            history,

            x="Rainfall",

            y="Predicted Cases",

            color="Risk Level",

            size="Confidence (%)",

            hover_data=["Temperature"],

            title="Rainfall vs Predicted Cases"

        )

        st.plotly_chart(

            fig,

            use_container_width=True

        )

        # ---------------------------------------
        # Average Statistics
        # ---------------------------------------

        st.subheader("Historical Statistics")

        col1, col2, col3 = st.columns(3)

        with col1:

            st.metric(

                "Average Cases",

                round(

                    history["Predicted Cases"].mean(),

                    2

                )

            )

        with col2:

            st.metric(

                "Average Rainfall",

                round(

                    history["Rainfall"].mean(),

                    2

                )

            )

        with col3:

            st.metric(

                "Average Temperature",

                round(

                    history["Temperature"].mean(),

                    2

                )

            )

    # =====================================================
    # Dataset Information
    # =====================================================

    st.divider()

    st.header("Dataset Information")

    dataset = pd.read_csv(

        ROOT /

        "data" /

        "processed" /

        "engineered_dataset.csv"

    )

    left, right = st.columns(2)

    with left:

        st.metric(

            "Total Records",

            dataset.shape[0]

        )

        st.metric(

            "Total Features",

            dataset.shape[1]

        )

    with right:

        st.metric(

            "Average Dengue Cases",

            round(

                dataset["Dengue_Cases"].mean(),

                2

            )

        )

        st.metric(

            "Maximum Cases",

            dataset["Dengue_Cases"].max()

        )

    st.dataframe(

        dataset.head(),

        use_container_width=True

    )

    # =====================================================
    # About DiseaseSense AI
    # =====================================================

    st.divider()

    with st.expander("About DiseaseSense AI"):

        st.markdown("""

### DiseaseSense AI

DiseaseSense AI is an Artificial Intelligence powered
decision support system developed for dengue surveillance.

### Features

- Dengue Case Prediction
- Risk Classification
- Explainable AI (SHAP)
- Feature Engineering
- Prediction History
- Interactive Dashboard
- Recommendation System

### Machine Learning

Regression Model

- Gradient Boosting Regressor

Classification Model

- Random Forest Classifier

Explainability

- SHAP Explainable AI

Dashboard

- Streamlit

Visualization

- Plotly

### Version

Version 2.0

        """)

    # =====================================================
    # Footer
    # =====================================================

    st.divider()

    st.markdown(
        """
        <center>

        <h4>
        DiseaseSense AI
        </h4>

        AI Powered Dengue Surveillance Platform

        <br>

        Developed using

        <b>

        Python

        |

        Scikit-Learn

        |

        Gradient Boosting

        |

        SHAP

        |

        Streamlit

        |

        Plotly

        </b>

        </center>
        """,
        unsafe_allow_html=True
    )