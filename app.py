
# =========================================================
# PREDICTIVE MAINTENANCE AI
# Machine Failure Prediction Application
# XGBoost + RFE + Streamlit + Dynatrace OpenTelemetry
# =========================================================


# 1. IMPORT LIBRARIES

import streamlit as st
import pandas as pd
import numpy as np
import joblib
import os

# Dynatrace OpenTelemetry integration
from telemetry import record_prediction

print("TELEMETRY MODULE IMPORTED SUCCESSFULLY")
# =========================================================
# 2. PAGE CONFIGURATION
# =========================================================

st.set_page_config(
    page_title="Predictive Maintenance AI",
    page_icon="⚙️",
    layout="wide"
)


# =========================================================
# 3. LOAD TRAINED MODEL
# =========================================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

MODEL_PATH = os.path.join(
    BASE_DIR,
    "machine_failure_model.pkl"
)


@st.cache_resource
def load_model():

    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(
            "machine_failure_model.pkl not found."
        )

    package = joblib.load(MODEL_PATH)

    model = package["model"]

    selected_features = list(
        package["selected_features"]
    )

    return model, selected_features


try:

    model, selected_features = load_model()

except Exception as e:

    st.error(f"Model Loading Error: {e}")
    st.stop()


# =========================================================
# 4. APPLICATION HEADER
# =========================================================

st.title("⚙️ Predictive Maintenance AI")

st.markdown(
    "### Intelligent Machine Failure Prediction System"
)

st.write(
    """
    An AI-powered predictive maintenance application
    that analyzes machine operating conditions and
    predicts potential equipment failures using
    XGBoost Machine Learning.
    """
)

st.divider()


# =========================================================
# 5. MACHINE PARAMETERS INPUT
# =========================================================

st.subheader("🔧 Enter Machine Parameters")

col1, col2 = st.columns(2)


with col1:

    air_temp = st.number_input(
        "Air Temperature (K)",
        min_value=250.0,
        max_value=350.0,
        value=300.0,
        step=0.1
    )

    process_temp = st.number_input(
        "Process Temperature (K)",
        min_value=250.0,
        max_value=400.0,
        value=310.0,
        step=0.1
    )

    rpm = st.number_input(
        "Rotational Speed (rpm)",
        min_value=0,
        max_value=5000,
        value=1500
    )


with col2:

    torque = st.number_input(
        "Torque (Nm)",
        min_value=0.0,
        max_value=200.0,
        value=40.0,
        step=0.1
    )

    tool_wear = st.number_input(
        "Tool Wear (minutes)",
        min_value=0,
        max_value=300,
        value=100
    )


st.divider()


# =========================================================
# 6. PREDICTION BUTTON
# =========================================================

if st.button(
    "🔍 Predict Machine Failure",
    use_container_width=True
):

    try:

        # -----------------------------------------------
        # FEATURE ENGINEERING
        # -----------------------------------------------

        temperature_difference = (
            process_temp - air_temp
        )

        power = (
            2 * np.pi * rpm * torque
        ) / 60


        # -----------------------------------------------
        # CREATE INPUT DATAFRAME
        # -----------------------------------------------

        input_data = pd.DataFrame([{

            "Rotational speed rpm": rpm,

            "Torque Nm": torque,

            "Tool wear min": tool_wear,

            "Temperature_Difference": (
                temperature_difference
            ),

            "Power": power

        }])


        # -----------------------------------------------
        # VALIDATE FEATURES
        # -----------------------------------------------

        missing_features = [

            feature

            for feature in selected_features

            if feature not in input_data.columns

        ]

        if missing_features:

            raise ValueError(
                f"Missing model features: {missing_features}"
            )


        # Arrange features in training order

        input_selected = input_data[
            selected_features
        ]


        # =================================================
        # 7. MACHINE FAILURE PREDICTION
        # =================================================

        prediction = model.predict(
            input_selected
        )[0]


        # -----------------------------------------------
        # FAILURE PROBABILITY
        # -----------------------------------------------

        if not hasattr(model, "predict_proba"):

            raise ValueError(
                "Model does not support predict_proba()."
            )


        classes = list(model.classes_)

        if 1 not in classes:

            raise ValueError(
                "Failure class 1 not found in model."
            )


        failure_index = classes.index(1)

        probability = model.predict_proba(
            input_selected
        )[0][failure_index]


        failure_percentage = probability * 100

        normal_percentage = (
            1 - probability
        ) * 100


        # =================================================
        # 8. DYNATRACE METRICS RECORDING
        # =================================================

        # Record one prediction for every button click.
        # Class 1 represents machine failure.

        record_prediction(
            is_failure=int(prediction) == 1
        )


        # =================================================
        # 9. DISPLAY PREDICTION RESULTS
        # =================================================

        st.subheader("📊 Prediction Results")

        col1, col2 = st.columns(2)


        with col1:

            st.metric(
                label="Failure Probability",
                value=f"{failure_percentage:.2f}%"
            )


        with col2:

            st.metric(
                label="Machine Status",
                value=(
                    "Failure Risk"
                    if prediction == 1
                    else "Normal"
                )
            )


        # =================================================
        # 10. MACHINE HEALTH STATUS
        # =================================================

        if prediction == 1:

            st.error(
                "⚠️ Potential Machine Failure Detected!"
            )

            st.warning(
                """
                Maintenance Recommendation:

                - Inspect machine components.
                - Check torque and rotational speed.
                - Examine tool wear.
                - Schedule preventive maintenance.
                """
            )

        else:

            st.success(
                "✅ Machine is predicted to operate normally."
            )


        # =================================================
        # 11. FAILURE PROBABILITY ANALYSIS
        # =================================================

        st.subheader("📈 Failure Probability Analysis")

        probability_data = pd.DataFrame({

            "Machine Condition": [
                "Normal",
                "Failure"
            ],

            "Probability (%)": [
                normal_percentage,
                failure_percentage
            ]

        })

        st.bar_chart(
            probability_data.set_index(
                "Machine Condition"
            )
        )


        # =================================================
        # 12. MACHINE PARAMETER ANALYSIS
        # =================================================

        st.subheader("⚙️ Machine Parameter Analysis")

        display_data = pd.DataFrame({

            "Parameter": [

                "Air Temperature",

                "Process Temperature",

                "Rotational Speed",

                "Torque",

                "Tool Wear",

                "Temperature Difference",

                "Power"

            ],

            "Value": [

                air_temp,

                process_temp,

                rpm,

                torque,

                tool_wear,

                round(temperature_difference, 2),

                round(power, 2)

            ],

            "Unit": [

                "K",

                "K",

                "rpm",

                "Nm",

                "Minutes",

                "K",

                "Watts"

            ]

        })

        st.dataframe(
            display_data,
            use_container_width=True,
            hide_index=True
        )


        # =================================================
        # 13. PREDICTION SUMMARY
        # =================================================

        st.divider()

        st.subheader("📋 Prediction Summary")

        st.write(
            f"**Predicted Class:** {int(prediction)}"
        )

        st.write(
            f"**Failure Probability:** "
            f"{failure_percentage:.2f}%"
        )

        st.write(
            f"**Normal Probability:** "
            f"{normal_percentage:.2f}%"
        )

        st.caption(
            "Prediction metrics are sent to Dynatrace "
            "through OpenTelemetry when telemetry is configured."
        )


    except Exception as e:

        st.error(
            f"Prediction Error: {e}"
        )


        st.dataframe(
            display_data,
            use_container_width=True,
            hide_index=True
        )


        # =================================================
        # 13. RFE SELECTED FEATURES
        # =================================================

        with st.expander(
            "View RFE Selected Features"
        ):

            st.write(
                selected_features
            )

            st.caption(
                "Features selected during model training "
                "using Recursive Feature Elimination."
            )


        # =================================================
        # 14. MODEL PREDICTION DETAILS
        # =================================================

        with st.expander(
            "View Model Prediction Details"
        ):

            st.write(
                "Predicted Class:",
                prediction
            )

            st.write(
                "Failure Probability:",
                f"{failure_percentage:.2f}%"
            )

            st.write(
                "Normal Probability:",
                f"{normal_percentage:.2f}%"
            )

            st.write(
                "Model Features:",
                selected_features
            )


        # =================================================
        # 15. DEBUG INFORMATION
        # =================================================

        with st.expander(
            "Developer: Input Feature Validation"
        ):

            st.write(
                "Input Data:"
            )

            st.dataframe(input_data)

            st.write(
                "Selected Model Input:"
            )

            st.dataframe(input_selected)


    except Exception as e:

        st.error(
            f"Prediction Error: {e}"
        )


# =========================================================
# 16. FOOTER
# =========================================================

st.divider()

st.caption(
    """
    Predictive Maintenance AI |
    XGBoost | RFE | Python | Streamlit |
    Machine Learning
    """
)



