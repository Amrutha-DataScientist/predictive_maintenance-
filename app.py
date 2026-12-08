
# ==========================================
# PREDICTIVE MAINTENANCE AI
# Machine Failure Prediction Application
# XGBoost + RFE + Streamlit
# ==========================================

import streamlit as st
import pandas as pd
import joblib
import os
import numpy as np

# ------------------------------------------
# 1. Page Configuration
# ------------------------------------------

st.set_page_config(
    page_title="Predictive Maintenance AI",
    page_icon="⚙️",
    layout="wide"
)

# ------------------------------------------
# 2. Load Trained XGBoost Model
# ------------------------------------------

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

MODEL_PATH = os.path.join(
    BASE_DIR,
    "machine_failure_model.pkl"
)

@st.cache_resource
def load_model():

    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(
            f"Model file not found: {MODEL_PATH}"
        )

    package = joblib.load(MODEL_PATH)

    model = package["model"]
    selected_features = package["selected_features"]

    return model, selected_features


try:
    model, selected_features = load_model()
except Exception as e:
    st.error(f"Model Loading Error: {e}")
    st.stop()


# ------------------------------------------
# 3. Application Header
# ------------------------------------------

st.title("⚙️ Predictive Maintenance AI")

st.markdown(
    "### Intelligent Machine Failure Prediction System"
)

st.write(
    "Monitor machine parameters and predict potential "
    "equipment failures using XGBoost Machine Learning."
)

st.divider()


# ------------------------------------------
# 4. Machine Parameters
# ------------------------------------------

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


# ------------------------------------------
# 5. Machine Failure Prediction
# ------------------------------------------

if st.button(
    "🔍 Predict Machine Failure",
    use_container_width=True
):

    try:

        # Feature Engineering
        # Must match training notebook calculations

        temperature_difference = process_temp - air_temp

        power = (2 * np.pi * rpm * torque) / 60

        # Prepare input with exact model feature names

        input_data = pd.DataFrame([{
            "Rotational speed [rpm]": rpm,
            "Torque [Nm]": torque,
            "Tool wear [min]": tool_wear,
            "Temperature_Difference": temperature_difference,
            "Power": power
        }])

        # Check missing model features

        missing_features = [
            feature for feature in selected_features
            if feature not in input_data.columns
        ]

        if missing_features:
            raise ValueError(
                f"Missing model features: {missing_features}"
            )

        # Arrange columns in training order

        input_selected = input_data[selected_features]

        # ----------------------------------
        # 6. Model Prediction
        # ----------------------------------

        prediction = model.predict(input_selected)[0]

        # Failure probability

        classes = list(model.classes_)

        if 1 not in classes:
            raise ValueError(
                "Failure class 1 was not found in model.classes_."
            )

        failure_index = classes.index(1)

        probability = model.predict_proba(
            input_selected
        )[0][failure_index]

        failure_percentage = probability * 100

        # ----------------------------------
        # 7. Prediction Results
        # ----------------------------------

        st.subheader("📊 Prediction Results")

        col1, col2 = st.columns(2)

        with col1:

            st.metric(
                "Failure Probability",
                f"{failure_percentage:.2f}%"
            )

        with col2:

            st.metric(
                "Machine Status",
                "Failure Risk" if prediction == 1 else "Normal"
            )

        # ----------------------------------
        # 8. Machine Health Status
        # ----------------------------------

        if prediction == 1:

            st.error(
                "⚠️ Potential Machine Failure Detected!"
            )

            st.warning(
                "Recommend inspecting the machine "
                "and scheduling maintenance."
            )

        else:

            st.success(
                "✅ Machine is predicted to operate normally."
            )

        # ----------------------------------
        # 9. Machine Parameters
        # ----------------------------------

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
                temperature_difference,
                round(power, 2)
            ],

            "Unit": [
                "K",
                "K",
                "rpm",
                "Nm",
                "minutes",
                "K",
                "Watts"
            ]
        })

        st.dataframe(
            display_data,
            use_container_width=True,
            hide_index=True
        )

        # ----------------------------------
        # 10. RFE Selected Features
        # ----------------------------------

        with st.expander("View RFE Selected Features"):

            st.write(selected_features)

            st.write(
                "These are the features used by the trained model."
            )

        # ----------------------------------
        # 11. Prediction Details
        # ----------------------------------

        with st.expander("View Model Prediction Details"):

            st.write("Predicted Class:", prediction)

            st.write(
                "Failure Probability:",
                f"{failure_percentage:.2f}%"
            )

            st.write(
                "Normal Probability:",
                f"{(1 - probability) * 100:.2f}%"
            )

    except Exception as e:

        st.error(f"Prediction Error: {e}")


# ------------------------------------------
# 12. Footer
# ------------------------------------------

st.divider()

st.caption(
    "Predictive Maintenance AI | "
    "XGBoost | RFE | Python | Streamlit"
)


