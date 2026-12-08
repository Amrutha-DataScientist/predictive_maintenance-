
# ==========================================
# PREDICTIVE MAINTENANCE AI
# Machine Failure Prediction Application
# XGBoost + RFE + Streamlit
# ==========================================

import streamlit as st
import pandas as pd
import joblib
import os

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

    package = joblib.load(MODEL_PATH)

    model = package["model"]
    selected_features = package["selected_features"]

    return model, selected_features


model, selected_features = load_model()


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

st.subheader("Enter Machine Parameters")

col1, col2 = st.columns(2)

with col1:

    air_temp = st.number_input(
        "Air Temperature (K)",
        min_value=250.0,
        max_value=350.0,
        value=300.0
    )

    process_temp = st.number_input(
        "Process Temperature (K)",
        min_value=250.0,
        max_value=400.0,
        value=310.0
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
        value=40.0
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

        # Prepare all machine parameters

        input_data = pd.DataFrame(
            [[
                air_temp,
                process_temp,
                rpm,
                torque,
                tool_wear
            ]],
            columns=[
                "Air temperature [K]",
                "Process temperature [K]",
                "Rotational speed [rpm]",
                "Torque [Nm]",
                "Tool wear [min]"
            ]
        )

        # Select RFE-selected features
        input_selected = input_data[selected_features]

        # Predict machine failure
        prediction = model.predict(input_selected)[0]

        # Calculate failure probability
        classes = list(model.classes_)
        failure_index = classes.index(1)

        probability = model.predict_proba(
            input_selected
        )[0][failure_index]

        failure_percentage = probability * 100

        # ----------------------------------
        # 6. Prediction Results
        # ----------------------------------

        st.subheader("Prediction Results")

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
        # 7. Machine Health Status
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
        # 8. Display Machine Parameters
        # ----------------------------------

        with st.expander("View Machine Parameters"):

            st.dataframe(
                input_data,
                use_container_width=True
            )

        # Display selected features

        with st.expander("View RFE Selected Features"):

            st.write(selected_features)

    except Exception as e:

        st.error(f"Prediction Error: {e}")


# ------------------------------------------
# 9. Footer
# ------------------------------------------

st.divider()

st.caption(
    "Predictive Maintenance AI | "
    "XGBoost | RFE | Python | Streamlit"
)
