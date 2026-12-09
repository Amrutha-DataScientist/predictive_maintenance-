
# =========================================================
# PREDICTIVE MAINTENANCE AI
# XGBoost + RFE + Streamlit + Dynatrace + Resend
# Machine Failure Prediction & Automatic Email Alerts
# =========================================================

import streamlit as st
import pandas as pd
import numpy as np
import joblib
import os

from telemetry import record_prediction
from email_alert import send_maintenance_alert


# =========================================================
# 1. PAGE CONFIGURATION
# =========================================================

st.set_page_config(
    page_title="Predictive Maintenance AI",
    page_icon="⚙️",
    layout="wide"
)


# =========================================================
# 2. CONFIGURATION
# =========================================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

MODEL_PATH = os.path.join(
    BASE_DIR,
    "machine_failure_model.pkl"
)

FAILURE_THRESHOLD = 0.50

EMAIL_ALERT_RISKS = ["HIGH RISK", "CRITICAL"]


# =========================================================
# 3. LOAD TRAINED MODEL
# =========================================================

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
# 4. RISK CLASSIFICATION
# =========================================================

def maintenance_status(probability):

    if probability < 0.10:
        return "NORMAL"

    elif probability < 0.20:
        return "LOW RISK"

    elif probability < 0.40:
        return "MODERATE RISK"

    elif probability < 0.70:
        return "HIGH RISK"

    else:
        return "CRITICAL"


# =========================================================
# 5. MAINTENANCE RECOMMENDATIONS
# =========================================================

def maintenance_recommendation(risk):

    recommendations = {

        "NORMAL":
            "Machine operating normally. Continue routine monitoring.",

        "LOW RISK":
            "Monitor machine condition regularly.",

        "MODERATE RISK":
            "Schedule preventive maintenance inspection.",

        "HIGH RISK":
            "Prioritize machine inspection and maintenance.",

        "CRITICAL":
            "Urgent assessment required. Follow machine safety procedures."

    }

    return recommendations.get(
        risk,
        "Review machine condition."
    )


# =========================================================
# 6. ALERT CLASSIFICATION
# =========================================================

def alert_status(risk):

    alerts = {

        "NORMAL": "NO ALERT",

        "LOW RISK": "MONITORING NOTICE",

        "MODERATE RISK": "MAINTENANCE ALERT",

        "HIGH RISK": "HIGH PRIORITY ALERT",

        "CRITICAL": "URGENT ALERT"

    }

    return alerts.get(risk, "UNKNOWN")


# =========================================================
# 7. APPLICATION HEADER
# =========================================================

st.title("⚙️ Predictive Maintenance AI")

st.markdown(
    "### Intelligent Machine Failure Prediction System"
)

st.write(
    """
    An AI-powered application that analyzes machine
    operating conditions, predicts failure probability,
    classifies maintenance risk and generates
    maintenance alerts using XGBoost.
    """
)

st.divider()


# =========================================================
# 8. MACHINE PARAMETERS
# =========================================================

st.subheader("🔧 Machine Operating Parameters")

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
# 9. PREDICTION BUTTON
# =========================================================

if st.button(
    "🔍 Predict Machine Failure",
    width="stretch"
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
        # MODEL INPUT
        # -----------------------------------------------

        input_data = pd.DataFrame([{

            "Rotational speed rpm": rpm,

            "Torque Nm": torque,

            "Tool wear min": tool_wear,

            "Temperature_Difference":
                temperature_difference,

            "Power": power

        }])


        # -----------------------------------------------
        # FEATURE VALIDATION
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

        input_selected = input_data[
            selected_features
        ]


        # =================================================
        # 10. FAILURE PROBABILITY
        # =================================================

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
        # 11. FAILURE PREDICTION
        # =================================================

        prediction = int(
            probability >= FAILURE_THRESHOLD
        )

        risk = maintenance_status(probability)

        recommendation = maintenance_recommendation(
            risk
        )

        alert = alert_status(risk)


        # =================================================
        # 12. DYNATRACE TELEMETRY
        # =================================================

        try:

            record_prediction(
                is_failure=prediction == 1
            )

        except Exception as telemetry_error:

            st.warning(
                f"Telemetry issue: {telemetry_error}"
            )


        # =================================================
        # 13. AUTOMATIC EMAIL ALERT
        # =================================================

        if "sent_alerts" not in st.session_state:
            st.session_state.sent_alerts = set()

        alert_signature = (
            round(air_temp, 2),
            round(process_temp, 2),
            round(rpm, 2),
            round(torque, 2),
            round(tool_wear, 2),
            risk
        )

        if risk in EMAIL_ALERT_RISKS:

            if alert_signature not in st.session_state.sent_alerts:

                try:

                    email_result = send_maintenance_alert(
                        probability=failure_percentage,
                        risk=risk,
                        recommendation=recommendation
                    )

                    st.session_state.sent_alerts.add(
                        alert_signature
                    )

                    st.success(
                        "Maintenance email sent successfully!"
                    )

                    st.caption(
                        f"Email ID: {email_result.get('id', 'Accepted')}"
                    )

                except Exception as email_error:

                    st.error(
                        f"Email alert failed: {email_error}"
                    )

            else:

                st.info(
                    "Email alert already sent for these machine parameters in this session."
                )


        # =================================================
        # 14. PREDICTION DASHBOARD
        # =================================================

        st.divider()

        st.subheader("📊 Machine Prediction Dashboard")

        col1, col2, col3 = st.columns(3)

        with col1:

            st.metric(
                "Failure Probability",
                f"{failure_percentage:.2f}%"
            )

        with col2:

            st.metric(
                "Maintenance Risk",
                risk
            )

        with col3:

            st.metric(
                "Prediction Status",
                "FAILURE RISK" if prediction == 1 else "NORMAL"
            )


        # =================================================
        # 15. MAINTENANCE ALERT
        # =================================================

        st.subheader("🚨 Maintenance Alert")

        if risk == "CRITICAL":

            st.error(f"🔴 {alert}")

        elif risk == "HIGH RISK":

            st.error(f"🟠 {alert}")

        elif risk == "MODERATE RISK":

            st.warning(f"🟡 {alert}")

        elif risk == "LOW RISK":

            st.info(f"🔵 {alert}")

        else:

            st.success(f"🟢 {alert}")

        st.write("**Maintenance Recommendation:**")

        st.info(recommendation)


        # =================================================
        # 16. PROBABILITY VISUALIZATION
        # =================================================

        st.subheader("📈 Failure Probability Analysis")

        probability_data = pd.DataFrame({

            "Condition": [
                "Normal",
                "Failure"
            ],

            "Probability (%)": [
                normal_percentage,
                failure_percentage
            ]

        })

        st.bar_chart(
            probability_data.set_index("Condition"),
            width="stretch"
        )


        # =================================================
        # 17. MACHINE PARAMETER ANALYSIS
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
            width="stretch",
            hide_index=True
        )


        # =================================================
        # 18. PREDICTION SUMMARY
        # =================================================

        st.divider()

        st.subheader("📋 Prediction Summary")

        summary = pd.DataFrame({

            "Metric": [
                "Predicted Class",
                "Failure Probability",
                "Normal Probability",
                "Maintenance Risk",
                "Alert",
                "Threshold"
            ],

            "Result": [
                str(prediction),
                f"{failure_percentage:.2f}%",
                f"{normal_percentage:.2f}%",
                risk,
                alert,
                f"{FAILURE_THRESHOLD:.2f}"
            ]

        })

        st.dataframe(
            summary,
            width="stretch",
            hide_index=True
        )


        # =================================================
        # 19. DOWNLOAD PREDICTION REPORT
        # =================================================

        report = pd.DataFrame({

            "Air Temperature (K)": [air_temp],

            "Process Temperature (K)": [process_temp],

            "Rotational Speed (rpm)": [rpm],

            "Torque (Nm)": [torque],

            "Tool Wear (min)": [tool_wear],

            "Failure Probability (%)": [
                round(failure_percentage, 2)
            ],

            "Predicted Failure": [prediction],

            "Maintenance Risk": [risk],

            "Alert": [alert],

            "Recommendation": [recommendation]

        })

        st.download_button(
            "📥 Download Prediction Report",
            data=report.to_csv(index=False),
            file_name="machine_maintenance_report.csv",
            mime="text/csv",
            width="stretch"
        )


        # =================================================
        # 20. MODEL INFORMATION
        # =================================================

        with st.expander("View Model Information"):

            st.write(
                "Model type:",
                type(model).__name__
            )

            st.write(
                "Selected RFE features:",
                selected_features
            )

        with st.expander("View Model Input"):

            st.dataframe(
                input_selected,
                width="stretch"
            )

        st.caption(
            "Predictions are estimates from the trained "
            "model. Risk bands are configurable operational "
            "rules, not verified failure outcomes."
        )


    except Exception as e:

        st.error(
            f"Prediction Error: {e}"
        )


# =========================================================
# 21. EMAIL CONNECTION TEST
# =========================================================

st.divider()

st.subheader("📧 Email Notification Test")

if st.button("Send Test Email"):

    try:

        result = send_maintenance_alert(
            probability=25.0,
            risk="TEST ALERT",
            recommendation=(
                "This is a test email. "
                "No machine failure is predicted."
            )
        )

        st.success(
            "Test email sent successfully!"
        )

        st.caption(
            f"Email ID: {result.get('id', 'Accepted')}"
        )

    except Exception as e:

        st.error(
            f"Email test failed: {e}"
        )


# =========================================================
# 22. FOOTER
# =========================================================

st.divider()

st.caption(
    """
    Predictive Maintenance AI |
    XGBoost | RFE | Python | Streamlit |
    Resend Email API | OpenTelemetry | Dynatrace
    """
)

