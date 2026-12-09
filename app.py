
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
    Resend Email API | OpenTelemetry | Grafana Cloud
    """
)


