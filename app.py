
# ------------------------------------------
# 5. Machine Failure Prediction
# ------------------------------------------

if st.button(
    "🔍 Predict Machine Failure",
    use_container_width=True
):

    try:

        # Feature engineering: create the same
        # features used during model training

        temperature_difference = process_temp - air_temp

        power = (2 * 3.14159 * rpm * torque) / 60

        # Prepare model input with exact column names

        input_data = pd.DataFrame([{
            "Rotational speed [rpm]": rpm,
            "Torque [Nm]": torque,
            "Tool wear [min]": tool_wear,
            "Temperature_Difference": temperature_difference,
            "Power": power
        }])

        # Select features in the exact training order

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

        with st.expander("View RFE Selected Features"):

            st.write(selected_features)

    except Exception as e:

        st.error(f"Prediction Error: {e}")

