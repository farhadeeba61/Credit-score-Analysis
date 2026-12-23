import streamlit as st
import pandas as pd
import numpy as np
import joblib
import json
import io
import plotly.graph_objects as go
from pathlib import Path

# Page configuration
st.set_page_config(
    page_title="Credit Score Predictor",
    page_icon="📊",
    layout="wide"
)

st.title("📊 Credit Score Predictor")

st.write("Enter financial information to predict a credit score category.")

st.info("Educational demonstration only. Do not use for lending decisions.")

# Model information
st.subheader("Model Information")

col1, col2, col3 = st.columns(3)

col1.metric("Selected Model", "Random Forest")
col2.metric("Test Accuracy", "68%")
col3.metric("Test Macro F1", "67.43%")

# Load the existing model
BASE_DIR = Path(__file__).resolve().parent

@st.cache_resource
def load_model():
    manifest = json.loads(
        (BASE_DIR / "model_parts.json").read_text(encoding="utf-8")
    )

    model_bytes = b"".join(
        (BASE_DIR / name).read_bytes()
        for name in manifest["parts"]
    )

    if len(model_bytes) != manifest["size"]:
        raise ValueError("Model parts are incomplete.")

    return joblib.load(io.BytesIO(model_bytes))


try:
    model = load_model()
except Exception as e:
    st.error("Unable to load the trained model.")
    st.exception(e)
    st.stop()


# Prediction form
st.subheader("Financial Information")
st.caption("Enter the main financial details to make a prediction.")

with st.form("credit_form"):

    # MAIN INPUTS
    col1, col2 = st.columns(2)

    with col1:

        annual_income = st.number_input(
            "Annual Income", min_value=0.0, value=50000.0
        )

        salary = st.number_input(
            "Monthly Inhand Salary", min_value=0.0, value=4000.0
        )

        debt = st.number_input(
            "Outstanding Debt", min_value=0.0, value=1000.0
        )

        interest = st.number_input(
            "Interest Rate", min_value=0.0, value=10.0
        )

        delay = st.number_input(
            "Delay from Due Date", min_value=0, value=5
        )

    with col2:

        history = st.number_input(
            "Credit History Age", min_value=0, value=100
        )

        inquiries = st.number_input(
            "Credit Inquiries", min_value=0, value=2
        )

        emi = st.number_input(
            "Total EMI per Month", min_value=0.0, value=100.0
        )

        mix = st.selectbox(
            "Credit Mix",
            ["Good", "Standard", "Bad"]
        )

        payment = st.selectbox(
            "Minimum Payment",
            ["Yes", "No", "NM"]
        )

    # ADVANCED INPUTS
    with st.expander("Advanced Settings (Optional)"):

        st.caption(
            "These inputs have example default values. "
            "Review them for a more meaningful prediction."
        )

        adv1, adv2 = st.columns(2)

        with adv1:

            accounts = st.number_input(
                "Bank Accounts", min_value=0, value=3
            )

            cards = st.number_input(
                "Credit Cards", min_value=0, value=2
            )

            loans = st.number_input(
                "Number of Loans", min_value=0, value=2
            )

            delayed = st.number_input(
                "Delayed Payments", min_value=0, value=3
            )

            limit = st.number_input(
                "Changed Credit Limit", min_value=0.0, value=5.0
            )

        with adv2:

            utilization = st.number_input(
                "Credit Utilization Ratio",
                min_value=0.0,
                value=30.0
            )

            investment = st.number_input(
                "Monthly Investment",
                min_value=0.0,
                value=50.0
            )

            balance = st.number_input(
                "Monthly Balance",
                min_value=0.0,
                value=500.0
            )

            behaviour = st.selectbox(
                "Payment Behaviour",
                [
                    "High_spent_Small_value_payments",
                    "High_spent_Medium_value_payments",
                    "High_spent_Large_value_payments",
                    "Low_spent_Small_value_payments",
                    "Low_spent_Medium_value_payments",
                    "Low_spent_Large_value_payments"
                ]
            )

    submitted = st.form_submit_button(
        "Predict Credit Score",
        type="primary"
    )


# Prediction
if submitted:

    data = pd.DataFrame([{
        "Annual_Income": annual_income,
        "Monthly_Inhand_Salary": salary,
        "Num_Bank_Accounts": accounts,
        "Num_Credit_Card": cards,
        "Interest_Rate": interest,
        "Num_of_Loan": loans,
        "Delay_from_due_date": delay,
        "Num_of_Delayed_Payment": delayed,
        "Changed_Credit_Limit": limit,
        "Num_Credit_Inquiries": inquiries,
        "Outstanding_Debt": debt,
        "Credit_Utilization_Ratio": utilization,
        "Credit_History_Age": history,
        "Total_EMI_per_month": emi,
        "Amount_invested_monthly": investment,
        "Monthly_Balance": balance,
        "Credit_Mix": mix,
        "Payment_of_Min_Amount": payment,
        "Payment_Behaviour": behaviour
    }])

    # Feature engineering
    data["EMI_to_Salary_Ratio"] = (
        emi / salary if salary else np.nan
    )

    data["Debt_to_Annual_Income"] = (
        debt / annual_income if annual_income else np.nan
    )

    try:

        prediction = model.predict(data)[0]

        st.success(
            f"Predicted Credit Score Category — {prediction}"
        )

        # Probability calculation
        probabilities = model.predict_proba(data)[0]

        class_index = list(model.classes_).index(prediction)

        probability = float(
            probabilities[class_index]
        ) * 100

        # Gauge meter
        fig = go.Figure(go.Indicator(
            mode="gauge+number",
            value=probability,
            number={
                "suffix": "%",
                "valueformat": ".1f"
            },
            title={
                "text": f"Model Probability — {prediction}"
            },
            gauge={
                "axis": {
                    "range": [0, 100]
                },
                "bar": {
                    "color": "#2563eb"
                }
            }
        ))

        st.plotly_chart(
            fig,
            use_container_width=True
        )

        st.caption(
            "This shows the model's estimated probability "
            "for the predicted category. It is not a credit score."
        )

    except Exception as e:

        st.error("Prediction failed.")
        st.exception(e)
