import os
from typing import Dict, Tuple

import pandas as pd
import requests
import streamlit as st

API_URL = os.getenv("CHURN_API_URL", "http://localhost:8000/predict")
PAGE_TITLE = "Churn Control Room"
PAGE_ICON = "📡"

CATEGORICAL_OPTIONS = {
    "gender": ["Female", "Male"],
    "Partner": ["Yes", "No"],
    "Dependents": ["Yes", "No"],
    "PhoneService": ["Yes", "No"],
    "MultipleLines": ["No", "Yes", "No phone service"],
    "InternetService": ["DSL", "Fiber optic", "No"],
    "OnlineSecurity": ["No", "Yes", "No internet service"],
    "OnlineBackup": ["No", "Yes", "No internet service"],
    "DeviceProtection": ["No", "Yes", "No internet service"],
    "TechSupport": ["No", "Yes", "No internet service"],
    "StreamingTV": ["No", "Yes", "No internet service"],
    "StreamingMovies": ["No", "Yes", "No internet service"],
    "Contract": ["Month-to-month", "One year", "Two year"],
    "PaperlessBilling": ["Yes", "No"],
    "PaymentMethod": [
        "Electronic check",
        "Mailed check",
        "Bank transfer (automatic)",
        "Credit card (automatic)",
    ],
}

DEFAULT_CUSTOMER = {
    "gender": "Female",
    "SeniorCitizen": 0,
    "Partner": "Yes",
    "Dependents": "No",
    "tenure": 12,
    "PhoneService": "Yes",
    "MultipleLines": "No",
    "InternetService": "Fiber optic",
    "OnlineSecurity": "No",
    "OnlineBackup": "Yes",
    "DeviceProtection": "No",
    "TechSupport": "No",
    "StreamingTV": "Yes",
    "StreamingMovies": "No",
    "Contract": "Month-to-month",
    "PaperlessBilling": "Yes",
    "PaymentMethod": "Electronic check",
    "MonthlyCharges": 75.3,
    "TotalCharges": 900.5,
}


def render_sidebar() -> Tuple[float, Dict[str, str]]:
    st.sidebar.header("Configuration")
    st.sidebar.markdown(
        "Configure API access and the decision threshold used to map probabilities to"
        " churn / retain labels."
    )

    api_url = st.sidebar.text_input("Prediction API URL", API_URL)
    threshold = st.sidebar.slider("Decision Threshold", 0.1, 0.9, 0.5, 0.01)

    st.sidebar.divider()
    st.sidebar.caption(
        "Need a sample payload? Export the current form values as JSON via the"
        " button below."
    )

    return threshold, {"api_url": api_url}


def collect_customer_inputs() -> Dict[str, object]:
    st.subheader("Customer Profile")
    cols = st.columns(2)

    gender = cols[0].selectbox("Gender", CATEGORICAL_OPTIONS["gender"], index=0)
    senior = cols[1].selectbox("Senior Citizen", [0, 1], index=DEFAULT_CUSTOMER["SeniorCitizen"])

    partner = cols[0].selectbox("Partner", CATEGORICAL_OPTIONS["Partner"], index=0)
    dependents = cols[1].selectbox("Dependents", CATEGORICAL_OPTIONS["Dependents"], index=1)

    tenure = cols[0].number_input("Tenure (months)", min_value=0, max_value=72, value=DEFAULT_CUSTOMER["tenure"])
    monthly_charges = cols[1].number_input(
        "Monthly Charges",
        min_value=0.0,
        max_value=200.0,
        value=float(DEFAULT_CUSTOMER["MonthlyCharges"]),
    )

    total_charges = cols[0].number_input(
        "Total Charges",
        min_value=0.0,
        max_value=10000.0,
        value=float(DEFAULT_CUSTOMER["TotalCharges"]),
    )

    phone_service = cols[1].selectbox("Phone Service", CATEGORICAL_OPTIONS["PhoneService"], index=0)
    multiple_lines = cols[0].selectbox("Multiple Lines", CATEGORICAL_OPTIONS["MultipleLines"], index=0)

    internet_service = cols[1].selectbox("Internet Service", CATEGORICAL_OPTIONS["InternetService"], index=1)
    online_security = cols[0].selectbox("Online Security", CATEGORICAL_OPTIONS["OnlineSecurity"], index=0)
    online_backup = cols[1].selectbox("Online Backup", CATEGORICAL_OPTIONS["OnlineBackup"], index=1)
    device_protection = cols[0].selectbox("Device Protection", CATEGORICAL_OPTIONS["DeviceProtection"], index=0)
    tech_support = cols[1].selectbox("Tech Support", CATEGORICAL_OPTIONS["TechSupport"], index=0)
    streaming_tv = cols[0].selectbox("Streaming TV", CATEGORICAL_OPTIONS["StreamingTV"], index=1)
    streaming_movies = cols[1].selectbox("Streaming Movies", CATEGORICAL_OPTIONS["StreamingMovies"], index=0)

    contract = cols[0].selectbox("Contract", CATEGORICAL_OPTIONS["Contract"], index=0)
    paperless = cols[1].selectbox("Paperless Billing", CATEGORICAL_OPTIONS["PaperlessBilling"], index=0)
    payment = cols[0].selectbox("Payment Method", CATEGORICAL_OPTIONS["PaymentMethod"], index=0)

    return {
        "gender": gender,
        "SeniorCitizen": int(senior),
        "Partner": partner,
        "Dependents": dependents,
        "tenure": int(tenure),
        "PhoneService": phone_service,
        "MultipleLines": multiple_lines,
        "InternetService": internet_service,
        "OnlineSecurity": online_security,
        "OnlineBackup": online_backup,
        "DeviceProtection": device_protection,
        "TechSupport": tech_support,
        "StreamingTV": streaming_tv,
        "StreamingMovies": streaming_movies,
        "Contract": contract,
        "PaperlessBilling": paperless,
        "PaymentMethod": payment,
        "MonthlyCharges": float(monthly_charges),
        "TotalCharges": float(total_charges),
    }


def request_prediction(customer_payload: Dict[str, object], api_url: str, threshold: float):
    payload = {"threshold": threshold, "customers": [customer_payload]}
    response = requests.post(api_url, json=payload, timeout=10)
    response.raise_for_status()
    return response.json()


def render_prediction_card(probability: float, threshold: float):
    label = "Churn" if probability >= threshold else "Retain"
    color = "#d7263d" if label == "Churn" else "#1a936f"
    st.markdown(
        f"""
        <div style="background:{color}; padding:1.5rem; border-radius:1rem; color:white;">
            <h2 style="margin:0;">{label}</h2>
            <p style="margin:0; font-size:1.1rem;">Probability: {probability:.2%}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def main():
    st.set_page_config(page_title=PAGE_TITLE, page_icon=PAGE_ICON, layout="wide")
    st.title(PAGE_TITLE)
    st.caption("Submit a customer record, score it against the FastAPI service, and review the churn probability in seconds.")

    threshold, config = render_sidebar()
    customer_payload = collect_customer_inputs()

    st.divider()
    col_left, col_right = st.columns([1, 1])
    if col_left.button("Score Customer", type="primary"):
        try:
            result = request_prediction(customer_payload, config["api_url"], threshold)
            probability = result["predictions"][0]
            render_prediction_card(probability, threshold)

            summary_df = pd.DataFrame([
                {
                    "Probability": probability,
                    "Decision": "Churn" if probability >= threshold else "Retain",
                    "Threshold": threshold,
                }
            ])
            st.dataframe(summary_df, use_container_width=True, hide_index=True)

            with st.expander("Show API payload"):
                st.json({"threshold": threshold, "customers": [customer_payload]})

            with st.expander("Show API response"):
                st.json(result)
        except requests.HTTPError as err:
            st.error(f"API returned an error: {err.response.status_code} {err.response.text}")
        except requests.RequestException as err:
            st.error(f"Could not reach API at {config['api_url']}: {err}")

    with col_right.expander("Download payload as JSON"):
        st.json({"threshold": threshold, "customers": [customer_payload]})


if __name__ == "__main__":
    main()
