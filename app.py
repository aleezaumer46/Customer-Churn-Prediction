from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import joblib
import pandas as pd
import streamlit as st


BASE_DIR = Path(__file__).resolve().parent

SAMPLE_PROFILES = {
    "High Risk (Month-to-Month Fiber)": {
        "customerID": "7590-VHVEG",
        "gender": "Female",
        "SeniorCitizen": 0,
        "Partner": "No",
        "Dependents": "No",
        "tenure": 2,
        "PhoneService": "Yes",
        "MultipleLines": "No",
        "InternetService": "Fiber optic",
        "OnlineSecurity": "No",
        "OnlineBackup": "No",
        "DeviceProtection": "No",
        "TechSupport": "No",
        "StreamingTV": "Yes",
        "StreamingMovies": "Yes",
        "Contract": "Month-to-month",
        "PaperlessBilling": "Yes",
        "PaymentMethod": "Electronic check",
        "MonthlyCharges": 95.5,
        "TotalCharges": 191.0,
    },
    "Low Risk (Two-Year Loyal)": {
        "customerID": "5575-GNVDE",
        "gender": "Male",
        "SeniorCitizen": 0,
        "Partner": "Yes",
        "Dependents": "Yes",
        "tenure": 60,
        "PhoneService": "Yes",
        "MultipleLines": "Yes",
        "InternetService": "DSL",
        "OnlineSecurity": "Yes",
        "OnlineBackup": "Yes",
        "DeviceProtection": "Yes",
        "TechSupport": "Yes",
        "StreamingTV": "No",
        "StreamingMovies": "No",
        "Contract": "Two year",
        "PaperlessBilling": "No",
        "PaymentMethod": "Bank transfer (automatic)",
        "MonthlyCharges": 64.5,
        "TotalCharges": 3870.0,
    },
}


@st.cache_resource
def load_artifacts() -> Tuple[Any, Any]:
    """Load trained churn model and preprocessing pipeline."""
    model = joblib.load(BASE_DIR / "best_model.pkl")
    preprocessor = joblib.load(BASE_DIR / "preprocessor.pkl")
    return model, preprocessor


def predict_churn(
    customer_data: Dict[str, Any],
    model: Any,
    preprocessor: Any,
) -> Tuple[bool, Optional[float]]:
    """Run preprocessing and predict whether a customer is likely to churn."""
    input_df = pd.DataFrame([customer_data])
    processed = preprocessor.transform(input_df)
    prediction = model.predict(processed)[0]

    churn_probability: Optional[float] = None
    if hasattr(model, "predict_proba"):
        probs = model.predict_proba(processed)[0]
        classes = list(getattr(model, "classes_", [0, 1]))
        if 1 in classes:
            churn_probability = float(probs[classes.index(1)])
        elif "Yes" in classes:
            churn_probability = float(probs[classes.index("Yes")])
        else:
            churn_probability = float(probs[-1])

    if isinstance(prediction, str):
        is_churn = prediction.strip().lower() == "yes"
    else:
        is_churn = int(prediction) == 1

    return is_churn, churn_probability


def main() -> None:
    st.set_page_config(
        page_title="Customer Churn Prediction",
        page_icon="📊",
        layout="wide",
    )

    model, preprocessor = load_artifacts()

    if "churn_preset" not in st.session_state:
        st.session_state.churn_preset = SAMPLE_PROFILES["High Risk (Month-to-Month Fiber)"]

    with st.sidebar:
        st.header("⚡ Quick Demo Profiles")
        if st.button("🔴 Load High-Risk Customer", use_container_width=True):
            st.session_state.churn_preset = SAMPLE_PROFILES["High Risk (Month-to-Month Fiber)"]
        if st.button("🟢 Load Low-Risk Customer", use_container_width=True):
            st.session_state.churn_preset = SAMPLE_PROFILES["Low Risk (Two-Year Loyal)"]
        st.divider()
        st.caption("Model: Random Forest Classifier trained on Telco Customer Churn dataset")

    preset = st.session_state.churn_preset

    st.title("📊 Customer Churn Prediction")
    st.write(
        "Enter customer demographic, account, and service details below to predict "
        "whether the customer is likely to churn."
    )
    st.divider()
    st.subheader("Customer Information")

    col1, col2, col3 = st.columns(3)

    with col1:
        customer_id = st.text_input("Customer ID", value=preset["customerID"])
        gender = st.selectbox("Gender", ["Male", "Female"], index=0 if preset["gender"] == "Male" else 1)
        senior_citizen = st.selectbox(
            "Senior Citizen",
            [0, 1],
            index=preset["SeniorCitizen"],
            format_func=lambda x: "Yes" if x == 1 else "No",
        )
        partner = st.selectbox("Partner", ["Yes", "No"], index=0 if preset["Partner"] == "Yes" else 1)
        dependents = st.selectbox("Dependents", ["Yes", "No"], index=0 if preset["Dependents"] == "Yes" else 1)
        tenure = st.number_input("Tenure (months)", min_value=0, max_value=100, value=int(preset["tenure"]))

    with col2:
        phone_opts = ["Yes", "No"]
        multi_opts = ["Yes", "No", "No phone service"]
        net_opts = ["DSL", "Fiber optic", "No"]
        addon_opts = ["Yes", "No", "No internet service"]

        phone_service = st.selectbox("Phone Service", phone_opts, index=phone_opts.index(preset["PhoneService"]))
        multiple_lines = st.selectbox("Multiple Lines", multi_opts, index=multi_opts.index(preset["MultipleLines"]))
        internet_service = st.selectbox("Internet Service", net_opts, index=net_opts.index(preset["InternetService"]))
        online_security = st.selectbox("Online Security", addon_opts, index=addon_opts.index(preset["OnlineSecurity"]))
        online_backup = st.selectbox("Online Backup", addon_opts, index=addon_opts.index(preset["OnlineBackup"]))
        device_protection = st.selectbox("Device Protection", addon_opts, index=addon_opts.index(preset["DeviceProtection"]))
        tech_support = st.selectbox("Tech Support", addon_opts, index=addon_opts.index(preset["TechSupport"]))

    with col3:
        contract_opts = ["Month-to-month", "One year", "Two year"]
        pay_opts = [
            "Electronic check",
            "Mailed check",
            "Bank transfer (automatic)",
            "Credit card (automatic)",
        ]
        streaming_tv = st.selectbox("Streaming TV", addon_opts, index=addon_opts.index(preset["StreamingTV"]))
        streaming_movies = st.selectbox("Streaming Movies", addon_opts, index=addon_opts.index(preset["StreamingMovies"]))
        contract = st.selectbox("Contract", contract_opts, index=contract_opts.index(preset["Contract"]))
        paperless_billing = st.selectbox("Paperless Billing", ["Yes", "No"], index=0 if preset["PaperlessBilling"] == "Yes" else 1)
        payment_method = st.selectbox("Payment Method", pay_opts, index=pay_opts.index(preset["PaymentMethod"]))
        monthly_charges = st.number_input("Monthly Charges ($)", min_value=0.0, value=float(preset["MonthlyCharges"]), step=0.5)
        total_charges = st.number_input("Total Charges ($)", min_value=0.0, value=float(preset["TotalCharges"]), step=1.0)

    if st.button("🔮 Predict Customer Churn", type="primary", use_container_width=True):
        input_data = {
            "customerID": customer_id,
            "gender": gender,
            "SeniorCitizen": senior_citizen,
            "Partner": partner,
            "Dependents": dependents,
            "tenure": tenure,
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
            "PaperlessBilling": paperless_billing,
            "PaymentMethod": payment_method,
            "MonthlyCharges": monthly_charges,
            "TotalCharges": total_charges,
        }

        try:
            is_churn, churn_prob = predict_churn(input_data, model, preprocessor)

            st.divider()
            st.subheader("Prediction Result")
            m1, m2 = st.columns(2)
            with m1:
                if is_churn:
                    st.error("⚠️ Customer is likely to churn.")
                else:
                    st.success("✅ Customer is unlikely to churn.")
            with m2:
                if churn_prob is not None:
                    st.metric("Churn Probability", f"{churn_prob * 100:.2f}%")
                    st.progress(min(max(churn_prob, 0.0), 1.0))
        except Exception as exc:
            st.error("An error occurred while making the prediction.")
            st.exception(exc)


if __name__ == "__main__":
    main()
