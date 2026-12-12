from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import joblib
import pandas as pd
import streamlit as st


BASE_DIR = Path(__file__).resolve().parent


@st.cache_resource
def load_artifacts() -> Tuple[Any, Any]:
    """Load the trained churn classifier and preprocessing pipeline."""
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
    st.set_page_config(page_title="Customer Churn Prediction", page_icon="📊", layout="wide")
    model, preprocessor = load_artifacts()

    st.title("📊 Customer Churn Prediction")
    st.write(
        "Enter customer demographic, account, and service details below to predict "
        "whether the customer is likely to churn."
    )
    st.divider()
    st.subheader("Customer Information")

    col1, col2, col3 = st.columns(3)

    with col1:
        customer_id = st.text_input("Customer ID", value="CUSTOMER001")
        gender = st.selectbox("Gender", ["Male", "Female"])
        senior_citizen = st.selectbox(
            "Senior Citizen",
            [0, 1],
            format_func=lambda x: "Yes" if x == 1 else "No",
        )
        partner = st.selectbox("Partner", ["Yes", "No"])
        dependents = st.selectbox("Dependents", ["Yes", "No"])
        tenure = st.number_input("Tenure (months)", min_value=0, max_value=100, value=12)

    with col2:
        phone_service = st.selectbox("Phone Service", ["Yes", "No"])
        multiple_lines = st.selectbox("Multiple Lines", ["Yes", "No", "No phone service"])
        internet_service = st.selectbox("Internet Service", ["DSL", "Fiber optic", "No"])
        online_security = st.selectbox("Online Security", ["Yes", "No", "No internet service"])
        online_backup = st.selectbox("Online Backup", ["Yes", "No", "No internet service"])
        device_protection = st.selectbox("Device Protection", ["Yes", "No", "No internet service"])
        tech_support = st.selectbox("Tech Support", ["Yes", "No", "No internet service"])

    with col3:
        streaming_tv = st.selectbox("Streaming TV", ["Yes", "No", "No internet service"])
        streaming_movies = st.selectbox("Streaming Movies", ["Yes", "No", "No internet service"])
        contract = st.selectbox("Contract", ["Month-to-month", "One year", "Two year"])
        paperless_billing = st.selectbox("Paperless Billing", ["Yes", "No"])
        payment_method = st.selectbox(
            "Payment Method",
            [
                "Electronic check",
                "Mailed check",
                "Bank transfer (automatic)",
                "Credit card (automatic)",
            ],
        )
        monthly_charges = st.number_input("Monthly Charges ($)", min_value=0.0, value=70.0, step=0.5)
        total_charges = st.number_input("Total Charges ($)", min_value=0.0, value=840.0, step=1.0)

    if not st.button("🔮 Predict Customer Churn", type="primary", use_container_width=True):
        return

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
        col_res, col_prob = st.columns(2)
        with col_res:
            if is_churn:
                st.error("⚠️ Customer is likely to churn.")
            else:
                st.success("✅ Customer is unlikely to churn.")
        with col_prob:
            if churn_prob is not None:
                st.metric("Churn Probability", f"{churn_prob * 100:.2f}%")
                st.progress(min(max(churn_prob, 0.0), 1.0))
    except Exception as exc:
        st.error("An error occurred while making the prediction.")
        st.exception(exc)


if __name__ == "__main__":
    main()
