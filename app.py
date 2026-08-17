"""
app.py
------
Streamlit dashboard for the Telco Customer Churn prediction model.

Run locally with:
    streamlit run app.py

Requires churn_model.pkl to exist in the same folder (produced by
running train_model.py first).
"""

import streamlit as st
import pandas as pd
import joblib
import os

st.set_page_config(
    page_title="Customer Churn Predictor",
    page_icon="📊",
    layout="centered",
)

MODEL_PATH = "churn_model.pkl"

# ---------------------------------------------------------------------------
# Load the trained model (cached so it only loads once per session)
# ---------------------------------------------------------------------------
@st.cache_resource
def load_model():
    if not os.path.exists(MODEL_PATH):
        return None
    return joblib.load(MODEL_PATH)

artifact = load_model()

st.title("📊 Customer Churn Predictor")
st.write(
    "This app predicts whether a telecom customer is likely to **churn** "
    "(cancel their subscription) based on their account details. "
    "Fill in the fields below and click **Predict**. By: Gelana Abdisa, Head, Dept. "
    "of Computer Science @ Jimma University | MSc Artificial Intelligence | Lecturer & ML/DL researcher"
)

if artifact is None:
    st.error(
        f"Could not find `{MODEL_PATH}`. Please run `python train_model.py` "
        "first to train and save the model, then restart this app."
    )
    st.stop()

pipeline = artifact["pipeline"]
categorical_features = artifact["categorical_features"]
category_values = artifact["category_values"]
feature_columns = artifact["feature_columns"]

st.divider()

# ---------------------------------------------------------------------------
# Build the input form
# ---------------------------------------------------------------------------
st.subheader("Customer details")

col1, col2 = st.columns(2)

with col1:
    gender = st.selectbox("Gender", category_values.get("gender", ["Male", "Female"]))
    senior_citizen = st.selectbox("Senior Citizen", ["No", "Yes"])
    partner = st.selectbox("Has Partner", category_values.get("Partner", ["Yes", "No"]))
    dependents = st.selectbox("Has Dependents", category_values.get("Dependents", ["Yes", "No"]))
    tenure = st.slider("Tenure (months with the company)", 0, 72, 12)
    phone_service = st.selectbox("Phone Service", category_values.get("PhoneService", ["Yes", "No"]))
    multiple_lines = st.selectbox("Multiple Lines", category_values.get("MultipleLines", ["No", "Yes", "No phone service"]))
    internet_service = st.selectbox("Internet Service", category_values.get("InternetService", ["DSL", "Fiber optic", "No"]))
    online_security = st.selectbox("Online Security", category_values.get("OnlineSecurity", ["No", "Yes", "No internet service"]))
    online_backup = st.selectbox("Online Backup", category_values.get("OnlineBackup", ["No", "Yes", "No internet service"]))

with col2:
    device_protection = st.selectbox("Device Protection", category_values.get("DeviceProtection", ["No", "Yes", "No internet service"]))
    tech_support = st.selectbox("Tech Support", category_values.get("TechSupport", ["No", "Yes", "No internet service"]))
    streaming_tv = st.selectbox("Streaming TV", category_values.get("StreamingTV", ["No", "Yes", "No internet service"]))
    streaming_movies = st.selectbox("Streaming Movies", category_values.get("StreamingMovies", ["No", "Yes", "No internet service"]))
    contract = st.selectbox("Contract Type", category_values.get("Contract", ["Month-to-month", "One year", "Two year"]))
    paperless_billing = st.selectbox("Paperless Billing", category_values.get("PaperlessBilling", ["Yes", "No"]))
    payment_method = st.selectbox("Payment Method", category_values.get("PaymentMethod", [
        "Electronic check", "Mailed check", "Bank transfer (automatic)", "Credit card (automatic)"
    ]))
    monthly_charges = st.number_input("Monthly Charges ($)", min_value=0.0, max_value=200.0, value=70.0, step=0.5)
    total_charges = st.number_input("Total Charges ($)", min_value=0.0, max_value=10000.0, value=float(tenure * monthly_charges), step=1.0)

st.divider()

# ---------------------------------------------------------------------------
# Predict
# ---------------------------------------------------------------------------
if st.button("Predict Churn", type="primary", use_container_width=True):
    input_dict = {
        "gender": gender,
        "SeniorCitizen": 1 if senior_citizen == "Yes" else 0,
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

    input_df = pd.DataFrame([input_dict])[feature_columns]

    prediction = pipeline.predict(input_df)[0]
    probability = pipeline.predict_proba(input_df)[0][1]

    st.subheader("Result")
    if prediction == 1:
        st.error(f"⚠️ This customer is **likely to churn**. (Probability: {probability:.1%})")
    else:
        st.success(f"✅ This customer is **likely to stay**. (Churn probability: {probability:.1%})")

    st.progress(min(max(probability, 0.0), 1.0))
    st.caption(
        "This prediction is based on a Random Forest model trained on the "
        "Telco Customer Churn dataset. It is a portfolio/demo project and "
        "should not be used for real business decisions without further validation."
    )

st.divider()
st.caption("Built with Streamlit · scikit-learn · Random Forest · Telco Customer Churn dataset: · By Gelana Abdisa(MSc in AI)")
