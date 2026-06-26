import streamlit as st
import pandas as pd
import joblib

model = joblib.load("churn_model.pkl")
scaler = joblib.load("scaler.pkl")
columns = joblib.load("columns.pkl")

st.title("Customer Churn Predictor")

tenure = st.slider("Tenure (months)", 0, 72, 12)
monthly_charges = st.slider("Monthly Charges", 0.0, 150.0, 70.0)
total_charges = st.number_input("Total Charges", 0.0, 10000.0, 840.0)
contract = st.selectbox("Contract", ["Month-to-month", "One year", "Two year"])
internet_service = st.selectbox("Internet Service", ["DSL", "Fiber optic", "No"])

if st.button("Predict"):
    row = pd.DataFrame([dict.fromkeys(columns, 0)])
    row['tenure'] = tenure
    row['MonthlyCharges'] = monthly_charges
    row['TotalCharges'] = total_charges

    contract_col = f"Contract_{contract}"
    if contract_col in row.columns:
        row[contract_col] = 1

    internet_col = f"InternetService_{internet_service}"
    if internet_col in row.columns:
        row[internet_col] = 1

    row[['tenure', 'MonthlyCharges', 'TotalCharges']] = scaler.transform(
        row[['tenure', 'MonthlyCharges', 'TotalCharges']]
    )

    proba = model.predict_proba(row)[0][1]
    st.metric("Churn Probability", f"{proba*100:.1f}%")
    if proba > 0.5:
        st.error("High risk of churn")
    else:
        st.success("Low risk of churn")