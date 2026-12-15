
import streamlit as st
import pandas as pd
import joblib


model = joblib.load("bank_churn_model.pkl.gz")

st.title("Bank Customer Churn Prediction")

st.write("Predict whether a customer will leave the bank.")

credit_score = st.number_input("Credit Score", 300, 900, 650)

geography = st.selectbox(
    "Geography", ["France", "Germany", "Spain"]
)

gender = st.selectbox(
    "Gender", ["Male", "Female"]
)

age = st.number_input("Age", 18, 100, 40)

tenure = st.number_input("Tenure", 0, 10, 5)

balance = st.number_input("Account Balance", min_value=0.0)

products = st.number_input("Number of Products", 1, 4, 2)

credit_card = st.selectbox("Has Credit Card", [1, 0])

active = st.selectbox("Is Active Member", [1, 0])

salary = st.number_input("Estimated Salary", min_value=0.0)

if st.button("Predict Customer Churn"):

    customer = pd.DataFrame([{
        "CreditScore": credit_score,
        "Geography": geography,
        "Gender": gender,
        "Age": age,
        "Tenure": tenure,
        "Balance": balance,
        "NumOfProducts": products,
        "HasCrCard": credit_card,
        "IsActiveMember": active,
        "EstimatedSalary": salary
    }])

    prediction = model.predict(customer)[0]

    probability = model.predict_proba(customer)[0][1]

    st.metric(
        "Churn Probability",
        f"{probability * 100:.2f}%"
    )

    if prediction == 1:
        st.error("Customer is likely to CHURN")
    else:
        st.success("Customer is likely to STAY")
