import streamlit as st
import numpy as np
import pandas as pd
import pickle

# Load model & scaler
model = pickle.load(open("fraud_model.pkl", "rb"))
scaler = pickle.load(open("scaler.pkl", "rb"))

# Load dataset to get feature names
df = pd.read_csv("credit card data.csv")
feature_names = df.drop("Class", axis=1).columns

st.title("💳 Credit Card Fraud Detection System")
st.write("Enter transaction details:")

input_data = []

for col in feature_names:
    if col == "Amount":
        val = st.number_input(col, value=100.0)
        val = scaler.transform([[val]])[0][0]
    else:
        val = st.number_input(col, value=0.0)
    input_data.append(val)

if st.button("Predict Transaction"):
    input_array = np.array(input_data).reshape(1, -1)
    prediction = model.predict(input_array)[0]
    
    if prediction == 1:
        st.error("🚨 Fraudulent Transaction Detected")
    else:
        st.success("✅ Legitimate Transaction")