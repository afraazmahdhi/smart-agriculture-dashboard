import streamlit as st
import pandas as pd
from sklearn.linear_model import LogisticRegression

# Page Title
st.title("🌿 Crop Disease Detection")

# Read Dataset
data = pd.read_csv("pages/data/agriculture.csv")

# Input Features
X = data[["Temperature", "Humidity", "SoilPH"]]

# Output
y = data["Disease"]

# Train Model
model = LogisticRegression()
model.fit(X, y)

# User Inputs
temperature = st.number_input("Temperature")
humidity = st.number_input("Humidity")
soilph = st.number_input("Soil PH")

# Predict Button
if st.button("Detect Disease"):

    prediction = model.predict([[temperature, humidity, soilph]])

    if prediction[0] == 1:
        st.error("⚠️ Disease Detected")
    else:
        st.success("✅ Healthy Crop")