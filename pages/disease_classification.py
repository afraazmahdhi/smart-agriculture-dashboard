import streamlit as st
import pandas as pd
from sklearn.ensemble import RandomForestClassifier

# Page Title
st.title("🌿 Disease Classification")

# Read Dataset
data = pd.read_csv("pages/data/agriculture.csv")

# Create Disease Name Column
data["DiseaseName"] = [
    "Leaf Spot",
    "Healthy",
    "Rust",
    "Healthy",
    "Leaf Spot",
    "Blight",
    "Healthy",
    "Rust"
]

# Input Features
X = data[["Temperature", "Humidity", "SoilPH"]]

# Output
y = data["DiseaseName"]

# Train Model
model = RandomForestClassifier(random_state=42)
model.fit(X, y)

# User Input
temperature = st.number_input("Temperature")
humidity = st.number_input("Humidity")
soilph = st.number_input("Soil PH")

# Button
if st.button("Classify Disease"):

    prediction = model.predict([[temperature, humidity, soilph]])

    disease = prediction[0]

    if disease == "Healthy":
        st.success("✅ Crop is Healthy")
    else:
        st.error("🌿 Predicted Disease: " + disease)