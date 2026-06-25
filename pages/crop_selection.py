import streamlit as st
import pandas as pd
from sklearn.tree import DecisionTreeClassifier

# Page Title
st.title("🌾 Crop Selection")

# Read Dataset
data = pd.read_csv("pages/data/agriculture.csv")

# Add Crop Column
data["Crop"] = [
    "Rice",
    "Wheat",
    "Rice",
    "Corn",
    "Rice",
    "Corn",
    "Wheat",
    "Rice"
]

# Input Features
X = data[["Rainfall", "Temperature"]]

# Output
y = data["Crop"]

# Train Model
model = DecisionTreeClassifier()
model.fit(X, y)

# User Input
rainfall = st.number_input("Rainfall")
temperature = st.number_input("Temperature")

# Button
if st.button("Recommend Crop"):

    crop = model.predict([[rainfall, temperature]])

    st.success("Recommended Crop: " + crop[0])