import streamlit as st
import pandas as pd
from sklearn.neighbors import NearestNeighbors

# Page Title
st.title("🌾 Similar Farm Recommendation")

# Read Dataset
data = pd.read_csv("pages/data/agriculture.csv")

# Select Features
X = data[["Rainfall", "Nitrogen"]]

# Train KNN Model
knn = NearestNeighbors(n_neighbors=3)
knn.fit(X)

# User Input
rainfall = st.number_input("Rainfall")
nitrogen = st.number_input("Nitrogen")

# Button
if st.button("Recommend Farm"):

    distance, index = knn.kneighbors([[rainfall, nitrogen]])

    st.subheader("Most Similar Farms")

    st.dataframe(data.iloc[index[0]])