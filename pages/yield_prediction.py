import streamlit as st
import pandas as pd
from sklearn.linear_model import LinearRegression

st.title("Crop Yield Prediction")

data=pd.read_csv(
"pages/data/agriculture.csv"
)

X=data[
[
"Rainfall",
"Temperature",
"Humidity",
"Nitrogen"
]
]

y=data["Yield"]

model=LinearRegression()

model.fit(X,y)

rain=st.number_input(
"Rainfall"
)

temp=st.number_input(
"Temperature"
)

hum=st.number_input(
"Humidity"
)

nit=st.number_input(
"Nitrogen"
)

if st.button(
"Predict"
):

 result=model.predict(
 [[rain,temp,hum,nit]]
 )

 st.success(
 f"Yield={result[0]}"
 )
