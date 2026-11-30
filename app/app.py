import streamlit as st
from sklearn.datasets import load_iris
import predict

iris = load_iris()

st.title("Iris Species Prediction")
st.write("Enter the measurments of an iris flower")

sepal_length = st.number_input("Sepal length (cm)")
sepal_width = st.number_input("Sepal width (cm)")
petal_length = st.number_input("Petal length (cm)")
petal_width = st.number_input("Petal width (cm)")

if st.button("Predict"):
    features = [[sepal_length, sepal_width, petal_length, petal_width]]
    result = iris.target_names[predict.makePrediction(features)]
    st.write("Predicted species: ", result)
