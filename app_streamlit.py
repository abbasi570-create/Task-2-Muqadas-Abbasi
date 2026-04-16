import streamlit as st
import pandas as pd
from sklearn.datasets import load_iris
from sklearn.linear_model import LogisticRegression

# Load data
iris = load_iris()
X = pd.DataFrame(iris.data, columns=iris.feature_names)
y = iris.target

# Train model
model = LogisticRegression(max_iter=200)
model.fit(X, y)

# UI
st.title("🌸 Iris Flower Classifier")

st.write("Enter flower measurements:")

sepal_length = st.number_input("Sepal Length", 0.0)
sepal_width = st.number_input("Sepal Width", 0.0)
petal_length = st.number_input("Petal Length", 0.0)
petal_width = st.number_input("Petal Width", 0.0)

if st.button("Predict"):
    input_data = pd.DataFrame([[sepal_length, sepal_width, petal_length, petal_width]],
                              columns=X.columns)

    prediction = model.predict(input_data)
    result = iris.target_names[prediction[0]]

    st.success(f"🌼 This flower is: {result.capitalize()}")