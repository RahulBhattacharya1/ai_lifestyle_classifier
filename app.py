import streamlit as st
import pandas as pd
import joblib

# Load model
model = joblib.load("models/lifestyle_model.pkl")

st.title("AI Country Lifestyle Classifier")

# User input
personal_care = st.slider("Personal care (minutes)", 0, 600, 120)
sleep = st.slider("Sleep (minutes)", 0, 1200, 480)
eating = st.slider("Eating (minutes)", 0, 300, 90)
work = st.slider("Employment (minutes)", 0, 600, 240)
leisure = st.slider("Leisure (minutes)", 0, 600, 180)

# Prepare input
X_new = pd.DataFrame([[0, personal_care, sleep, eating, work, leisure]],
                     columns=["SEX", "Personal care", "Sleep", "Eating",
                              "Employment, related activities and travel as part of/during main and second job",
                              "Leisure, social and associative life"])

# Prediction
prediction = model.predict(X_new)[0]
st.write("Predicted Country Code:", prediction)
