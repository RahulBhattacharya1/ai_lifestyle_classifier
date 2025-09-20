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

# Ensure X_new has exactly the columns the model expects
import numpy as np

# If model was trained with a pandas DataFrame, this exists:
expected_cols = getattr(model, "feature_names_in_", None)

if expected_cols is None:
    st.error("Model missing feature_names_in_. Retrain with a DataFrame or use Option B below.")
else:
    # Add any missing columns as 0, and order columns to match the model
    for c in expected_cols:
        if c not in X_new.columns:
            X_new[c] = 0
    # Drop any extra columns not seen during training
    X_new = X_new.reindex(columns=expected_cols, fill_value=0)
    # Safety: cast to numeric and fill NaNs
    X_new = X_new.apply(pd.to_numeric, errors="coerce").fillna(0)

# Prediction
prediction = model.predict(X_new)[0]
st.write("Predicted Country Code:", prediction)
