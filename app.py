import streamlit as st
import pandas as pd
import numpy as np
import joblib
import os

# ------------------ PAGE CONFIG ------------------
st.set_page_config(
    page_title="ML Prediction App",
    page_icon="🧠",
    layout="centered"
)

# ------------------ MODEL PATH ------------------
MODEL_PATH = r"C:\Users\intel\Desktop\coivd\MODEL (1).PKL"
# 👆 change path ONLY if your file is in a different folder

# ------------------ LOAD MODEL ------------------
def load_model():
    if not os.path.exists(MODEL_PATH):
        st.error(f"❌ Model file not found:\n{MODEL_PATH}")
        st.stop()

    try:
        model = joblib.load(MODEL_PATH)
        return model
    except Exception as e:
        st.error("❌ Failed to load model")
        st.code(str(e))
        st.stop()

model = load_model()

# ------------------ FEATURE HANDLING ------------------
if hasattr(model, "feature_names_in_"):
    FEATURES = list(model.feature_names_in_)
    feature_mode = "auto"
else:
    # Fallback: ask user for number of features
    st.warning("⚠️ Model has no feature names. Using manual input mode.")
    feature_mode = "manual"

# ------------------ UI ------------------
st.markdown("""
<style>
.container {
    background:white;
    padding:30px;
    border-radius:16px;
    box-shadow:0 10px 30px rgba(0,0,0,0.1);
}
.title {
    text-align:center;
    font-size:32px;
    font-weight:700;
    color:#0d47a1;
}
.result {
    margin-top:20px;
    padding:18px;
    border-radius:12px;
    background:#e8f5e9;
    font-size:20px;
    font-weight:600;
    text-align:center;
}
</style>
""", unsafe_allow_html=True)

st.markdown("<div class='container'><div class='title'>🧠 ML Prediction System</div>", unsafe_allow_html=True)

# ------------------ INPUTS ------------------
input_values = []

if feature_mode == "auto":
    st.subheader("Enter Feature Values")
    for f in FEATURES:
        input_values.append(st.number_input(f, value=0.0))
    input_df = pd.DataFrame([input_values], columns=FEATURES)
else:
    n_features = st.number_input(
        "Number of input features",
        min_value=1,
        max_value=100,
        value=5,
        step=1
    )
    for i in range(n_features):
        input_values.append(
            st.number_input(f"Feature {i+1}", value=0.0)
        )
    input_df = np.array(input_values).reshape(1, -1)

# ------------------ PREDICT ------------------
if st.button("🚀 Predict"):
    try:
        prediction = model.predict(input_df)

        if hasattr(model, "predict_proba"):
            proba = model.predict_proba(input_df)
            confidence = np.max(proba) * 100
            st.markdown(
                f"<div class='result'>Prediction: {prediction[0]}<br>"
                f"Confidence: {confidence:.2f}%</div>",
                unsafe_allow_html=True
            )
        else:
            st.markdown(
                f"<div class='result'>Prediction: {prediction[0]}</div>",
                unsafe_allow_html=True
            )

    except Exception as e:
        st.error("❌ Prediction failed")
        st.code(str(e))

st.markdown("</div>", unsafe_allow_html=True)
