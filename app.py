"""Streamlit web app: paste an email/SMS and classify it as spam or not.

Run from the project root:
    streamlit run app.py
"""
import pickle
from pathlib import Path

import streamlit as st

from src.preprocess import transform_text

MODEL_DIR = Path(__file__).resolve().parent / "models"


@st.cache_resource
def load_model():
    with open(MODEL_DIR / "vectorizer.pkl", "rb") as f:
        tfidf = pickle.load(f)
    with open(MODEL_DIR / "model.pkl", "rb") as f:
        model = pickle.load(f)
    return tfidf, model


tfidf, model = load_model()

st.title("Email/SMS Spam Classifier")
input_sms = st.text_area("Enter the message")

if st.button("Predict"):
    if not input_sms.strip():
        st.warning("Please enter a message first.")
    else:
        vector_input = tfidf.transform([transform_text(input_sms)])
        result = model.predict(vector_input)[0]
        if result == 1:
            st.error("Spam")
        else:
            st.success("Not Spam")
