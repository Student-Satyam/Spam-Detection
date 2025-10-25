import streamlit as st
import pandas as pd
import numpy as np
import joblib

# Load model and feature list
model = joblib.load("spam_model.pkl")
features = joblib.load("features.pkl")

st.title("📧 Email Spam Classifier")

# ---- Manual message input ----
st.subheader("Check a single message manually")
manual_text = st.text_area("Type your message here:")

if st.button("Predict Single Message"):
    if manual_text.strip() == "":
        st.warning("Please enter a message first!")
    else:
        # Create feature vector
        input_vector = np.zeros(len(features))
        word_counts = manual_text.lower().split()
        for idx, word in enumerate(features):
            input_vector[idx] = word_counts.count(word)
        input_vector = input_vector.reshape(1, -1)
        
        # Prediction
        pred = model.predict(input_vector)[0]
        result = "Spam 🚨" if pred == 1 else "Not Spam ✅"
        st.success(f"Prediction: {result}")

st.markdown("---")

# ---- CSV file upload ----
st.subheader("Predict multiple messages via CSV upload")
uploaded_file = st.file_uploader("Upload a CSV file with the same columns as training data", type=["csv"])

if uploaded_file is not None:
    df = pd.read_csv(uploaded_file)
    
    if 'Prediction' in df.columns:
        df = df.drop(columns=['Prediction'], errors='ignore')
    
    # Make sure the CSV has all features
    for col in features:
        if col not in df.columns:
            df[col] = 0  # Fill missing features with 0
    
    X = df[features]
    
    predictions = model.predict(X)
    df['Prediction'] = predictions
    
    st.success("✅ Predictions added to the dataframe")
    st.dataframe(df.head())
    
    # Allow download
    csv = df.to_csv(index=False).encode('utf-8')
    st.download_button(
        label="Download predictions as CSV",
        data=csv,
        file_name="predictions.csv",
        mime="text/csv"
    )
