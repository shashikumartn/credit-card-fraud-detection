import streamlit as st
import pandas as pd
import joblib

# --- 1. Load Model and Columns ---
try:
    model = joblib.load('fraud_model.joblib')
    model_columns = joblib.load('model_columns.joblib')
except FileNotFoundError:
    st.error("Error: Model files not found. Please run 'train.py' first.")
    st.stop()

# --- 2. Web App Interface ---
st.title("💳 Credit Card Fraud Detection")
st.write("""
This app uses a Logistic Regression model (trained on the project notebook's best configuration) 
to predict credit card fraud.
""")

uploaded_file = st.file_uploader("Upload a CSV file for prediction", type=["csv"])

if uploaded_file is not None:
    # Load the uploaded data
    data = pd.read_csv(uploaded_file)
    st.write("Uploaded Data (first 5 rows):")
    st.dataframe(data.head())

    # --- 3. Preprocessing (MUST match training) ---
    try:
        # Keep a copy for displaying results
        display_data = data.copy()

        # Check for 'Time' column to perform feature engineering
        if 'Time' in data.columns:
            Delta_Time = pd.to_timedelta(data['Time'], unit='s')
            data['Time_Hour'] = (Delta_Time.dt.components.hours).astype(int)
            data = data.drop('Time', axis=1)
        else:
            st.warning("Warning: 'Time' column not found. Assuming data is already preprocessed.")

        # Ensure all required columns are present and in the correct order
        # This handles cases where the uploaded CSV might be missing columns
        # or has extra ones (like 'Class')
        data_to_predict = pd.DataFrame(columns=model_columns)
        for col in model_columns:
            if col in data.columns:
                data_to_predict[col] = data[col]
            else:
                # If a feature is missing, fill with 0 (or mean, but 0 is simpler for PCA)
                data_to_predict[col] = 0 
        
        # Re-order to be 100% sure
        data_to_predict = data_to_predict[model_columns]


        # --- 4. Make Predictions ---
        predictions = model.predict(data_to_predict)
        probabilities = model.predict_proba(data_to_predict)[:, 1]

        # --- 5. Display Results ---
        display_data['Prediction'] = ['Fraud' if p == 1 else 'Not Fraud' for p in predictions]
        display_data['Fraud Probability'] = probabilities
        
        st.write("---")
        st.header("Predictions")

        # Show only the results for fraudulent transactions for clarity
        fraud_results = display_data[display_data['Prediction'] == 'Fraud']
        if fraud_results.empty:
            st.success("✅ No fraudulent transactions were detected in the uploaded file.")
        else:
            st.warning(f"🚨 Found {len(fraud_results)} potential fraudulent transactions!")
            st.dataframe(fraud_results)
        
        st.write("---")
        st.header("All Data with Predictions")
        st.dataframe(display_data)

    except Exception as e:
        st.error(f"An error occurred during prediction: {e}")