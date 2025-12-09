
#streamlit run app.py
# -*- coding: utf-8 -*-
import streamlit as st
import pandas as pd
import pickle
import numpy as np

# ==========================================
# 1. Page Configuration
# ==========================================
st.set_page_config(
    page_title="CHF patients Delirium Risk Prediction Calculator",
    layout="centered",
    initial_sidebar_state="expanded"
)

st.title("CHF patients Delirium Risk Prediction Calculator")
st.markdown("Please input patient clinical metrics in the sidebar and click the prediction button below.")
st.markdown("---")

# ==========================================
# 2. Load the Model
# ==========================================
# NOTE: Make sure this filename matches your actual model file.
# You can change it to 'rf_model.pkl' if you want to use the Random Forest model.
MODEL_FILENAME = 'xgb_model.pkl'

try:
    with open(MODEL_FILENAME, 'rb') as file:
        model = pickle.load(file)
    print(f"Successfully loaded model: {MODEL_FILENAME}")
except FileNotFoundError:
    st.error(f"Error: Could not find model file '{MODEL_FILENAME}'.")
    st.warning(f"Please copy the model file to the current folder and ensure the filename is {MODEL_FILENAME}")
    st.stop()

# ==========================================
# 3. Sidebar: Patient Input
# ==========================================
st.sidebar.header("Patient Clinical Metrics")

# --- Part 1: Binary Variables (Checkboxes) ---
st.sidebar.subheader("Clinical Status")

# PNA = Pneumonia
pna_input = st.sidebar.checkbox('PNA (Pneumonia?)', value=False)
aki_input = st.sidebar.checkbox('AKI (Acute Kidney Injury?)', value=False)
crrt_input = st.sidebar.checkbox('CRRT (Continuous Renal Replacement Therapy?)', value=False)
sedative_input = st.sidebar.checkbox('Sedative (Use of sedatives?)', value=False)
sepsis_input = st.sidebar.checkbox('Sepsis (Diagnosis of sepsis?)', value=False)

# --- Part 2: Continuous/Ordinal Variables (Numeric Inputs) ---
st.sidebar.subheader("Physiological Parameters & Scores")

age_input = st.sidebar.number_input('Age (Years)', min_value=18, max_value=120, value=65)
mbp_input = st.sidebar.number_input('MBP (Mean Arterial Pressure, mmHg)', min_value=20.0, max_value=250.0, value=85.0, step=0.1)
po2_input = st.sidebar.number_input('PO2 (Partial Pressure of Oxygen, mmHg)', min_value=10.0, max_value=600.0, value=100.0, step=1.0)
si_input = st.sidebar.number_input('SI (Shock Index)', min_value=0.1, max_value=5.0, value=0.7, step=0.05)

st.sidebar.markdown("---")
# Sliders for scores
gcs_input = st.sidebar.slider('GCS (Glasgow Coma Scale)', min_value=3, max_value=15, value=15, help="3 is worst, 15 is normal")
sofa_input = st.sidebar.slider('SOFA (Sequential Organ Failure Assessment)', min_value=0, max_value=24, value=2)
charlson_input = st.sidebar.slider('Charlson (Comorbidity Index)', min_value=0, max_value=15, value=1)
oasis_input = st.sidebar.slider('OASIS (Severity Score)', min_value=0, max_value=100, value=20)

# ==========================================
# 4. Data Processing
# ==========================================
# 1. Collect inputs into a dictionary
input_data = {
    'AKI': 1 if aki_input else 0,
    'Age': age_input,
    'CRRT': 1 if crrt_input else 0,
    'Charlson': charlson_input,
    'GCS': gcs_input,
    'MBP': mbp_input,
    'OASIS': oasis_input,
    'PNA': 1 if pna_input else 0,
    'PO2': po2_input,
    'SI': si_input,
    'SOFA': sofa_input,
    'Sedative': 1 if sedative_input else 0,
    'Sepsis': 1 if sepsis_input else 0
}

# 2. Convert to Pandas DataFrame
input_df = pd.DataFrame([input_data])

# 3. CRITICAL: Enforce exact column order matching training data
expected_order = [
    'AKI', 'Age', 'CRRT', 'Charlson', 'GCS', 'MBP', 'OASIS', 
    'PNA', 'PO2', 'SI', 'SOFA', 'Sedative', 'Sepsis'
]
input_df = input_df[expected_order]

# ==========================================
# 5. Prediction & Display
# ==========================================
st.subheader("Current Patient Data")
st.dataframe(input_df)

if st.button('Start Risk Prediction', type="primary"):
    try:
        # Check if model supports probability prediction
        if hasattr(model, 'predict_proba'):
            # Get probability for class 1 (Adverse Event)
            probs = model.predict_proba(input_df)
            risk_score = probs[:, 1][0] 
            
            st.success(f"Prediction Result: Probability of adverse outcome is {risk_score:.2%}")
            st.progress(int(risk_score * 100))
            
            # Risk stratification logic
            if risk_score > 0.5:
                st.error("High Risk: Close monitoring and intervention recommended.")
            elif risk_score > 0.3:
                st.warning("Moderate Risk: Increased surveillance recommended.")
            else:
                st.info("Low Risk: Routine care.")
        
        # Fallback for models that only support class prediction
        else:
            prediction = model.predict(input_df)[0]
            if prediction == 1:
                st.error("Prediction Result: High Risk (Class 1)")
            else:
                st.success("Prediction Result: Low Risk (Class 0)")
                
    except Exception as e:
        st.error(f"Prediction Error: {e}")
        st.info("Please check input data or model file integrity.")

st.markdown("---")
st.caption("Note: This tool is for research purposes only.")