import streamlit as st
import requests
import pandas as pd
import datetime
import os
import plotly.express as px

# Constants
API_URL = "http://127.0.0.1:8010/predict"
HISTORY_FILE = "history.csv"

st.set_page_config(page_title="Kidney Health Diagnostic", page_icon="🧬", layout="wide")

# Modern UI Styling
st.markdown("""
<style>
    /* Main Background & Text */
    .stApp {
        background-color: #0d1117;
        color: #e6edf3;
    }
    
    /* Headers */
    h1, h2, h3 {
        color: #58a6ff !important;
        font-family: 'Inter', sans-serif;
    }
    
    /* Input Labels */
    .stNumberInput label, .stSelectbox label {
        color: #8b949e !important;
        font-weight: 500;
    }
    
    /* Button Aesthetics */
    div.stButton > button {
        background: linear-gradient(135deg, #1f6feb 0%, #238636 100%);
        color: white;
        border: none;
        border-radius: 8px;
        padding: 0.6rem 1.5rem;
        font-size: 1.1rem;
        font-weight: bold;
        transition: all 0.3s ease;
        width: 100%;
        margin-top: 20px;
    }
    
    div.stButton > button:hover {
        transform: translateY(-2px);
        box-shadow: 0 4px 15px rgba(31, 111, 235, 0.4);
    }
    
    /* Description Text */
    .feature-desc {
        font-size: 0.85rem;
        color: #6e7681;
        margin-top: -10px;
        margin-bottom: 15px;
    }
    
    /* Card/Metric styles */
    .metric-card {
        background-color: #161b22;
        border: 1px solid #30363d;
        border-radius: 12px;
        padding: 20px;
        text-align: center;
        margin-bottom: 20px;
    }
    
    .metric-value {
        font-size: 2.5rem;
        font-weight: bold;
        color: #58a6ff;
    }
</style>
""", unsafe_allow_html=True)

st.title("🧬 AI Kidney Health Diagnostic")
st.markdown("Advanced machine learning system to predict kidney disease progression based on clinical metrics.")

# Tabs
tab1, tab2 = st.tabs(["🩺 Condition Assessor", "📊 Analysis Dashboard"])

with tab1:
    st.header("Patient Clinical Metrics")
    st.markdown("Please provide the following metrics for a comprehensive diagnostic analysis.")
    
    # Define categorical mappings
    gender_map = {"Male": 1, "Female": 0}
    yes_no_map = {"Yes": 1, "No": 0}
    smoking_map = {"Smoker": 1, "Non-Smoker": 0}
    
    with st.expander("📊 1. Vital Statistics & General", expanded=True):
        col1, col2, col3 = st.columns(3)
        with col1:
            age = st.number_input("Age", min_value=1, max_value=120, value=45)
            gender = st.selectbox("Gender", options=["Male", "Female"])
        with col2:
            bmi = st.number_input("BMI", min_value=10.0, max_value=80.0, value=24.5, format="%.1f")
            heart_rate = st.number_input("Heart Rate", min_value=40.0, max_value=200.0, value=75.0)
        with col3:
            sys_bp = st.number_input("Systolic BP", min_value=70.0, max_value=250.0, value=120.0)
            dia_bp = st.number_input("Diastolic BP", min_value=40.0, max_value=150.0, value=80.0)

    with st.expander("🧬 2. Kidney Function Markers"):
        col1, col2, col3 = st.columns(3)
        with col1:
            serum_crt = st.number_input("Serum Creatinine (mg/dL)", min_value=0.1, max_value=20.0, value=1.0)
            bun = st.number_input("Blood Urea Nitrogen (mg/dL)", min_value=1.0, max_value=200.0, value=15.0)
            egfr = st.number_input("eGFR (mL/min/1.73m²)", min_value=1.0, max_value=150.0, value=90.0)
        with col2:
            u_alb = st.number_input("Urine Albumin (mg/dL)", min_value=0.0, max_value=500.0, value=10.0)
            u_prot = st.number_input("Urine Protein (mg/dL)", min_value=0.0, max_value=5000.0, value=30.0)
            u_spec = st.number_input("Urine Specific Gravity", min_value=1.000, max_value=1.050, value=1.015, format="%.3f")
        with col3:
            acr = st.number_input("Albumin-Creatinine Ratio (mg/g)", min_value=0.0, max_value=5000.0, value=20.0)

    with st.expander("🧪 3. Blood Chemistry (Electrolytes & Glucose)"):
        col1, col2, col3 = st.columns(3)
        with col1:
            sodium = st.number_input("Sodium (mEq/L)", value=140.0)
            potassium = st.number_input("Potassium (mEq/L)", value=4.0)
            calcium = st.number_input("Calcium (mg/dL)", value=9.5)
        with col2:
            phosphorus = st.number_input("Phosphorus (mg/dL)", value=3.5)
            chloride = st.number_input("Chloride (mEq/L)", value=102.0)
            bicarb = st.number_input("Bicarbonate (mEq/L)", value=24.0)
        with col3:
            bgr = st.number_input("Random Blood Glucose (mg/dL)", value=110.0)
            fast_glc = st.number_input("Fasting Glucose (mg/dL)", value=95.0)
            hba1c = st.number_input("HbA1c (%)", value=5.7)

    with st.expander("🩸 4. Hematology & Proteins"):
        col1, col2, col3 = st.columns(3)
        with col1:
            hemo = st.number_input("Hemoglobin (g/dL)", value=14.0)
            rbc = st.number_input("RBC Count (million/µL)", value=4.5)
            pcv = st.number_input("Packed Cell Volume (%)", value=42.0)
        with col2:
            wbc = st.number_input("WBC Count (cells/µL)", value=7500.0)
            plat = st.number_input("Platelet Count (10³/µL)", value=250.0)
        with col3:
            chol = st.number_input("Cholesterol (mg/dL)", value=180.0)
            trig = st.number_input("Triglycerides (mg/dL)", value=150.0)
            s_alb = st.number_input("Serum Albumin (g/dL)", value=4.0)
            t_prot = st.number_input("Total Protein (g/dL)", value=7.0)

    with st.expander("📋 5. Medical History & Lifestyle"):
        col1, col2 = st.columns(2)
        with col1:
            diabetes = st.selectbox("Diabetes History", options=["No", "Yes"])
            hypertension = st.selectbox("Hypertension", options=["No", "Yes"])
        with col2:
            smoking = st.selectbox("Smoking Status", options=["Non-Smoker", "Smoker"])
            family_hist = st.selectbox("Family History of Kidney Disease", options=["No", "Yes"])

    if st.button("Run Diagnostic Prediction 🚀"):
        payload = {
            "Age": age,
            "Gender": gender_map[gender],
            "BMI": bmi,
            "Systolic_BP": sys_bp,
            "Diastolic_BP": dia_bp,
            "Heart_Rate": heart_rate,
            "Serum_Creatinine": serum_crt,
            "Blood_Urea_Nitrogen": bun,
            "eGFR": egfr,
            "Urine_Albumin": u_alb,
            "Urine_Protein": u_prot,
            "Albumin_Creatinine_Ratio": acr,
            "Urine_Specific_Gravity": u_spec,
            "Sodium": sodium,
            "Potassium": potassium,
            "Calcium": calcium,
            "Phosphorus": phosphorus,
            "Chloride": chloride,
            "Bicarbonate": bicarb,
            "Hemoglobin": hemo,
            "RBC_Count": rbc,
            "WBC_Count": wbc,
            "Platelet_Count": plat,
            "Packed_Cell_Volume": pcv,
            "Blood_Glucose_Random": bgr,
            "Fasting_Glucose": fast_glc,
            "HbA1c": hba1c,
            "Cholesterol": chol,
            "Triglycerides": trig,
            "Serum_Albumin": s_alb,
            "Total_Protein": t_prot,
            "Diabetes": yes_no_map[diabetes],
            "Hypertension": yes_no_map[hypertension],
            "Smoking_Status": smoking_map[smoking],
            "Family_History_Kidney": yes_no_map[family_hist]
        }
        
        with st.spinner('Analyzing clinical metrics...'):
            try:
                response = requests.post(API_URL, json=payload)
                if response.status_code == 200:
                    result = response.json()
                    condition = result["predicted_condition"]
                    
                    st.success(f"### Diagnosis Complete")
                    
                    # Highlight colors based on severity
                    color = "#238636" # Green for healthy
                    if "Stage 1" in condition or "Stage 2" in condition:
                        color = "#d29922" # Yellow
                    elif "Stage 3" in condition or "Stage 4" in condition or "Stage 5" in condition or "Failure" in condition:
                        color = "#f85149" # Red
                        
                    st.markdown(f"""
                        <div class="metric-card" style="border-top: 4px solid {color}">
                            <h3>Predicted Condition</h3>
                            <div class="metric-value" style="color: {color}">{condition}</div>
                        </div>
                    """, unsafe_allow_html=True)
                    
                    # Save to History
                    save_payload = payload.copy()
                    save_payload["Timestamp"] = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                    save_payload["Predicted_Condition"] = condition
                    save_payload["Gender_Str"] = gender
                    
                    df_new = pd.DataFrame([save_payload])
                    if os.path.exists(HISTORY_FILE):
                        df_history = pd.read_csv(HISTORY_FILE)
                        df_history = pd.concat([df_history, df_new], ignore_index=True)
                    else:
                        df_history = df_new
                    
                    df_history.to_csv(HISTORY_FILE, index=False)
                    
                else:
                    st.error(f"Error from API: {response.text}")
            except Exception as e:
                st.error(f"Could not connect to the Backend API. Make sure it is running. Error: {e}")

with tab2:
    st.header("Patient Population Analysis")
    st.markdown("Visual analytics based on historical prediction data.")
    
    if os.path.exists(HISTORY_FILE):
        df = pd.read_csv(HISTORY_FILE)
        
        if len(df) > 0:
            st.markdown(f"**Total Records:** {len(df)}")
            
            c1, c2 = st.columns(2)
            with c1:
                fig1 = px.pie(df, names="Predicted_Condition", title="Distribution of Diagnosed Conditions", 
                              color_discrete_sequence=px.colors.sequential.Tealgrn)
                fig1.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", font_color="white")
                st.plotly_chart(fig1, use_container_width=True)
                
            with c2:
                fig2 = px.box(df, x="Predicted_Condition", y="eGFR", title="eGFR levels by Condition",
                              color="Predicted_Condition")
                fig2.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", font_color="white")
                st.plotly_chart(fig2, use_container_width=True)
                
            st.subheader("Correlation: Serum Creatinine vs. eGFR")
            fig3 = px.scatter(df, x="Serum_Creatinine", y="eGFR", color="Predicted_Condition",
                              size="Age", hover_data=["Gender_Str", "BMI"],
                              title="Kidney Function Markers")
            fig3.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", font_color="white")
            st.plotly_chart(fig3, use_container_width=True)
            
            st.subheader("Raw History Data")
            st.dataframe(df.tail(10)) # Show last 10 records
        else:
            st.info("No prediction history available yet.")
    else:
        st.info("No prediction history available yet. Run some predictions first!")
