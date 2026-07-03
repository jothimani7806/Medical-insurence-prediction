import streamlit as st
import pandas as pd
import numpy as np
import os
import pickle
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LinearRegression

# --- PAGE CONFIGURATION ---
st.set_page_config(
    page_title="Medical Insurance Premium Predictor",
    page_icon="🩺",
    layout="wide",
    initial_sidebar_state="expanded"
)

# --- CUSTOM ELEGANT STYLING ---
st.markdown("""
    <style>
    /* Main container styling */
    .main .block-container {
        padding-top: 2rem;
        padding-bottom: 2rem;
        max-width: 1100px;
    }
    /* Prediction metric display box */
    .prediction-card {
        background-color: #f8f9fa;
        border: 1px solid #e9ecef;
        padding: 1.75rem;
        border-radius: 0.75rem;
        box-shadow: 0 4px 6px rgba(0,0,0,0.02);
        margin-top: 1rem;
        text-align: center;
    }
    .prediction-value {
        font-size: 2.5rem;
        font-weight: 700;
        color: #1E3A8A;
    }
    .prediction-title {
        font-size: 1.1rem;
        color: #4B5563;
        text-transform: uppercase;
        letter-spacing: 0.05em;
        margin-bottom: 0.5rem;
    }
    /* Make the sidebar action button pop */
    div.stButton > button:first-child {
        background-color: #1E3A8A;
        color: white;
        border-radius: 0.5rem;
        width: 100%;
        font-weight: 600;
        padding: 0.6rem;
        border: none;
        transition: all 0.3s ease;
    }
    div.stButton > button:first-child:hover {
        background-color: #1D4ED8;
        border: none;
    }
    </style>
""", unsafe_allow_html=True)


# --- MODEL TRAINING AND LOADING PIPELINE ---
DATA_PATH = "medical_insurance_cost_prediction_2500.csv"
MODEL_PATH = "insurance_pipeline_model.pkl"

@st.cache_resource
def load_or_train_model():
    """Loads a pre-trained model or trains it on-the-fly using the original notebook pipeline logic."""
    if os.path.exists(MODEL_PATH):
        with open(MODEL_PATH, "rb") as f:
            return pickle.load(f)
            
    if os.path.exists(DATA_PATH):
        df = pd.read_csv(DATA_PATH)
        
        X = df.drop(columns=['Insurance_Charges'])
        y = df['Insurance_Charges']
        
        categorical_cols = ['Sex', 'Smoker', 'Region']
        
        preprocessor = ColumnTransformer(
            transformers=[
                ('cat', OneHotEncoder(drop='first'), categorical_cols)
            ],
            remainder='passthrough'
        )
        
        pipeline = Pipeline(steps=[
            ('preprocessor', preprocessor),
            ('regressor', LinearRegression())
        ])
        
        pipeline.fit(X, y)
        
        with open(MODEL_PATH, "wb") as f:
            pickle.dump(pipeline, f)
        return pipeline
    else:
        return None


# Load pipeline
pipeline = load_or_train_model()


# --- HEADER SECTION ---
st.title("🩺 Medical Insurance Premium Predictor")
st.markdown(
    "Welcome to the intelligent premium calculator. This system analyzes demographic, health, "
    "and financial profiles to generate accurate, data-driven insurance charge estimates instantly."
)
st.divider()


# --- APP INTERFACE ---
if pipeline is None:
    st.error(
        f"**Configuration Error:** Unable to find your pre-trained model file (`{MODEL_PATH}`) "
        f"or the training dataset (`{DATA_PATH}`). Please place one of them in the same directory "
        f"as this `app.py` script to initialize."
    )
else:
    # Creating structured input groups
    st.sidebar.header("📋 User Profile Parameters")
    
    st.sidebar.subheader("Demographics")
    age = st.sidebar.slider("Age", min_value=18, max_value=65, value=40)
    sex = st.sidebar.selectbox("Sex", options=["Male", "Female"])
    region = st.sidebar.selectbox("Region", options=["Northeast", "Northwest", "Southeast", "Southwest"])
    children = st.sidebar.number_input("Number of Children / Dependents", min_value=0, max_value=5, value=2, step=1)

    st.sidebar.subheader("Health Profile")
    bmi = st.sidebar.slider("Body Mass Index (BMI)", min_value=15.0, max_value=45.0, value=28.0, step=0.1)
    blood_pressure = st.sidebar.slider("Systolic Blood Pressure (mmHg)", min_value=90, max_value=160, value=120)
    smoker = st.sidebar.radio("Smoking Status", options=["No", "Yes"], horizontal=True)
    exercise_days = st.sidebar.slider("Exercise Days Per Week", min_value=0, max_value=7, value=3)

    st.sidebar.subheader("Financials")
    annual_income = st.sidebar.number_input("Annual Income ($)", min_value=50000, max_value=2500000, value=1000000, step=10000)

    st.sidebar.markdown("---")
    predict_clicked = st.sidebar.button("✨ Calculate Premium")

    # Compile the interactive inputs into a compatible DataFrame format
    input_data = pd.DataFrame([{
        "Age": age,
        "Sex": sex,
        "BMI": bmi,
        "Children": children,
        "Smoker": smoker,
        "Region": region,
        "Exercise_Days_Per_Week": exercise_days,
        "Blood_Pressure": blood_pressure,
        "Annual_Income": annual_income
    }])

    # Layout separation for dashboard elements
    left_col, right_col = st.columns([3, 2])

    with left_col:
        st.subheader("📋 Profile Overview")
        summary_df = pd.DataFrame({
            "Metric": ["Age", "Sex", "BMI Status", "Smoking Status", "Blood Pressure", "Annual Income"],
            "Value": [
                f"{age} Years old", 
                sex, 
                f"{bmi} (Normal/Overweight scale)", 
                "Yes 🚬" if smoker == "Yes" else "No 🚭", 
                f"{blood_pressure} mmHg", 
                f"${annual_income:,.2f}"
            ]
        })
        # FIXED: Replaced use_container_width=True with width='stretch' to clear deprecation warnings
        st.dataframe(summary_df, width='stretch', hide_index=True)

    with right_col:
        st.subheader("🔮 Premium Estimation")
        
        if predict_clicked:
            try:
                with st.spinner("Analyzing risk metrics..."):
                    prediction = pipeline.predict(input_data)[0]
                    prediction = max(0, prediction) 
                
                st.markdown(f"""
                    <div class="prediction-card">
                        <div class="prediction-title">Estimated Annual Premium Charges</div>
                        <div class="prediction-value">${prediction:,.2f}</div>
                    </div>
                """, unsafe_allow_html=True)
                
                st.success("Analysis complete!")
            except Exception as e:
                st.error(f"Prediction failed. Error details: {e}")
        else:
            st.info("👈 Complete the user profile data on the sidebar and click **Calculate Premium** to generate the estimate.")