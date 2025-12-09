import streamlit as st
import pandas as pd
import pickle
import numpy as np
from datetime import datetime

# Page configuration
st.set_page_config(
    page_title="Insurance Fraud Detection",
    page_icon="🛡️",
    layout="wide"
)

# Load the model
@st.cache_resource
def load_model():
    try:
        with open('threshold_tuned_xgboost_FOR_DEPLOYMENT_20251209_14_51.pkl', 'rb') as f:
            model = pickle.load(f)
        return model
    except Exception as e:
        st.error(f"Error loading model: {e}")
        return None

# Title and description
st.title("🛡️ Insurance Fraud Detection System")
st.markdown("""
This application predicts the likelihood of fraudulent insurance claims using machine learning.
Please fill in all the required information below.
""")

# Load model
model = load_model()

if model is not None:
    # Create tabs for better organization
    tab1, tab2, tab3 = st.tabs(["📝 Input Features", "🔮 Prediction", "ℹ️ About"])
    
    with tab1:
        st.header("Enter Claim Information")
        
        # Create columns for better layout
        col1, col2 = st.columns(2)
        
        with col1:
            # ===== ACCIDENT DETAILS =====
            st.subheader("🚗 Accident Details")
            
            accident_area = st.selectbox(
                "Accident Area",
                options=['Urban', 'Rural']
            )
            
            month = st.selectbox(
                "Month of Accident",
                options=['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 
                        'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec']
            )
            
            week_of_month = st.slider(
                "Week of Month (Accident)",
                min_value=1,
                max_value=5,
                value=3
            )
            
            day_of_week = st.selectbox(
                "Day of Week (Accident)",
                options=['Monday', 'Tuesday', 'Wednesday', 'Thursday', 
                        'Friday', 'Saturday', 'Sunday']
            )
            
            fault = st.selectbox(
                "At Fault",
                options=['Policy Holder', 'Third Party']
            )
            
            police_report = st.selectbox(
                "Police Report Filed",
                options=['Yes', 'No']
            )
            
            witness_present = st.selectbox(
                "Witness Present",
                options=['Yes', 'No']
            )
            
            st.subheader("📅 Claim Details")
            
            month_claimed = st.selectbox(
                "Month Claimed",
                options=['0', 'Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 
                        'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec']
            )
            
            week_of_month_claimed = st.slider(
                "Week of Month (Claimed)",
                min_value=1,
                max_value=5,
                value=3
            )
            
            day_of_week_claimed = st.selectbox(
                "Day of Week (Claimed)",
                options=['0', 'Monday', 'Tuesday', 'Wednesday', 'Thursday', 
                        'Friday', 'Saturday', 'Sunday']
            )
            
            days_policy_accident = st.selectbox(
                "Days Between Policy Start and Accident",
                options=['none', '1 to 7', '8 to 15', '15 to 30', 'more than 30']
            )
            
            days_policy_claim = st.selectbox(
                "Days Between Policy Start and Claim",
                options=['none', '8 to 15', '15 to 30', 'more than 30']
            )
            
            number_of_suppliments = st.selectbox(
                "Number of Supplements",
                options=['none', '1 to 2', '3 to 5', 'more than 5']
            )
        
        with col2:
            # ===== VEHICLE INFORMATION =====
            st.subheader("🚙 Vehicle Information")
            
            make = st.selectbox(
                "Vehicle Make",
                options=['Honda', 'Toyota', 'Ford', 'Mazda', 'Chevrolet', 
                        'Pontiac', 'Accura', 'Dodge', 'Mercury', 'Jaguar', 
                        'Nisson', 'VW', 'Saab', 'Saturn', 'Porche', 'BMW', 
                        'Mecedes', 'Ferrari', 'Lexus']
            )
            
            vehicle_category = st.selectbox(
                "Vehicle Category",
                options=['Sedan', 'Sport', 'Utility']
            )
            
            vehicle_price = st.selectbox(
                "Vehicle Price Range",
                options=['less than 20000', '20000 to 29000', '30000 to 39000', 
                        '40000 to 59000', '60000 to 69000', 'more than 69000']
            )
            
            age_of_vehicle = st.selectbox(
                "Age of Vehicle",
                options=['new', '2 years', '3 years', '4 years', '5 years', 
                        '6 years', '7 years', 'more than 7']
            )
            
            year = st.slider(
                "Vehicle Year",
                min_value=1994,
                max_value=1996,
                value=1995
            )
            
            # ===== POLICY INFORMATION =====
            st.subheader("📋 Policy Information")
            
            policy_type = st.selectbox(
                "Policy Type",
                options=['Sedan - Liability', 'Sedan - Collision', 'Sedan - All Perils',
                        'Sport - Liability', 'Sport - Collision', 'Sport - All Perils',
                        'Utility - Liability', 'Utility - Collision', 'Utility - All Perils']
            )
            
            base_policy = st.selectbox(
                "Base Policy",
                options=['Liability', 'Collision', 'All Perils']
            )
            
            policy_number = st.number_input(
                "Policy Number",
                min_value=1,
                max_value=15420,
                value=7710
            )
            
            rep_number = st.slider(
                "Representative Number",
                min_value=1,
                max_value=16,
                value=8
            )
            
            deductible = st.selectbox(
                "Deductible Amount",
                options=[300, 400, 500, 700]
            )
            
            agent_type = st.selectbox(
                "Agent Type",
                options=['External', 'Internal']
            )
            
            # ===== POLICYHOLDER INFORMATION =====
            st.subheader("👤 Policyholder Information")
            
            sex = st.selectbox(
                "Gender",
                options=['Male', 'Female']
            )
            
            marital_status = st.selectbox(
                "Marital Status",
                options=['Single', 'Married', 'Divorced', 'Widow']
            )
            
            age = st.slider(
                "Age",
                min_value=0,
                max_value=80,
                value=38
            )
            
            age_of_policy_holder = st.selectbox(
                "Age Range of Policyholder",
                options=['16 to 17', '18 to 20', '21 to 25', '26 to 30', 
                        '31 to 35', '36 to 40', '41 to 50', '51 to 65', 'over 65']
            )
            
            driver_rating = st.slider(
                "Driver Rating",
                min_value=1,
                max_value=4,
                value=2
            )
            
            past_number_of_claims = st.selectbox(
                "Past Number of Claims",
                options=['none', '1', '2 to 4', 'more than 4']
            )
            
            number_of_cars = st.selectbox(
                "Number of Cars",
                options=['1 vehicle', '2 vehicles', '3 to 4', '5 to 8', 'more than 8']
            )
            
            address_change_claim = st.selectbox(
                "Address Change Before Claim",
                options=['no change', 'under 6 months', '1 year', 
                        '2 to 3 years', '4 to 8 years']
            )
    
    with tab2:
        st.header("Prediction Results")
        
        if st.button("🔮 Predict Fraud Risk", type="primary", use_container_width=True):
            # Create input dataframe with all features in correct order
            input_data = pd.DataFrame({
                'Month': [month],
                'WeekOfMonth': [week_of_month],
                'DayOfWeek': [day_of_week],
                'Make': [make],
                'AccidentArea': [accident_area],
                'DayOfWeekClaimed': [day_of_week_claimed],
                'MonthClaimed': [month_claimed],
                'WeekOfMonthClaimed': [week_of_month_claimed],
                'Sex': [sex],
                'MaritalStatus': [marital_status],
                'Age': [age],
                'Fault': [fault],
                'PolicyType': [policy_type],
                'VehicleCategory': [vehicle_category],
                'VehiclePrice': [vehicle_price],
                'PolicyNumber': [policy_number],
                'RepNumber': [rep_number],
                'Deductible': [deductible],
                'DriverRating': [driver_rating],
                'Days_Policy_Accident': [days_policy_accident],
                'Days_Policy_Claim': [days_policy_claim],
                'PastNumberOfClaims': [past_number_of_claims],
                'AgeOfVehicle': [age_of_vehicle],
                'AgeOfPolicyHolder': [age_of_policy_holder],
                'PoliceReportFiled': [police_report],
                'WitnessPresent': [witness_present],
                'AgentType': [agent_type],
                'NumberOfSuppliments': [number_of_suppliments],
                'AddressChange_Claim': [address_change_claim],
                'NumberOfCars': [number_of_cars],
                'Year': [year],
                'BasePolicy': [base_policy]
            })
            
            try:
                # Make prediction
                prediction = model.predict(input_data)[0]
                prediction_proba = model.predict_proba(input_data)[0]
                
                # Display results
                st.markdown("---")
                
                col1, col2, col3 = st.columns(3)
                
                with col1:
                    st.metric(
                        label="Prediction",
                        value="🚨 FRAUDULENT" if prediction == 1 else "✅ LEGITIMATE"
                    )
                
                with col2:
                    st.metric(
                        label="Fraud Probability",
                        value=f"{prediction_proba[1]:.2%}"
                    )
                
                with col3:
                    st.metric(
                        label="Legitimate Probability",
                        value=f"{prediction_proba[0]:.2%}"
                    )
                
                st.markdown("---")
                
                # Risk assessment
                fraud_prob = prediction_proba[1]
                
                if fraud_prob < 0.3:
                    risk_level = "🟢 LOW RISK"
                    risk_color = "green"
                    recommendation = "This claim appears legitimate. Standard processing recommended."
                elif fraud_prob < 0.7:
                    risk_level = "🟡 MEDIUM RISK"
                    risk_color = "orange"
                    recommendation = "This claim requires additional review. Consider requesting more documentation."
                else:
                    risk_level = "🔴 HIGH RISK"
                    risk_color = "red"
                    recommendation = "This claim shows high fraud indicators. Recommend thorough investigation."
                
                st.markdown(f"### Risk Level: {risk_level}")
                st.markdown(f"**Recommendation:** {recommendation}")
                
                # Progress bar for visual representation
                st.progress(fraud_prob)
                
                # Show input summary
                with st.expander("📊 View Input Summary"):
                    st.dataframe(input_data.T, use_container_width=True)
                
            except Exception as e:
                st.error(f"Error making prediction: {e}")
                st.info("Please ensure all fields are filled correctly.")
    
    with tab3:
        st.header("About This Application")
        
        st.markdown("""
        ### 🎯 Purpose
        This application uses machine learning to detect potentially fraudulent insurance claims.
        It analyzes various factors including:
        
        - **Accident Details**: Location, timing, and circumstances
        - **Vehicle Information**: Make, model, age, and value
        - **Policy Information**: Coverage type, history, and agent details
        - **Policyholder Information**: Demographics, driving history, and claims history
        
        ### 🤖 Model Information
        - **Model Type**: XGBoost with Tuned Threshold
        - **Model File**: `threshold_tuned_xgboost_FOR_DEPLOYMENT_20251209_14_51.pkl`
        - **Features**: 32 input features organized into logical groups
        
        ### 📈 How to Use
        1. Navigate to the "Input Features" tab
        2. Fill in all required information about the claim
        3. Go to the "Prediction" tab
        4. Click the "Predict Fraud Risk" button
        5. Review the results and recommendations
        
        ### ⚠️ Important Notes
        - This tool is designed to assist in fraud detection, not replace human judgment
        - All predictions should be reviewed by qualified personnel
        - Use this as part of a comprehensive fraud prevention strategy
        
        ### 📞 Support
        For questions or issues, please contact your system administrator.
        """)
        
        st.markdown("---")
        st.caption(f"Last updated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")

else:
    st.error("⚠️ Model file not found. Please ensure 'threshold_tuned_xgboost_FOR_DEPLOYMENT_20251209_14_51.pkl' is in the same directory as this application.")
    st.info("Expected file: `threshold_tuned_xgboost_FOR_DEPLOYMENT_20251209_14_51.pkl`")