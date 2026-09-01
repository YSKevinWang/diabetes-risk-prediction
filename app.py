import streamlit as st
import pandas as pd
import joblib


best_model_package = joblib.load("models/best_gradient_boosting_model.pkl")

model = best_model_package["model"]
threshold = best_model_package["threshold"]

#Title and Introduction
#===============================================================================================
st.title("Diabetes Risk Screening")

st.write(
    "This app estimates diabetes risk based on health-related information "
    "using a machine learning model."
)

st.warning(
    "IMPORTANT: This app is for educational purposes only and does not provide medical diagnosis."
) 

st.sidebar.title("About This Project")

st.sidebar.write(
    "This project uses machine learning to estimate diabetes risk from health-related features."
)

st.sidebar.write(
    "Built with Python, pandas, scikit-learn, and Streamlit."
)



#User input
#===============================================================================================
st.header("Enter Patient Information")

gender = st.selectbox(
    "Gender",
    ["Female", "Male", "Other"]
)

age = st.number_input(
    "Age",
    min_value=0,
    max_value=120,
    value=40
)

hypertension = st.selectbox(
    "Hypertension",
    [0, 1],
    format_func=lambda x: "Yes" if x == 1 else "No",
    help = "Hypertension, commonly known as high blood pressure, is a condition where the force of blood pushing against your artery walls is consistently too high."
)

heart_disease = st.selectbox(
    "Heart Disease",
    [0, 1],
    format_func=lambda x: "Yes" if x == 1 else "No"
)

smoking_history = st.selectbox(
    "Smoking History",
    ["never", "former", "current", "not current", "ever", "No Info"]
)


height_col1, height_col2 = st.columns(2)

with height_col1:
    height_feet = st.number_input(
        "Height (feet)",
        min_value=1,
        max_value=8,
        value=5,
        step=1
    )

with height_col2:
    height_inches = st.number_input(
        "Height (inches)",
        min_value=0,
        max_value=11,
        value=8,
        step=1
    )

weight_pounds = st.number_input(
    "Weight (pounds)",
    min_value=20.0,
    max_value=1000.0,
    value=160.0,
    step=1.0
)

total_height_inches = (height_feet * 12) + height_inches
bmi = 703 * weight_pounds / (total_height_inches ** 2)

#st.write(f"Calculated BMI: **{bmi:.1f}**")

hba1c_level = st.number_input(
    "HbA1c Level",
    min_value=0.0,
    max_value=15.0,
    value=5.5,
    help="HbA1c is a blood test measure related to average blood sugar over time."
)

blood_glucose_level = st.number_input(
    "Blood Glucose Level",
    min_value=0,
    max_value=400,
    value=120,
    help="Blood glucose level measures sugar concentration in the blood."
)


#Calculate
#===============================================================================================

input_data = pd.DataFrame([{
    "gender": gender,
    "age": age,
    "hypertension": hypertension,
    "heart_disease": heart_disease,
    "smoking_history": smoking_history,
    "bmi": bmi,
    "HbA1c_level": hba1c_level,
    "blood_glucose_level": blood_glucose_level
}])

if st.button("Predict Diabetes Risk"):
    probability = model.predict_proba(input_data)[0][1]
    prediction = 1 if probability >= threshold else 0

    st.subheader("Prediction Result")

    if prediction == 1:
        st.error("Higher estimated diabetes risk")
    else:
        st.success("Lower estimated diabetes risk")

    st.write(f"Estimated risk probability: **{probability:.2%}**")
    st.write(f"Decision threshold used: **{threshold:.2f}**")

    if probability < 0.30:
        risk_level = "Low"
    elif probability < 0.70:
        risk_level = "Moderate"
    else:
        risk_level = "High"

    st.write(f"Risk category: **{risk_level}**")

    st.write(
        "This result is based on a machine learning model trained on historical data. "
        "It is not a substitute for professional medical advice."
    )