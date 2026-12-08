import streamlit as st
import pandas as pd
import joblib

st.set_page_config(
    page_title="Student Mental Health Analysis",
    page_icon="🌿",
    layout="wide"
)

# Purple theme
st.markdown("""
<style>
.stApp {
    background: linear-gradient(135deg, #F8F6FF, #EDE5FF);
}
[data-testid="stHeader"] {
    background-color: #F8F6FF;
}
h1, h2, h3 {
    color: #6040A5 !important;
}
.stButton > button,
.stFormSubmitButton > button {
    background-color: #7655B5 !important;
    color: white !important;
    border: none;
    border-radius: 12px;
    font-weight: bold;
}
.stButton > button:hover,
.stFormSubmitButton > button:hover {
    background-color: #6040A5 !important;
}
[data-testid="stMetric"] {
    background-color: white;
    padding: 15px;
    border-radius: 12px;
    border: 1px solid #D9C9F5;
}
</style>
""", unsafe_allow_html=True)

# Load trained model
@st.cache_resource
def load_model():
    return joblib.load("student_depression_model.pkl")

model = load_model()

# Application heading
st.title("🌿 Student Mental Health Analysis")
st.subheader("Machine Learning-Based Depression Prediction System")

st.info(
    "Academic research prototype only. "
    "This application is not a medical diagnostic tool."
)

# Dashboard metrics
st.markdown("---")
col1, col2, col3 = st.columns(3)

col1.metric("Dataset Records", "27,870")
col2.metric("Model Accuracy", "84.77%")
col3.metric("ROC-AUC", "92.14%")

st.markdown("---")
st.header("📝 Student Information")

st.write("Enter the information below to demonstrate the model.")

with st.form("student_form"):

    col1, col2 = st.columns(2)

    with col1:
        gender = st.selectbox("Gender", ["Male", "Female"])
        age = st.number_input("Age", 18, 59, 22)
        academic_pressure = st.slider("Academic Pressure", 0, 5, 3)
        cgpa = st.number_input("CGPA", 0.0, 10.0, 7.0)
        study_satisfaction = st.slider("Study Satisfaction", 0, 5, 3)
        sleep_duration = st.selectbox(
            "Sleep Duration",
            ["Less than 5 hours", "5-6 hours",
             "7-8 hours", "More than 8 hours", "Others"]
        )

    with col2:
        dietary_habits = st.selectbox(
            "Dietary Habits",
            ["Healthy", "Moderate", "Unhealthy", "Others"]
        )

        degree_options = [
            'B.Arch', 'B.Com', 'B.Ed', 'B.Pharm', 'B.Tech',
            'BA', 'BBA', 'BCA', 'BE', 'BHM', 'BSc', 'Class 12',
            'LLB', 'LLM', 'M.Com', 'M.Ed', 'M.Pharm', 'M.Tech',
            'MA', 'MBA', 'MBBS', 'MCA', 'MD', 'ME', 'MHM',
            'MSc', 'Others', 'PhD'
        ]

        degree = st.selectbox("Degree", degree_options)

        suicidal_thoughts = st.selectbox(
            "Have you ever had suicidal thoughts?",
            ["Yes", "No"]
        )

        work_study_hours = st.slider("Work/Study Hours", 0, 24, 6)
        financial_stress = st.slider("Financial Stress", 1, 5, 3)

        family_history = st.selectbox(
            "Family History of Mental Illness",
            ["No", "Yes"]
        )

    submitted = st.form_submit_button(
        "Analyse Student Information"
    )

# Prediction
if submitted:

    student_data = pd.DataFrame([{
        "Gender": gender,
        "Age": age,
        "Academic Pressure": academic_pressure,
        "CGPA": cgpa,
        "Study Satisfaction": study_satisfaction,
        "Sleep Duration": sleep_duration,
        "Dietary Habits": dietary_habits,
        "Degree": degree,
        "Have you ever had suicidal thoughts ?": suicidal_thoughts,
        "Work/Study Hours": work_study_hours,
        "Financial Stress": financial_stress,
        "Family History of Mental Illness": family_history
    }])

    prediction = model.predict(student_data)[0]
    probability = model.predict_proba(student_data)[0]

    st.markdown("---")
    st.header("📊 Prediction Results")

    if prediction == 1:
        st.warning("Model prediction: Depression category — Yes")
    else:
        st.success("Model prediction: Depression category — No")

    st.write(
        "Model confidence for the predicted dataset category:",
        f"{probability[prediction] * 100:.2f}%"
    )

    if suicidal_thoughts == "Yes":
        st.info(
            "If this answer reflects your current feelings, "
            "consider speaking with someone you trust or a "
            "qualified mental health professional. If you are "
            "in immediate danger, contact local emergency services."
        )

    st.caption(
        "This is an educational prediction based on patterns in "
        "survey data. It is not a diagnosis or a clinical assessment. "
        "The model does not replace professional support."
    )

st.markdown("---")
st.caption(
    "Student Mental Health Analysis | Academic Project"
)
