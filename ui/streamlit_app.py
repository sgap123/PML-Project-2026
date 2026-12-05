import os

import requests
import streamlit as st

API_URL = os.getenv("API_URL", "http://localhost:8000")

st.title("Student wellbeing prediction")

with st.form("features"):
    features = {
        "age": st.number_input("Age", min_value=0, value=20),
        "daily_usage_hours": st.number_input("Daily usage (hours)", 0.0, 24.0, 3.0, 0.5),
        "weekend_extra_hours": st.number_input("Extra weekend usage (hours)", 0.0, 24.0, 1.0, 0.5),
        "sleep_duration_hours": st.number_input("Sleep duration (hours)", 0.0, 24.0, 7.0, 0.5),
        "sleep_quality_score": st.number_input("Sleep quality score", min_value=0, value=5),
        "gender": st.selectbox("Gender", ["Female", "Male", "Non-Binary", "Prefer not to say"]),
        "primary_platform": st.selectbox(
            "Primary platform",
            ["Instagram", "LinkedIn", "Reddit", "Snapchat", "TikTok", "X (Twitter)", "YouTube"],
        ),
        "device_type": st.selectbox("Device type", ["Laptop/PC", "Smartphone", "Tablet"]),
        "academic_level": st.selectbox(
            "Academic level", ["High School", "Undergraduate", "Postgraduate"]
        ),
        "social_comparison_frequency": st.selectbox(
            "Social comparison frequency",
            ["Never", "Rarely", "Sometimes", "Frequently", "Always"],
        ),
        "late_night_usage": st.checkbox("Late-night usage"),
    }
    submitted = st.form_submit_button("Predict")

if submitted:
    try:
        response = requests.post(f"{API_URL}/predict", json=features, timeout=30)
        response.raise_for_status()
    except requests.RequestException as error:
        st.error(f"Prediction failed: {error}")
    else:
        result = response.json()
        st.metric("Overall impact", result["overall_impact"])
        st.metric("Mental health index", f"{result['mental_health_index']:.1f}")
        st.metric("Academic performance (GPA)", f"{result['academic_performance_gpa']:.2f}")
        st.metric("Perceived stress score", f"{result['perceived_stress_score']:.1f}")