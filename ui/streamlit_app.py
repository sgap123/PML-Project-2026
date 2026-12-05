import os

import requests
import streamlit as st

API_URL = os.getenv("API_URL", "http://localhost:8000")

st.set_page_config(page_title="Student Wellbeing", page_icon="🌱")

st.title("🌱 Student wellbeing prediction")
st.caption("Fill in a few details about your habits, then press **Predict**.")

with st.form("features"):
    st.subheader("👤 About you")
    left, right = st.columns(2)
    age = left.number_input("Age", min_value=0, value=20)
    gender = right.selectbox("Gender", ["Female", "Male", "Non-Binary", "Prefer not to say"])
    academic_level = left.selectbox(
        "Academic level", ["High School", "Undergraduate", "Postgraduate"]
    )

    st.divider()
    st.subheader("📱 Screen habits")
    left, right = st.columns(2)
    primary_platform = left.selectbox(
        "Primary platform",
        ["Instagram", "LinkedIn", "Reddit", "Snapchat", "TikTok", "X (Twitter)", "YouTube"],
    )
    device_type = right.selectbox("Device type", ["Laptop/PC", "Smartphone", "Tablet"])
    daily_usage_hours = left.slider("Daily usage (hours)", 0.0, 24.0, 3.0, 0.5)
    weekend_extra_hours = right.slider("Extra weekend usage (hours)", 0.0, 24.0, 1.0, 0.5)
    social_comparison_frequency = st.select_slider(
        "How often do you compare yourself to others online?",
        options=["Never", "Rarely", "Sometimes", "Frequently", "Always"],
        value="Sometimes",
    )
    late_night_usage = st.toggle("I use my device late at night")

    st.divider()
    st.subheader("😴 Sleep")
    left, right = st.columns(2)
    sleep_duration_hours = left.slider("Sleep duration (hours)", 0.0, 24.0, 7.0, 0.5)
    sleep_quality_score = right.number_input("Sleep quality score", min_value=0, value=5)

    submitted = st.form_submit_button("Predict", type="primary", width="stretch")

if submitted:
    features = {
        "age": age,
        "daily_usage_hours": daily_usage_hours,
        "weekend_extra_hours": weekend_extra_hours,
        "sleep_duration_hours": sleep_duration_hours,
        "sleep_quality_score": sleep_quality_score,
        "gender": gender,
        "primary_platform": primary_platform,
        "device_type": device_type,
        "academic_level": academic_level,
        "social_comparison_frequency": social_comparison_frequency,
        "late_night_usage": late_night_usage,
    }
    try:
        with st.spinner("Predicting..."):
            response = requests.post(f"{API_URL}/predict", json=features, timeout=30)
            response.raise_for_status()
    except requests.RequestException as error:
        st.error(f"Prediction failed: {error}")
    else:
        result = response.json()
        st.subheader("📊 Your results")
        st.metric("Overall impact", result["overall_impact"], border=True)
        first, second, third = st.columns(3)
        first.metric("Mental health index", f"{result['mental_health_index']:.1f}", border=True)
        second.metric("Academic GPA", f"{result['academic_performance_gpa']:.2f}", border=True)
        third.metric("Perceived stress", f"{result['perceived_stress_score']:.1f}", border=True)