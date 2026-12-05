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
    sleep_quality_score = right.select_slider(
        "Sleep quality (1 = very poor, 5 = very good)", options=[1, 2, 3, 4, 5], value=3
    )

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

        impact = result["overall_impact"]
        st.metric("Overall impact of social media", impact, border=True)
        IMPACT_TEXT = {
            "Beneficial": "Students with habits like yours usually report that social media "
                          "has a **beneficial** effect on their life (82% of surveyed students).",
            "Neutral": "Students with habits like yours often report a **neutral** effect: "
                       "social media is neither clearly helping nor clearly harming them "
                       "(15% of surveyed students).",
            "Negative": "Students with habits like yours often report that social media has a "
                        "**negative** effect on their life (4% of surveyed students). "
                        "Consider talking to someone you trust or to student support.",
        }
        {"Beneficial": st.success, "Neutral": st.warning, "Negative": st.error}[impact](
            IMPACT_TEXT[impact]
        )

        # Scales and averages from the survey's training data.
        SCORES = [
            ("Mental health index", "mental_health_index", "{:.1f}", "10–98", "98", 79.9, True),
            ("Academic GPA", "academic_performance_gpa", "{:.2f}", "0–4.0", "4.0", 3.43, True),
            ("Perceived stress", "perceived_stress_score", "{:.1f}", "0–40", "40", 13.5, False),
        ]
        for column, (label, key, fmt, scale, maximum, average, higher_is_better) in zip(
            st.columns(3), SCORES
        ):
            value = result[key]
            difference = value - average
            column.metric(
                label,
                f"{fmt.format(value)} / {maximum}",
                # Streamlit picks arrow and colour from a leading "-", so keep the sign.
                delta=fmt.replace("{:", "{:+").format(difference) + " vs. average",
                delta_color="normal" if higher_is_better else "inverse",
                border=True,
            )
            column.caption(
                f"Scale {scale} · "
                f"**{'higher' if higher_is_better else 'lower'} is better** · "
                f"average student {fmt.format(average)}"
            )

        with st.expander("ℹ️ How to read these results"):
            st.markdown(
                """
| Score | Scale | Average student | Better is |
|---|---|---|---|
| Mental health index | 10–98 | 79.9 | higher |
| Academic GPA | 0–4.0 | 3.43 | higher |
| Perceived stress (Perceived Stress Scale) | 0–40 | 13.5 | **lower** |

- 🟢 **Green** arrows mean better than the average student, 🔴 **red** means worse. For stress,
  a *lower* score is better, so a score below average shows in green.
- **What drives these predictions:** almost entirely your **daily social media time** and your
  **sleep duration**. More daily use and less sleep predict lower mental health and GPA and
  higher stress. Platform, device and the other answers make very little difference.
- **These are estimates, not a diagnosis.** They are based on survey answers from 4,500
  students and show typical patterns, not what will happen to you. The models were trained on
  0.9–14 hours of daily use and 3–10.5 hours of sleep; answers outside these ranges are less
  reliable.
"""
            )