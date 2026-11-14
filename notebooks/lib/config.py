from pathlib import Path

RANDOM_SEED = 42

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = PROJECT_ROOT / "data"
SPLIT_DIR = DATA_DIR / "splits"

DEFAULT_DATASET_NAME = "Social_media_impact_on_life.csv"


NUMERIC_FEATURES = [
    "age",
    "daily_usage_hours",
    "weekend_extra_hours",
    "sleep_duration_hours",
    "sleep_quality_score",
    "perceived_stress_score",
    "mental_health_index",
    "academic_performance_gpa",
]

DISCRETE_FEATURES = [
    "age",
    "sleep_quality_score",
]

CONTINUOUS_FEATURES = [
    f for f in NUMERIC_FEATURES
    if f not in DISCRETE_FEATURES
]

NOMINAL_FEATURES = {
    "gender": ["Female", "Male", "Non-Binary", "Prefer not to say"],
    "primary_platform": [
        "Instagram", "LinkedIn", "Reddit", "Snapchat",
        "TikTok", "X (Twitter)", "YouTube"
    ],
    "device_type": ["Laptop/PC", "Smartphone", "Tablet"],
}

BOOLEAN_FEATURES = [
    "late_night_usage",
]

ORDINAL_FEATURES = {
    "academic_level": [
        "High School", "Undergraduate", "Postgraduate"
    ],
    "social_comparison_frequency": [
        "Never", "Rarely", "Sometimes", "Frequently", "Always"
    ],
}

TARGET = "overall_impact"

TARGET_ORDER = [
    "Negative",
    "Neutral",
    "Beneficial",
]

ID_COLUMN = "student_id"