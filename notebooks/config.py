from pathlib import Path
import os
import sys

RANDOM_SEED = 42

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def setup_notebook_environment():
    """Set the notebook kernel's working directory and import path to the repo root."""
    project_root = PROJECT_ROOT.resolve()
    os.chdir(project_root)

    root_path = str(project_root)
    if root_path not in sys.path:
        sys.path.insert(0, root_path)

    return project_root


DATA_DIR = PROJECT_ROOT / "data"
SPLIT_DIR = DATA_DIR / "splits"

DEFAULT_DATASET_NAME = "Social_media_impact_on_life.csv"


NUMERIC_FEATURES = [
    "age",
    "daily_usage_hours",
    "weekend_extra_hours",
    "sleep_duration_hours",
    "sleep_quality_score",
]

DISCRETE_FEATURES = [
    "age",
    "sleep_quality_score",
]

CONTINUOUS_FEATURES = [
    f for f in NUMERIC_FEATURES
    if f not in DISCRETE_FEATURES
]

CATEGORICAL_FEATURES = {
    "gender": ["Female", "Male", "Non-Binary", "Prefer not to say"],
    "primary_platform": [
        "Instagram", "LinkedIn", "Reddit", "Snapchat",
        "TikTok", "X (Twitter)", "YouTube"
    ],
    "device_type": ["Laptop/PC", "Smartphone", "Tablet"],
    "academic_level": [
        "High School", "Undergraduate", "Postgraduate"
    ],
    "social_comparison_frequency": [
        "Never", "Rarely", "Sometimes", "Frequently", "Always"
    ],
}

BOOLEAN_FEATURES = [
    "late_night_usage",
]

DEFAULT_TARGET = "overall_impact"

DEFAULT_TARGET_ORDER = [
    "Negative",
    "Neutral",
    "Beneficial",
]

ID_COLUMN = "student_id"

INPUT_FEATURES = (
    NUMERIC_FEATURES
    + list(CATEGORICAL_FEATURES)
    + BOOLEAN_FEATURES
)

CLASSIFICATION_TARGETS = ["overall_impact"]

REGRESSION_TARGETS = [
    "mental_health_index",
    "academic_performance_gpa",
    "perceived_stress_score",
]

TARGETS = CLASSIFICATION_TARGETS + REGRESSION_TARGETS


CLASSIFICATION_METRICS = 'f1_macro'
REGRESSION_METRICS     = 'neg_root_mean_squared_error'