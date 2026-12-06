"""ML checks on the deployed models in models/.

1. Every deployed model loads and predicts.
2. Behavioural tests: predictions move in the direction the data shows
   (more daily use -> worse outcomes, more sleep -> better outcomes).
3. Performance gate: on the held-out test split, each model must stay close
   to the score reported in the final report and clearly beat the baseline.
   Skipped when the dataset is not available (it needs Kaggle credentials).
"""

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import f1_score, root_mean_squared_error

from app.predictor import MODEL_FILES, MODELS_DIR, Predictor
from notebooks.config import DATA_DIR, DEFAULT_DATASET_NAME, INPUT_FEATURES, SPLIT_DIR

STUDENT = {
    "age": 20,
    "daily_usage_hours": 4.0,
    "weekend_extra_hours": 1.5,
    "sleep_duration_hours": 7.0,
    "sleep_quality_score": 3,
    "gender": "Female",
    "primary_platform": "Instagram",
    "device_type": "Smartphone",
    "academic_level": "Undergraduate",
    "social_comparison_frequency": "Sometimes",
    "late_night_usage": False,
}

# Held-out test scores in the report, with a small tolerance.
# RMSE must stay below the limit; macro F1 must stay above it.
PERFORMANCE_LIMITS = {
    "mental_health_index": 6.5,  # report: 5.99, baseline 12.80
    "academic_performance_gpa": 0.30,  # report: 0.274, baseline 0.386
    "perceived_stress_score": 4.8,  # report: 4.49, baseline 7.10
    "overall_impact": 0.70,  # report: macro F1 0.749, baseline 0.30
}


@pytest.fixture(scope="module")
def models():
    return Predictor().models


def frame(**changes) -> pd.DataFrame:
    return pd.DataFrame([{**STUDENT, **changes}])[INPUT_FEATURES]


def test_every_deployed_model_file_exists():
    for target, filename in MODEL_FILES.items():
        assert (MODELS_DIR / target / filename).is_file(), f"{target}/{filename} missing"


def test_models_predict_one_value_per_row(models):
    X = pd.concat([frame(), frame(daily_usage_hours=10.0)], ignore_index=True)
    for target, model in models.items():
        predictions = model.predict(X)
        assert len(predictions) == 2, target
    assert set(models["overall_impact"].classes_) == {"Beneficial", "Neutral", "Negative"}


@pytest.mark.parametrize(
    ("target", "higher_is_better"),
    [
        ("mental_health_index", True),
        ("perceived_stress_score", False),
    ],
)
def test_more_daily_use_predicts_worse_outcome(models, target, higher_is_better):
    light, heavy = (
        models[target].predict(frame(daily_usage_hours=hours))[0] for hours in (2.0, 10.0)
    )
    assert (light > heavy) if higher_is_better else (light < heavy)


@pytest.mark.parametrize(
    ("target", "higher_is_better"),
    [
        ("mental_health_index", True),
        ("perceived_stress_score", False),
    ],
)
def test_more_sleep_predicts_better_outcome(models, target, higher_is_better):
    short, long = (
        models[target].predict(frame(sleep_duration_hours=hours))[0] for hours in (4.0, 9.0)
    )
    assert (long > short) if higher_is_better else (long < short)


def test_heavy_use_and_little_sleep_is_flagged(models):
    risky = frame(
        daily_usage_hours=12.0,
        sleep_duration_hours=4.0,
        sleep_quality_score=1,
        late_night_usage=True,
    )
    assert models["overall_impact"].predict(risky)[0] in {"Neutral", "Negative"}


DATA_AVAILABLE = (DATA_DIR / DEFAULT_DATASET_NAME).is_file() and (
    SPLIT_DIR / "test_idx.npy"
).is_file()


@pytest.mark.skipif(not DATA_AVAILABLE, reason="dataset or split not downloaded")
@pytest.mark.parametrize("target", list(PERFORMANCE_LIMITS))
def test_performance_on_held_out_test_split(models, target):
    from notebooks.lib.data.loading import load_dataset
    from notebooks.lib.data.splitting import get_train_test_split

    X, y = load_dataset(DEFAULT_DATASET_NAME, target)
    _, X_test, _, y_test = get_train_test_split(X, y)
    predictions = models[target].predict(X_test[INPUT_FEATURES])

    limit = PERFORMANCE_LIMITS[target]
    if target == "overall_impact":
        score = f1_score(y_test, predictions, average="macro")
        assert score >= limit, f"macro F1 {score:.3f} below {limit}"
    else:
        score = root_mean_squared_error(y_test, predictions)
        assert score <= limit, f"RMSE {score:.3f} above {limit}"
        assert np.isfinite(predictions).all()
