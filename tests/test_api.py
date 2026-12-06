"""Tests for the FastAPI prediction service, using the deployed models in models/."""

import pytest
from fastapi.testclient import TestClient

from app.main import app

VALID_REQUEST = {
    "age": 20,
    "daily_usage_hours": 3.0,
    "weekend_extra_hours": 1.0,
    "sleep_duration_hours": 7.0,
    "sleep_quality_score": 3,
    "gender": "Female",
    "primary_platform": "Instagram",
    "device_type": "Laptop/PC",
    "academic_level": "High School",
    "social_comparison_frequency": "Sometimes",
    "late_night_usage": False,
}


@pytest.fixture(scope="module")
def client():
    # The context manager runs the lifespan, which loads the four models.
    with TestClient(app) as test_client:
        yield test_client


def test_health(client):
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_predict_returns_all_four_outcomes(client):
    response = client.post("/predict", json=VALID_REQUEST)
    assert response.status_code == 200
    body = response.json()
    assert set(body) == {
        "mental_health_index",
        "academic_performance_gpa",
        "perceived_stress_score",
        "overall_impact",
    }
    assert body["overall_impact"] in {"Beneficial", "Neutral", "Negative"}
    # Predictions should lie in (or very near) each outcome's range.
    assert 0 <= body["mental_health_index"] <= 110
    assert 0 <= body["academic_performance_gpa"] <= 4.5
    assert -5 <= body["perceived_stress_score"] <= 45


def test_missing_values_are_imputed(client):
    request = dict.fromkeys(VALID_REQUEST)  # every field null
    response = client.post("/predict", json=request)
    assert response.status_code == 200


@pytest.mark.parametrize(
    "change",
    [
        {"gender": "Unknown"},  # unknown category
        {"daily_usage_hours": 25},  # more than 24 hours
        {"sleep_duration_hours": -1},  # negative
        {"favourite_colour": "blue"},  # unknown field
    ],
)
def test_invalid_requests_are_rejected(client, change):
    response = client.post("/predict", json={**VALID_REQUEST, **change})
    assert response.status_code == 422


def test_missing_field_is_rejected(client):
    request = {k: v for k, v in VALID_REQUEST.items() if k != "age"}
    response = client.post("/predict", json=request)
    assert response.status_code == 422
