import pytest
from fastapi.testclient import TestClient

from app.main import app
from app.pipelines import REGRESSION_MODELS, REGRESSION_TARGETS, regression_pipelines

PAYLOAD = {
    "age": 20,
    "daily_usage_hours": 3.5,
    "weekend_extra_hours": 2.0,
    "sleep_duration_hours": 6.5,
    "sleep_quality_score": 3,
    "gender": "Female",
    "primary_platform": "Instagram",
    "device_type": "Smartphone",
    "academic_level": "Undergraduate",
    "social_comparison_frequency": "Sometimes",
    "late_night_usage": True,
}


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:  # "with" runs startup, which loads the models
        yield c


@pytest.mark.parametrize("target", REGRESSION_TARGETS)
@pytest.mark.parametrize("model", REGRESSION_MODELS)
def test_every_target_and_model_returns_a_number(client, target, model):
    response = client.post(f"/predict/{target}/{model}", json=PAYLOAD)
    assert response.status_code == 200
    data = response.json()
    assert data["target"] == target
    assert data["model"] == model
    assert isinstance(data["prediction"], float)


def test_more_daily_usage_predicts_lower_gpa(client):
    url = "/predict/academic_performance_gpa/linear_regression"
    low = client.post(url, json={**PAYLOAD, "daily_usage_hours": 1}).json()["prediction"]
    high = client.post(url, json={**PAYLOAD, "daily_usage_hours": 8}).json()["prediction"]
    assert high < low


def test_rejects_unknown_target_model_and_bad_input(client):
    assert client.post("/predict/unknown/xgboost", json=PAYLOAD).status_code == 422
    assert client.post("/predict/academic_performance_gpa/unknown", json=PAYLOAD).status_code == 422
    assert client.post(
        "/predict/academic_performance_gpa/xgboost", json={**PAYLOAD, "gender": "unknown"}
    ).status_code == 422


def test_reports_missing_model(client, monkeypatch):
    monkeypatch.setattr(regression_pipelines[("academic_performance_gpa", "xgboost")], "model", None)
    response = client.post("/predict/academic_performance_gpa/xgboost", json=PAYLOAD)
    assert response.status_code == 503