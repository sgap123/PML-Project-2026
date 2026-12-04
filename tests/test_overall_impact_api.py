import joblib
import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from sklearn.dummy import DummyClassifier

from app.main import app
from app.pipelines import multinomial_habits_pipeline
from app.pipelines.overall_impact import MultinomialHabitsPipeline


MODEL_ROUTE = "/predict/overall-impact/multinomial-logistic-regression-habits"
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


def test_endpoint_loads_model_and_uses_its_class_order(tmp_path, monkeypatch):
    features = pd.DataFrame([PAYLOAD] * 6)
    labels = ["Beneficial", "Beneficial", "Beneficial", "Negative", "Neutral", "Neutral"]
    model = DummyClassifier(strategy="prior").fit(features, labels)
    path = tmp_path / "model.joblib"
    joblib.dump(model, path)
    pipeline = MultinomialHabitsPipeline(path)
    pipeline.load_model()
    monkeypatch.setattr(multinomial_habits_pipeline, "model", pipeline.model)

    response = TestClient(app).post(MODEL_ROUTE, json=PAYLOAD)
    assert response.status_code == 200
    data = response.json()
    assert data["prediction"] == "Beneficial"
    assert set(data["probabilities"]) == {"Beneficial", "Negative", "Neutral"}
    assert np.isclose(data["probabilities"]["Negative"], 1 / 6)
    assert np.isclose(data["probabilities"]["Neutral"], 2 / 6)


def test_endpoint_rejects_extra_targets_and_unknown_categories():
    client = TestClient(app)
    assert client.post(MODEL_ROUTE, json={**PAYLOAD, "mental_health_index": 60}).status_code == 422
    assert client.post(MODEL_ROUTE, json={**PAYLOAD, "gender": "unknown"}).status_code == 422


def test_endpoint_reports_missing_model(monkeypatch):
    monkeypatch.setattr(multinomial_habits_pipeline, "model", None)
    response = TestClient(app).post(MODEL_ROUTE, json=PAYLOAD)
    assert response.status_code == 503


def test_loading_missing_model_fails(tmp_path):
    pipeline = MultinomialHabitsPipeline(tmp_path / "missing.joblib")
    with pytest.raises(FileNotFoundError):
        pipeline.load_model()


def test_generic_overall_impact_route_has_no_default_model():
    response = TestClient(app).post("/predict/overall-impact", json=PAYLOAD)
    assert response.status_code == 404
