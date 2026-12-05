from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from app.schemas import PredictionRequest, PredictionResponse

MODELS_DIR = Path(__file__).resolve().parents[1] / "models"

# Chosen model per target. Check that these match your saved filenames.
MODEL_FILES = {
    "mental_health_index": "svr.joblib",
    "academic_performance_gpa": "random_forest.joblib",
    "perceived_stress_score": "linear_regression.joblib",
    "overall_impact": "random_forest.joblib",
}


class Predictor:
    def __init__(self) -> None:
        # BaseModel.save() stores the fitted sklearn Pipeline, so that is what loads here.
        self.models = {
            target: joblib.load(MODELS_DIR / target / filename)
            for target, filename in MODEL_FILES.items()
        }

    def predict(self, request: PredictionRequest) -> PredictionResponse:
        # null values become NaN so the preprocessor can impute them.
        X = pd.DataFrame([request.model_dump()]).fillna(np.nan).infer_objects()
        return PredictionResponse(**{
            target: model.predict(X).tolist()[0]
            for target, model in self.models.items()
        })
