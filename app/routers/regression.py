from typing import Literal

import pandas as pd
from fastapi import APIRouter, HTTPException, status

from app.pipelines import regression_pipelines
from app.schemas.overall_impact import OverallImpactRequest
from app.schemas.regression import RegressionResponse

router = APIRouter()

Target = Literal["mental_health_index", "academic_performance_gpa", "perceived_stress_score"]
Model = Literal["linear_regression", "xgboost"]


@router.post("/predict/{target}/{model}", response_model=RegressionResponse)
def predict_regression(target: Target, model: Model, payload: OverallImpactRequest):
    """Predict a wellbeing score from a student's social media habits."""
    pipeline = regression_pipelines[(target, model)]
    if pipeline.model is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=f"{model} model for {target} is unavailable.",
        )
    input_data = pd.DataFrame([payload.model_dump()])
    return RegressionResponse(target=target, model=model, prediction=pipeline.predict(input_data))