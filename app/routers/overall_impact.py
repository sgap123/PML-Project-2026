import pandas as pd
from fastapi import APIRouter, HTTPException, status

from app.pipelines import multinomial_habits_pipeline
from app.schemas.overall_impact import OverallImpactRequest
from app.schemas.prediction import PredictionResponse

router = APIRouter()


@router.post(
    "/predict/overall-impact/multinomial-logistic-regression-habits",
    response_model=PredictionResponse,
)
def predict_multinomial_habits(payload: OverallImpactRequest):
    if multinomial_habits_pipeline.model is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Multinomial habits model is unavailable.",
        )
    input_data = pd.DataFrame([payload.model_dump()])
    prediction, probabilities = multinomial_habits_pipeline.predict(input_data)
    return PredictionResponse(prediction=prediction, probabilities=probabilities)
