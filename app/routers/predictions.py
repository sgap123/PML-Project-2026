import pandas as pd
from fastapi import APIRouter, HTTPException, status

from app.pipelines import student_impact_pipeline
from app.schemas.prediction import PredictionRequest, PredictionResponse

router = APIRouter()


@router.post(
    "/predict",
    response_model=PredictionResponse,
    status_code=status.HTTP_200_OK,
)
def predict(payload: PredictionRequest):
    """Analyze a student profile and predict social media impact risks."""
    try:
        input_data = pd.DataFrame([payload.model_dump()])
        prediction, probabilities = student_impact_pipeline.predict(input_data)
        return PredictionResponse(prediction=prediction, probabilities=probabilities)
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Wellbeing screening computation failed: {str(e)}",
        )
