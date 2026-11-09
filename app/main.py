from contextlib import asynccontextmanager
from fastapi import FastAPI, HTTPException, status
import pandas as pd
from app.schemas import PredictionRequest, PredictionResponse
from app.pipeline import ml_pipeline

@asynccontextmanager
async def lifespan(app: FastAPI):
    # Safely unpack model binaries into server context memory
    try:
        ml_pipeline.load_model()
    except Exception as e:
        print(f"CRITICAL: Failed to load Student Wellbeing ML Model: {e}")
    yield

app = FastAPI(
    title="Social Media Impact Screening API",
    description="AI for Social Good - Early-warning screen flagging negative or neutral social media impact combinations.",
    version="1.0.0",
    lifespan=lifespan
)

@app.get("/health", status_code=status.HTTP_200_OK)
def health_check():
    if ml_pipeline.model is None:
        raise HTTPException(status_code=503, detail="ML inference layer is down or loading")
    return {"status": "healthy"}

@app.post("/predict", response_model=PredictionResponse, status_code=status.HTTP_200_OK)
def predict(payload: PredictionRequest):
    """
    Accepts student profiles, analyzes demographic/behavior habits, 
    and predicts classification risks to flag proactive wellbeing support.
    """
    try:
        # Convert incoming payload straight into a single-row Pandas DataFrame 
        input_data = pd.DataFrame([payload.model_dump()])
        
        prediction, probabilities = ml_pipeline.predict(input_data)
        
        return PredictionResponse(prediction=prediction, probabilities=probabilities)
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Wellbeing screening computation failed: {str(e)}"
        )
