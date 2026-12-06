from contextlib import asynccontextmanager

from fastapi import FastAPI, Request

from app.predictor import Predictor
from app.schemas import PredictionRequest, PredictionResponse


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.predictor = Predictor()
    yield


app = FastAPI(title="Student wellbeing prediction API", lifespan=lifespan)


@app.post("/predict", response_model=PredictionResponse)
def predict(payload: PredictionRequest, request: Request) -> PredictionResponse:
    return request.app.state.predictor.predict(payload)


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}