from contextlib import asynccontextmanager

from fastapi import FastAPI
from app.routers.regression import router as regression_router
from app.pipelines import PIPELINES
from app.routers.health import router as health_router
from app.routers.overall_impact import router as overall_impact_router
from app.routers.predictions import router as predictions_router


@asynccontextmanager
async def lifespan(app: FastAPI):
    for name, pipeline in PIPELINES.items():
        try:
            pipeline.load_model()
        except Exception as e:
            print(f"CRITICAL: Failed to load {name} ML pipeline: {e}")
    yield


app = FastAPI(
    title="Social Media Impact Screening API",
    description="AI for Social Good - Early-warning screen flagging negative or neutral social media impact combinations.",
    version="1.0.0",
    lifespan=lifespan,
)

app.include_router(health_router)
app.include_router(predictions_router)
app.include_router(overall_impact_router)
app.include_router(regression_router)
