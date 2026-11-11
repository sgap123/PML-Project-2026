from fastapi import APIRouter, HTTPException, status

from app.pipelines import PIPELINES

router = APIRouter()


@router.get("/health", status_code=status.HTTP_200_OK)
def health_check():
    if any(pipeline.model is None for pipeline in PIPELINES.values()):
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="One or more ML inference pipelines are down or loading",
        )
    return {"status": "healthy"}
