from pydantic import BaseModel


class RegressionResponse(BaseModel):
    target: str
    model: str
    prediction: float