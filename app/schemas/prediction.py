from pydantic import BaseModel, Field


class PredictionRequest(BaseModel):
    # Demographics & Behavior Features
    Age: int = Field(..., description="Age of the student", example=20)
    Daily_Usage_Hours: float = Field(
        ..., description="Average daily screen time on social media", example=3.5
    )
    Weekend_Extra_Hours: float = Field(
        ..., description="Weekend excess hours spent online", example=2.0
    )
    Sleep_Duration_Hours: float = Field(
        ..., description="Nightly sleep duration in hours", example=6.5
    )
    Sleep_Quality_Score: int = Field(
        ..., description="Subjective sleep quality score (1–5)", example=3
    )

    # Categorical Features
    Gender: str = Field(..., description="Gender identity of the student", example="Female")
    Academic_Level: str = Field(
        ...,
        description="Current academic stage from High School to Postgraduate",
        example="Undergraduate",
    )
    Primary_Platform: str = Field(..., description="Main social platform used", example="Instagram")
    Device_Type: str = Field(..., description="Primary device used for access", example="Smartphone")
    Late_Night_Usage: str = Field(
        ..., description="Indicator of late-night scrolling habits", example="Yes"
    )
    Social_Comparison_Frequency: str = Field(
        ..., description="Frequency of online social comparison", example="Sometimes"
    )

    # Psychometrics & Co-outcomes
    Perceived_Stress_Score: float = Field(
        ..., description="Perceived Stress Scale score (0–40)", example=24.0
    )
    Mental_Health_Index: float = Field(
        ..., description="Composite Mental Health Index (10–98)", example=62.0
    )
    Academic_Performance_GPA: float = Field(..., description="Cumulative GPA metric", example=3.2)


class PredictionResponse(BaseModel):
    prediction: str = Field(
        ...,
        description="Predicted Multi-class Impact Label: Beneficial, Neutral, or Negative",
    )
    probabilities: dict[str, float] = Field(
        ..., description="Prediction probability distribution across target classes"
    )
