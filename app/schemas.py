from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class PredictionRequest(BaseModel):
    """Model inputs. Every field is required; send null for a missing value."""

    model_config = ConfigDict(extra="forbid")

    # Field order matches the column order used in training.
    age: int | None = Field(ge=0)
    daily_usage_hours: float | None = Field(ge=0, le=24)
    weekend_extra_hours: float | None = Field(ge=0, le=24)
    sleep_duration_hours: float | None = Field(ge=0, le=24)
    sleep_quality_score: int | None = Field(ge=0)
    gender: Literal["Female", "Male", "Non-Binary", "Prefer not to say"] | None
    primary_platform: Literal[
        "Instagram", "LinkedIn", "Reddit", "Snapchat",
        "TikTok", "X (Twitter)", "YouTube",
    ] | None
    device_type: Literal["Laptop/PC", "Smartphone", "Tablet"] | None
    academic_level: Literal["High School", "Undergraduate", "Postgraduate"] | None
    social_comparison_frequency: Literal[
        "Never", "Rarely", "Sometimes", "Frequently", "Always"
    ] | None
    late_night_usage: bool | None


class PredictionResponse(BaseModel):
    mental_health_index: float
    academic_performance_gpa: float
    perceived_stress_score: float
    overall_impact: Literal["Negative", "Neutral", "Beneficial"]
