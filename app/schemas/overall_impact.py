from typing import Literal

from pydantic import BaseModel, ConfigDict

class OverallImpactRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    age: int
    daily_usage_hours: float
    weekend_extra_hours: float
    sleep_duration_hours: float
    sleep_quality_score: int
    gender: Literal["Female", "Male", "Non-Binary", "Prefer not to say"]
    primary_platform: Literal[
        "Instagram", "LinkedIn", "Reddit", "Snapchat", "TikTok", "X (Twitter)", "YouTube"
    ]
    device_type: Literal["Laptop/PC", "Smartphone", "Tablet"]
    academic_level: Literal["High School", "Undergraduate", "Postgraduate"]
    social_comparison_frequency: Literal["Never", "Rarely", "Sometimes", "Frequently", "Always"]
    late_night_usage: bool
