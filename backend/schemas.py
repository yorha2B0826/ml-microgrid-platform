from datetime import datetime
from typing import Literal

from pydantic import BaseModel, Field, field_validator


class ArrivalRequest(BaseModel):
    arrival: datetime
    device: Literal["AC", "DC"] = "AC"
    declared_hours: float | None = Field(default=None, gt=0, le=168, allow_inf_nan=False)
    declared_kwh: float | None = Field(default=None, ge=0, le=250, allow_inf_nan=False)

    @field_validator("arrival")
    @classmethod
    def local_time(cls, value):
        if value.tzinfo is not None:
            raise ValueError("Use a naive timestamp in America/Los_Angeles local time")
        return value


class ArrivalPrediction(BaseModel):
    short_score: float
    threshold: float
    short_stay: bool
    predicted_kwh: float
    predicted_hours: float


class Health(BaseModel):
    status: Literal["ready"]
    test_windows: int
    model_stages: list[str]
