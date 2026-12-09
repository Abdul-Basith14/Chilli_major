"""Prediction API response schemas."""

from typing import Literal

from pydantic import BaseModel, Field


class Top5Prediction(BaseModel):
    class_name: str
    probability: float = Field(ge=0, le=1)


class PredictionResponse(BaseModel):
    status: Literal["prediction_ready", "model_not_ready", "error"]
    mode: Literal["binary", "multiclass", "ftir"]
    predicted_class: str | None = None
    confidence: float | None = Field(default=None, ge=0, le=1)
    class_probabilities: dict[str, float] | None = None
    top5_predictions: list[Top5Prediction] | None = None
    estimated_concentration_percent: float | None = None
    gradcam_overlay: str | None = None
    message: str | None = None
    filename: str | None = None
    file_size_bytes: int | None = Field(default=None, ge=0)
