"""Stable API/UI response contract with labeled numeric probabilities."""
from typing import Annotated, Literal

from pydantic import BaseModel, Field, FiniteFloat

Probability = Annotated[FiniteFloat, Field(ge=0, le=1)]


class PredictionResponse(BaseModel):
    prediction: str
    probabilities: dict[str, Probability] | None = None
    confidence: Probability | None = None
    model_name: str
    model_version: str
    model_source: Literal["local_joblib", "mlflow_registry"] = "local_joblib"
    model_alias: str | None = None
    prediction_id: str | None = None
