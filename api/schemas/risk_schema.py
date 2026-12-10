"""Fourteen engineered risk inputs, matching the fitted course pipeline."""
from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field, FiniteFloat

Text = Annotated[str, Field(min_length=1, max_length=100)]
Nonnegative = Annotated[FiniteFloat, Field(ge=0)]

RISK_EXAMPLE = {
    "age": 52, "gender": "M", "city": "Bangalore", "insurance_provider": "CareOne",
    "chronic_flag": 1, "department": "Cardiology", "visit_type": "ER", "doctor_id": 101,
    "length_of_stay_hours": 48., "days_since_registration": 300, "visit_frequency": 4,
    "avg_los_per_patient": 36.5, "visit_month": 3, "visit_dayofweek": 2,
}


class RiskPredictionRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True,
                              json_schema_extra={"examples": [RISK_EXAMPLE]})
    age: int = Field(ge=0, le=120)
    gender: Text
    city: Text
    insurance_provider: Text
    chronic_flag: int = Field(ge=0, le=1)
    department: Text
    visit_type: Text
    doctor_id: int = Field(ge=0)
    length_of_stay_hours: Nonnegative
    days_since_registration: int = Field(ge=0)
    visit_frequency: int = Field(ge=0)
    avg_los_per_patient: Nonnegative
    visit_month: int = Field(ge=1, le=12)
    visit_dayofweek: int = Field(ge=0, le=6, description="Monday=0, Sunday=6")
