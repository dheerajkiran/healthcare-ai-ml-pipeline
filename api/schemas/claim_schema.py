"""Eighteen engineered claim inputs; approved/payment outcomes are excluded."""
from typing import Literal

from pydantic import ConfigDict, Field, FiniteFloat

from api.schemas.risk_schema import Nonnegative, RISK_EXAMPLE, RiskPredictionRequest

CLAIM_EXAMPLE = {**RISK_EXAMPLE, "risk_score": "High", "billed_amount": 65000.,
                 "provider_rejection_rate": .257, "high_cost_visit_flag": 1}


class ClaimPredictionRequest(RiskPredictionRequest):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True,
                              json_schema_extra={"examples": [CLAIM_EXAMPLE]})
    risk_score: Literal["Low", "Medium", "High"]
    billed_amount: Nonnegative
    provider_rejection_rate: FiniteFloat = Field(ge=0, le=1)
    high_cost_visit_flag: int = Field(ge=0, le=1)
