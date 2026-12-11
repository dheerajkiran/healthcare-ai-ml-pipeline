"""Lecture 110: schema meaning, ordering, and outcome-leakage boundaries."""
import json
from pathlib import Path

import pytest

from api.schemas.claim_schema import ClaimPredictionRequest
from api.schemas.risk_schema import RiskPredictionRequest

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize("task,cls,count", [("risk", RiskPredictionRequest, 14), ("claim", ClaimPredictionRequest, 18)])
def test_feature_schema_has_the_exact_typed_predictors(task, cls, count):
    schema = json.loads((ROOT / "outputs/feature_schema.json").read_text())
    features = schema[f"{task}_model_features"]
    assert isinstance(schema, dict) and len(features) == len(set(features)) == count
    assert set(features) == set(cls.model_fields)
    assert not {"patient_id", "visit_id", "claim_status", "approved_amount", "payment_days"} & set(features)
    if task == "risk":
        assert "risk_score" not in features
