from fastapi import APIRouter, Request

from api.schemas.response import PredictionResponse
from api.schemas.risk_schema import RiskPredictionRequest
from api.services.predictor import predict_result

router = APIRouter(prefix="/predict", tags=["Risk"])


@router.post("/risk", response_model=PredictionResponse)
def predict_risk(payload: RiskPredictionRequest, request: Request):
    return predict_result("risk", payload.model_dump(), request.app.state.models)
