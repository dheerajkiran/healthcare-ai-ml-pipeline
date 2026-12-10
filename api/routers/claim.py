from fastapi import APIRouter, Request

from api.schemas.claim_schema import ClaimPredictionRequest
from api.schemas.response import PredictionResponse
from api.services.predictor import predict_result

router = APIRouter(prefix="/predict", tags=["Claim"])


@router.post("/claim", response_model=PredictionResponse)
def predict_claim(payload: ClaimPredictionRequest, request: Request):
    return predict_result("claim", payload.model_dump(), request.app.state.models)
