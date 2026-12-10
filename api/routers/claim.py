from fastapi import APIRouter, BackgroundTasks, Request

from api.schemas.claim_schema import ClaimPredictionRequest
from api.schemas.response import PredictionResponse
from api.services.predictor import predict_and_schedule

router = APIRouter(prefix="/predict", tags=["Claim"])


@router.post("/claim", response_model=PredictionResponse)
def predict_claim(payload: ClaimPredictionRequest, request: Request, background_tasks: BackgroundTasks):
    return predict_and_schedule("claim", payload.model_dump(), request, background_tasks)
