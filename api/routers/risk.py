from fastapi import APIRouter, BackgroundTasks, Request

from api.schemas.response import PredictionResponse
from api.schemas.risk_schema import RiskPredictionRequest
from api.services.predictor import predict_and_schedule

router = APIRouter(prefix="/predict", tags=["Risk"])


@router.post("/risk", response_model=PredictionResponse)
def predict_risk(payload: RiskPredictionRequest, request: Request, background_tasks: BackgroundTasks):
    return predict_and_schedule("risk", payload.model_dump(), request, background_tasks)
