from typing import Annotated, Literal

from fastapi import APIRouter, HTTPException, Query, Request

from monitoring.drift_monitor import run_psi_monitor

router = APIRouter(prefix="/monitoring", tags=["Monitoring"])


@router.get("/psi")
def psi(request: Request, model: Literal["risk", "claim"] = "risk",
        feature: str = "length_of_stay_hours",
        min_records: Annotated[int, Query(ge=10, le=10000)] = 10,
        window_size: Annotated[int, Query(ge=10, le=10000)] = 1000):
    try:
        return run_psi_monitor(request.app.state.events, model, request.app.state.models.get(model),
                               feature, min_records, window_size)
    except ValueError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error


@router.get("/status")
def status(request: Request):
    events, models = request.app.state.events, request.app.state.models
    return {**events.diagnostics(), "models": {
        task: {"model_name": loaded.name, "model_version": loaded.version, "source": loaded.source,
               "alias": loaded.alias, "baseline_ready": events.baselines.get(task, loaded) is not None}
        for task, loaded in models.models.items()}}
