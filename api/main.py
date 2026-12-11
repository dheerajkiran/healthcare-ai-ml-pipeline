"""FastAPI serving and monitoring; local snapshots support Docker and Kubernetes."""
from contextlib import asynccontextmanager
import os

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

from api.routers import claim, monitoring, risk
from api.services.model_loader import ModelStore, ModelUnavailable
from monitoring.logger import PredictionLogger


def create_app(store=None, event_logger=None):
    @asynccontextmanager
    async def lifespan(application):
        application.state.models = store if store is not None else ModelStore(source=os.environ.get("MODEL_SOURCE", "registry"))
        application.state.models.load_all()
        application.state.events = event_logger if event_logger is not None else PredictionLogger(application.state.models.root)
        try:
            yield
        finally:
            application.state.events.close()

    application = FastAPI(title="Healthcare Prediction API", version="1.23.0", lifespan=lifespan,
        description="Local course demonstration using retrospective synthetic features and saved RF pipelines.")
    application.include_router(risk.router)
    application.include_router(claim.router)
    application.include_router(monitoring.router)

    @application.get("/", tags=["Status"])
    def root():
        return {"message": "Healthcare Prediction API", "docs": "/docs", "health": "/health"}

    @application.get("/health", tags=["Status"])
    def health(request: Request):
        models = request.app.state.models
        ready = {task: task in models.models for task in ("risk", "claim")}
        return JSONResponse({"status": "ready" if all(ready.values()) else "degraded", "models": ready},
                            status_code=200 if all(ready.values()) else 503)

    @application.get("/live", tags=["Status"])
    def live():
        return {"status": "alive"}

    @application.exception_handler(ModelUnavailable)
    async def unavailable(request, error):
        return JSONResponse({"detail": "The requested prediction model is unavailable."}, status_code=503)

    @application.exception_handler(ValueError)
    async def invalid_model_response(request, error):
        return JSONResponse({"detail": "The prediction model could not produce a valid response."}, status_code=500)

    return application


app = create_app()
