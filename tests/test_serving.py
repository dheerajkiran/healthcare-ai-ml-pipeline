"""API/model/UI contracts, error paths, feature alignment, and real probabilities."""
from types import SimpleNamespace
import shutil

from fastapi.testclient import TestClient
import numpy as np
import pandas as pd
import pytest
import requests

from api.main import create_app
from api.schemas.claim_schema import CLAIM_EXAMPLE, ClaimPredictionRequest
from api.schemas.risk_schema import RISK_EXAMPLE, RiskPredictionRequest
from api.services.model_loader import LoadedModel, ModelStore
from api.services.predictor import predict_result
from monitoring.logger import PredictionLogger
from src.course import ROOT
from ui import gradio_app as ui


@pytest.fixture(scope="module")
def live_store():
    store = ModelStore(ROOT)
    store.load_all()
    assert not store.errors
    return store


@pytest.fixture(scope="module")
def client(live_store, tmp_path_factory):
    events = PredictionLogger(ROOT, log_dir=tmp_path_factory.mktemp("serving-test-logs"))
    with TestClient(create_app(live_store, events)) as value:
        yield value


@pytest.mark.parametrize("task,payload,labels", [
    ("risk", RISK_EXAMPLE, {"High", "Low", "Medium"}),
    ("claim", CLAIM_EXAMPLE, {"Paid", "Pending", "Rejected"}),
])
def test_prediction_matches_native_pipeline_and_numeric_class_probabilities(client, live_store, task, payload, labels):
    response = client.post(f"/predict/{task}", json=payload)
    assert response.status_code == 200
    body = response.json()
    loaded = live_store.get(task)
    frame = pd.DataFrame([payload])[list(loaded.features)]
    assert body["prediction"] == loaded.pipeline.predict(frame)[0]
    assert set(body["probabilities"]) == labels
    values = [body["probabilities"][str(label)] for label in loaded.pipeline.classes_]
    np.testing.assert_allclose(values, loaded.pipeline.predict_proba(frame)[0])
    assert sum(values) == pytest.approx(1)
    assert all(isinstance(value, float) for value in values)
    assert body["confidence"] == body["probabilities"][body["prediction"]]
    assert body["model_source"] == "local_joblib"
    assert body["model_version"] == loaded.version


@pytest.mark.parametrize("field,value", [
    ("age", -1), ("age", 121), ("age", 52.5), ("visit_month", 13),
    ("visit_dayofweek", 7), ("length_of_stay_hours", -2),
    ("chronic_flag", 2), ("city", "   "),
])
def test_invalid_risk_inputs_are_rejected(client, field, value):
    assert client.post("/predict/risk", json={**RISK_EXAMPLE, field: value}).status_code == 422


def test_missing_extra_and_post_outcome_fields_are_rejected(client):
    assert client.post("/predict/risk", json={}).status_code == 422
    assert client.post("/predict/claim", json={**CLAIM_EXAMPLE, "approved_amount": 42}).status_code == 422
    assert client.post("/predict/claim", json={**CLAIM_EXAMPLE, "provider_rejection_rate": 1.5}).status_code == 422
    assert client.post("/predict/claim", json={**CLAIM_EXAMPLE, "risk_score": "Unknown"}).status_code == 422
    assert client.get("/predict/risk").status_code == 405
    assert client.get("/health").json() == {"status": "ready", "models": {"risk": True, "claim": True}}


def test_openapi_matches_feature_contract_and_has_post_operations(client, live_store):
    schema = client.get("/openapi.json").json()
    for task, cls in (("risk", RiskPredictionRequest), ("claim", ClaimPredictionRequest)):
        assert set(cls.model_fields) == set(live_store.get(task).features)
        assert "post" in schema["paths"][f"/predict/{task}"]
        assert "get" not in schema["paths"][f"/predict/{task}"]
    assert client.get("/docs").status_code == 200


def test_model_loading_is_cached_during_application_lifespan(client, live_store, monkeypatch):
    import api.services.model_loader as loader
    monkeypatch.setattr(loader.joblib, "load", lambda *args: pytest.fail("Request unexpectedly reloaded a model"))
    live_store.load_all()
    assert client.post("/predict/risk", json=RISK_EXAMPLE).status_code == 200
    assert client.post("/predict/claim", json=CLAIM_EXAMPLE).status_code == 200


def test_missing_model_does_not_return_a_fake_prediction(tmp_path):
    with TestClient(create_app(ModelStore(tmp_path))) as degraded:
        assert degraded.get("/health").status_code == 503
        response = degraded.post("/predict/risk", json=RISK_EXAMPLE)
        assert response.status_code == 503
        assert "prediction" not in response.json()


def test_dvc_restored_models_serve_without_a_registry_database(tmp_path):
    assets = ["outputs/dvc/feature_schema.json"]
    for task in ("risk", "claim"):
        assets += [f"models/{task}_model_complete_pipeline.joblib", f"outputs/dvc/{task}/run.json"]
    for name in assets:
        target = tmp_path / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT / name, target)
    store = ModelStore(tmp_path)
    with TestClient(create_app(store)) as restored:
        assert not store.errors
        assert restored.post("/predict/risk", json=RISK_EXAMPLE).status_code == 200
        assert restored.post("/predict/claim", json=CLAIM_EXAMPLE).status_code == 200


def test_predictor_aligns_columns_and_uses_predict_proba():
    observed = []

    class Pipeline:
        classes_ = np.array(["High", "Low", "Medium"])

        def predict(self, frame):
            observed.append(list(frame.columns))
            return np.array(["Medium"])

        def predict_proba(self, frame):
            return np.array([[.1, .2, .7]])

    loaded = LoadedModel(Pipeline(), ("age", "city"), "test", "sha256:test")
    store = SimpleNamespace(get=lambda task: loaded)
    result = predict_result("risk", {"city": "Pune", "age": 50}, store)
    assert observed == [["age", "city"]]
    assert result.probabilities == {"High": .1, "Low": .2, "Medium": .7}
    assert result.confidence == .7


@pytest.mark.parametrize("task,payload,cls,fields", [
    ("risk", RISK_EXAMPLE, RiskPredictionRequest, ui.RISK_FIELDS),
    ("claim", CLAIM_EXAMPLE, ClaimPredictionRequest, ui.CLAIM_FIELDS),
])
def test_ui_posts_exact_contract_and_displays_prediction(monkeypatch, task, payload, cls, fields):
    calls = []
    label = "Medium" if task == "risk" else "Pending"
    body = {"prediction": label, "probabilities": {label: 1.0}, "confidence": 1.0,
            "model_name": "test", "model_version": "sha256:test", "model_source": "local_joblib"}

    def post(url, **kwargs):
        calls.append((url, kwargs))
        return SimpleNamespace(status_code=200, json=lambda: body)

    monkeypatch.setattr(ui.requests, "post", post)
    result = ui.submit_form(task, *[payload[field] for field in fields])
    assert result == (label, {label: 1.0}, "100.0%", "sha256:test")
    assert calls[0][0].endswith(f"/predict/{task}")
    assert calls[0][1]["json"] == cls.model_validate(payload).model_dump()
    assert calls[0][1]["timeout"] == (3, 20)


@pytest.mark.parametrize("error,message", [
    (requests.ConnectionError("offline"), "unavailable"), (requests.Timeout("slow"), "too long"),
])
def test_ui_handles_backend_connection_failures(monkeypatch, error, message):
    def fail(*args, **kwargs):
        raise error
    monkeypatch.setattr(ui.requests, "post", fail)
    with pytest.raises(ValueError, match=message):
        ui.request_prediction("risk", RISK_EXAMPLE)


@pytest.mark.parametrize("status,body,message", [
    (422, {}, "rejected an input"), (503, {}, "could not complete"),
    (200, {"prediction: ": "Medium"}, "unexpected response"),
])
def test_ui_rejects_wrong_response_shape_instead_of_a_silent_fallback(monkeypatch, status, body, message):
    monkeypatch.setattr(ui.requests, "post", lambda *args, **kwargs: SimpleNamespace(status_code=status, json=lambda: body))
    with pytest.raises(ValueError, match=message):
        ui.request_prediction("risk", RISK_EXAMPLE)
