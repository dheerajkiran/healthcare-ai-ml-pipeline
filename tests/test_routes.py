"""Lecture 109: route contracts run without DVC artifacts or AWS credentials."""
from pathlib import Path

from fastapi.testclient import TestClient
import pytest

from api.main import create_app
from api.services.model_loader import ModelStore


@pytest.fixture
def client(tmp_path):
    with TestClient(create_app(ModelStore(tmp_path))) as value:
        yield value


def test_root_and_liveness_exist_without_model_artifacts(client):
    assert client.get("/").status_code == 200
    assert client.get("/live").json() == {"status": "alive"}
    assert client.get("/health").status_code == 503


@pytest.mark.parametrize("task", ["risk", "claim"])
def test_prediction_routes_validate_empty_bodies(client, task):
    assert client.post(f"/predict/{task}", json={}).status_code == 422
    assert client.get(f"/predict/{task}").status_code == 405


def test_documentation_and_monitoring_routes_are_registered(client):
    assert client.get("/docs").status_code == 200
    paths = client.get("/openapi.json").json()["paths"]
    assert {"/monitoring/psi", "/monitoring/status", "/predict/risk", "/predict/claim"} <= set(paths)
    assert client.get("/monitoring/psi").status_code == 503
