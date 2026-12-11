"""Lectures 111/114: restored bytes must load and match the entire serving contract."""
import json
from pathlib import Path
import sys

from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from build_release import build_release
from api.main import create_app
from api.schemas.claim_schema import CLAIM_EXAMPLE
from api.schemas.risk_schema import RISK_EXAMPLE
from api.services.model_loader import ModelStore
from monitoring.logger import PredictionLogger


def test_restored_release_has_matching_model_schema_data_and_baselines():
    release = build_release(ROOT)
    assert len(release["files"]) == 8
    assert len(release["bundle_sha256"]) == 64
    assert all(row["source"] == "local_joblib" for row in release["models"].values())


def test_both_restored_models_make_real_predictions_and_log_without_mlflow(tmp_path):
    store = ModelStore(ROOT, source="local")
    events = PredictionLogger(ROOT, log_dir=tmp_path)
    with TestClient(create_app(store, events)) as client:
        assert client.get("/health").status_code == 200
        for task, payload in [("risk", RISK_EXAMPLE), ("claim", CLAIM_EXAMPLE)]:
            result = client.post(f"/predict/{task}", json=payload)
            assert result.status_code == 200
            body = result.json()
            assert body["model_source"] == "local_joblib"
            assert abs(sum(body["probabilities"].values()) - 1) < 1e-6
            assert body["confidence"] == body["probabilities"][body["prediction"]]
            assert body["model_version"] == store.get(task).version
        status = client.get("/monitoring/status").json()
        assert all(row["baseline_ready"] for row in status["models"].values())
        assert status["written"] == {"audit": 2, "features": 2}
