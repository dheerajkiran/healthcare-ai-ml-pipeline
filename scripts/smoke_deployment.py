"""Verify real API predictions, UI callbacks, validation, and PSI for any local deployment."""
import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from gradio_client import Client
import numpy as np
import pandas as pd
import requests

from api.schemas.claim_schema import CLAIM_EXAMPLE, ClaimPredictionRequest
from api.schemas.risk_schema import RISK_EXAMPLE, RiskPredictionRequest
from api.services.model_loader import ModelStore
from ui.gradio_app import RISK_FIELDS, CLAIM_FIELDS


def verify(api_url, ui_url):
    api_url, ui_url = api_url.rstrip("/"), ui_url.rstrip("/")
    session = requests.Session()
    session.trust_env = False
    health = session.get(api_url + "/health", timeout=20)
    health.raise_for_status()
    assert health.json()["status"] == "ready"
    assert session.get(api_url + "/live", timeout=20).json() == {"status": "alive"}
    assert session.get(api_url + "/docs", timeout=20).status_code == 200
    store = ModelStore(ROOT, source="local")
    store.load_all()
    assert not store.errors
    ui = Client(ui_url, verbose=False)
    report = {"api_url": api_url, "ui_url": ui_url, "health": health.json(), "tasks": {}}
    for task, example, cls, fields in [("risk", RISK_EXAMPLE, RiskPredictionRequest, RISK_FIELDS),
                                        ("claim", CLAIM_EXAMPLE, ClaimPredictionRequest, CLAIM_FIELDS)]:
        payload = cls.model_validate(example).model_dump()
        loaded = store.get(task)
        frame = pd.DataFrame([payload])[list(loaded.features)]
        native = loaded.pipeline.predict_proba(frame)[0]
        ids = set()
        for _ in range(10):
            response = session.post(api_url + f"/predict/{task}", json=payload, timeout=30)
            response.raise_for_status()
            body = response.json()
            assert body["model_source"] == "local_joblib" and body["model_version"] == loaded.version
            assert body["prediction"] == loaded.pipeline.predict(frame)[0]
            np.testing.assert_allclose([body["probabilities"][str(c)] for c in loaded.pipeline.classes_], native)
            ids.add(body["prediction_id"])
        assert len(ids) == 10
        displayed = ui.predict(*[example[field] for field in fields], api_name=f"/predict_{task}")
        assert displayed[0] == body["prediction"]
        assert displayed[2] == f"{body['confidence']:.1%}" and displayed[3] == loaded.version
        response = session.get(api_url + "/monitoring/psi", params={"model": task, "window_size": 10}, timeout=30)
        response.raise_for_status()
        psi = response.json()
        assert psi["records_used"] == 10 and isinstance(psi["psi"], float)
        assert psi["automatic_retraining"] is False
        report["tasks"][task] = {"prediction": body, "unique_predictions_checked": len(ids),
                                "matches_native_probabilities": True, "ui_callback_matches_api": True, "monitoring": psi}
    assert session.post(api_url + "/predict/risk", json={**RISK_EXAMPLE, "age": -1}, timeout=20).status_code == 422
    report["invalid_input_status"] = 422
    report["status"] = "passed"
    report["traffic"] = "Synthetic repeated examples; concentrated PSI is expected and is not an operational population finding."
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--api-url", default="http://127.0.0.1:8000")
    parser.add_argument("--ui-url", default="http://127.0.0.1:7860")
    parser.add_argument("--label", default="compose")
    args = parser.parse_args()
    if not args.label.replace("-", "").replace("_", "").isalnum():
        raise ValueError("Invalid report label")
    report = verify(args.api_url, args.ui_url)
    path = ROOT / f"outputs/deployment/{args.label}_smoke.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2) + "\n")
    print(f"{args.label}: both native-model predictions, UI callbacks, and PSI endpoints passed.")


if __name__ == "__main__":
    main()
