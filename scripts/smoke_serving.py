"""Verify real HTTP predictions against the explicitly selected serving models."""
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ.setdefault("MPLCONFIGDIR", str(ROOT / ".runtime/matplotlib"))
os.environ.setdefault("XDG_CACHE_HOME", str(ROOT / ".runtime/cache"))

import numpy as np
import pandas as pd
import requests
from api.schemas.risk_schema import RISK_EXAMPLE
from api.schemas.claim_schema import CLAIM_EXAMPLE
from api.services.model_loader import ModelStore


def main():
    base = "http://127.0.0.1:8000"
    health = requests.get(f"{base}/health", timeout=20)
    health.raise_for_status()
    assert health.json()["status"] == "ready"
    store = ModelStore(ROOT, source=os.environ.get("MODEL_SOURCE", "registry"))
    store.load_all()
    report = {"api": base, "health": health.json(), "predictions": {}, "payloads": {}}
    for task, payload in (("risk", RISK_EXAMPLE), ("claim", CLAIM_EXAMPLE)):
        response = requests.post(f"{base}/predict/{task}", json=payload, timeout=30)
        response.raise_for_status()
        body = response.json()
        loaded = store.get(task)
        assert body["model_source"] == loaded.source and body["model_version"] == loaded.version
        frame = pd.DataFrame([payload])[list(loaded.features)]
        assert body["prediction"] == loaded.pipeline.predict(frame)[0]
        np.testing.assert_allclose([body["probabilities"][str(c)] for c in loaded.pipeline.classes_],
                                   loaded.pipeline.predict_proba(frame)[0])
        report["predictions"][task] = body
        report["payloads"][task] = payload
    assert requests.post(f"{base}/predict/risk", json={**RISK_EXAMPLE, "age": -1}, timeout=10).status_code == 422
    assert requests.get(f"{base}/docs", timeout=10).status_code == 200
    report["invalid_input_status"] = 422
    report["swagger_status"] = 200
    output = ROOT / "outputs/serving"
    output.mkdir(parents=True, exist_ok=True)
    (output / "smoke_test.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report["predictions"], indent=2))


if __name__ == "__main__":
    main()
