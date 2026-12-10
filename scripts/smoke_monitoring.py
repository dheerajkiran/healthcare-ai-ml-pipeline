"""Verify both real HTTP prediction/audit paths and the live PSI endpoints."""
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ.setdefault("MPLCONFIGDIR", str(ROOT / ".runtime/matplotlib"))
os.environ.setdefault("XDG_CACHE_HOME", str(ROOT / ".runtime/cache"))

import requests
from api.schemas.risk_schema import RISK_EXAMPLE, RiskPredictionRequest
from api.schemas.claim_schema import CLAIM_EXAMPLE, ClaimPredictionRequest
from src.utils import hash_input


def main():
    base = "http://127.0.0.1:8000"
    assert requests.get(base + "/health", timeout=10).status_code == 200
    report = {"timestamp": datetime.now(timezone.utc).isoformat(),
              "traffic": "Synthetic verification requests", "predictions": {}, "monitoring": {}}
    for task, example, cls in [("risk", RISK_EXAMPLE, RiskPredictionRequest),
                                ("claim", CLAIM_EXAMPLE, ClaimPredictionRequest)]:
        payload = cls.model_validate(example).model_dump()
        ids = []
        for _ in range(10):
            response = requests.post(base + f"/predict/{task}", json=payload, timeout=20)
            response.raise_for_status()
            body = response.json()
            assert body["model_source"] == "mlflow_registry" and body["prediction_id"]
            ids.append(body["prediction_id"])
        # The response is sent before background writes; allow those writes to finish.
        deadline = time.monotonic() + 5
        while True:
            rows = [json.loads(line) for line in (ROOT / "logs/audit.jsonl").read_text().splitlines()]
            matching = {row["prediction_id"]: row for row in rows if row["prediction_id"] in ids}
            if len(matching) == 10 or time.monotonic() >= deadline:
                break
            time.sleep(.05)
        assert len(matching) == 10
        assert all(row["model_version"] == body["model_version"] and row["input_hash"] == hash_input(payload)
                   for row in matching.values())
        response = requests.get(base + "/monitoring/psi", params={"model": task, "window_size": 10}, timeout=20)
        response.raise_for_status()
        result = response.json()
        assert result["records_used"] == 10 and isinstance(result["psi"], float)
        assert result["automatic_retraining"] is False
        report["predictions"][task] = {**body, "audit_events_verified": len(matching)}
        report["monitoring"][task] = result
    report["status"] = requests.get(base + "/monitoring/status", timeout=10).json()
    path = ROOT / "outputs/monitoring/http_smoke_test.json"
    path.write_text(json.dumps(report, indent=2) + "\n")
    print("Verified both registry prediction routes, 20 matching audit events, and live PSI reports.")


if __name__ == "__main__":
    main()
