"""Build the prediction audit and PSI walkthrough, lectures 92–98."""
from build_notebooks import bootstrap, code, md, write


def main():
    write("11_Prediction_Logging_and_Drift.ipynb", [
        md('''# Prediction logging and drift monitoring — lectures 92–98
Continue after notebook **10**. Prediction auditing connects the served model
version to an input fingerprint and outcome. Separate fixed-bin feature telemetry
makes drift measurement possible without placing raw request bodies in logs.
The examples use retrospective synthetic healthcare features.'''), bootstrap(),
        md('''## 92 · Prediction logging flow
The HTTP path remains form → API → fitted pipeline → prediction response.
`BackgroundTasks` schedules best-effort audit/feature writes after the response
body is sent. Prediction IDs join the response, audit event, and telemetry event.
In-process tasks are not a durable queue: a crash can lose an event.
Write failure counters are exposed at `/monitoring/status`.'''),
        code('''import json
import tempfile
from pathlib import Path
import pandas as pd
from fastapi.testclient import TestClient
from api.main import create_app
from api.services.model_loader import ModelStore
from api.schemas.risk_schema import RISK_EXAMPLE, RiskPredictionRequest
from monitoring.logger import PredictionLogger
from monitoring.baseline import BaselineStore
from monitoring.drift_monitor import calculate_psi, interpret_psi
from src.utils import hash_input

store = ModelStore(ROOT, source="registry")
store.load_all()
assert not store.errors
display(pd.DataFrame([{"task": task, "model": model.name, "version": model.version,
                      "alias": model.alias, "source": model.source}
                     for task, model in store.models.items()]))'''),
        md('''## 93–94 · Structured logger and predictor integration
One bounded rotating JSONL stream records timestamp, prediction ID, task, model
name/version/source/alias, training run, canonical input hash, outcome, and
predicted-class probability. A second stream stores allowlisted numeric bin IDs.
No request body, patient ID, city, or insurer is copied into either event.
Handlers belong to the application lifecycle and are closed on shutdown.
Invalid requests and failed predictions do not become successful audit events.

The code below uses temporary logs, leaving live API telemetry separate.'''),
        code('''with tempfile.TemporaryDirectory(prefix="healthcare-notebook98-") as directory:
    events = PredictionLogger(ROOT, log_dir=directory)
    with TestClient(create_app(store, events)) as client:
        response = client.post("/predict/risk", json=RISK_EXAMPLE)
        assert response.status_code == 200
        result = response.json()
        audit = json.loads((Path(directory) / "audit.jsonl").read_text())
        telemetry = json.loads((Path(directory) / "features.jsonl").read_text())
        assert audit["prediction_id"] == telemetry["prediction_id"] == result["prediction_id"]
        assert audit["model_version"] == store.get("risk").version
        assert "input_data" not in audit and "input_data" not in telemetry
        status = client.get("/monitoring/status").json()
display(pd.Series(result, name="API response"))
display(pd.Series(audit, name="Audit event"))
display(pd.Series(telemetry, name="Feature-bin event"))
print("Write failures:", status["write_failures"])'''),
        md('''## 95 · Canonical hashing and exact model identity
SHA-256 fingerprints the validated, normalized input; dictionary order does not
change the fingerprint. Numeric normalization occurs in Pydantic before hashing.
Hashes cannot reconstruct feature distributions and are not encryption or a
guarantee of anonymity. Bin telemetry and model outcomes still need access and
retention controls in a real system.

The loader resolves risk `production` and claim `staging` aliases once, then
loads their exact numeric MLflow versions. Responses and audit records refer to
that loaded version, avoiding a second lookup while aliases might change.
Claim staging remains a teaching choice, not production promotion. Set
`MODEL_SOURCE=local` to explicitly use verified DVC snapshots without a registry;
there is no silent registry-to-local fallback. Restart to change served models.'''),
        code('''normalized = RiskPredictionRequest.model_validate(RISK_EXAMPLE).model_dump()
assert hash_input(normalized) == hash_input(dict(reversed(list(normalized.items()))))
assert audit["input_hash"] == hash_input(normalized)
print("Canonical SHA-256:", audit["input_hash"])
baselines = BaselineStore(ROOT / "outputs/monitoring/feature_baseline.json")
baseline = baselines.get("risk", store.get("risk"))
assert baseline is not None
display(pd.Series(baseline["training"], name="Training-only baseline provenance"))'''),
        md('''## 96 · Population Stability Index
For matching fixed bins, PSI = Σ(actual − expected) × ln(actual / expected).
The course interpretation is stable below 0.1, moderate from 0.1 to below 0.2,
and significant at or above 0.2. These are teaching thresholds, not universal
statistical guarantees. Both distributions are epsilon-smoothed and renormalized
before evaluation so zero-count bins remain finite.

Quantile edges are fitted only on the model's chronological training partition.
Those edges remain fixed for incoming values. Unbounded outer bins retain
outliers; a separate bin counts missing values. Constant training features use
a narrow interval around the constant so later shifts can still be detected.'''),
        code('''expected, actual = [.2, .5, .3], [.4, .3, .3]
psi = calculate_psi(expected, actual)
print("Hand-sized example:", psi, interpret_psi(psi))
assert calculate_psi(expected, expected) == 0
assert calculate_psi([1, 0], [0, 1]) > 0
display(pd.DataFrame(baseline["features"]["length_of_stay_hours"]["expected_distribution"],
                     columns=["expected_fraction"]))'''),
        md('''## 97 · Drift feedback loop
Prediction events → matching-version PSI → data-quality and population review
→ trusted labels and refreshed dataset → reproducible training/evaluation
→ promotion gate → reviewed rollout → continued monitoring.

An alert recommends investigation; it does not automatically retrain or promote
a model. Feature drift does not establish concept drift or accuracy loss.
Delayed outcome labels, subgroup evaluation, calibration, and business/clinical
validation are needed to assess the effect on predictions.'''),
        md('''## 98 · Working PSI endpoint and the hash-only logging problem
GET `/monitoring/psi?model=risk&feature=length_of_stay_hours` reads retained
feature-bin events matching the exact task, model source/version, training run,
and baseline ID. The default minimum is 10 and the recent window is 1,000.
Empty or undersized windows report `insufficient_data`, with no PSI conclusion.
Missing/stale baselines report `baseline_unavailable`. Malformed, duplicate,
wrong-version, and invalid-bin events are counted and excluded.

The instructor demonstration cannot calculate PSI from hash-only entries and
uses an arbitrary baseline. Here a separate binned stream and a verified
training-derived baseline make the full path work. Ten records demonstrate the
mechanism; reliable operational thresholds need larger representative windows.
The allowlist covers age/LOS for risk and age/LOS/billed amount for claims;
categorical and multivariate drift remain future extensions.'''),
        code('''# Saved real-pipeline API demonstration, generated by scripts/demo_monitoring.py.
demo = json.loads((ROOT / "outputs/monitoring/demo_results.json").read_text())
display(pd.DataFrame([{ "scenario": name, "records": demo[name]["records_used"],
                       "psi": demo[name]["psi"], "status": demo[name]["status"]}
                      for name in ["empty", "stable", "shifted"]]))
assert demo["stable"]["status"] == "stable"
assert demo["shifted"]["status"] == "significant_drift"
assert demo["shifted"]["automatic_retraining"] is False
display(Image(filename=str(ROOT / "outputs/monitoring/psi_comparison.png"), width=1000))
http = ROOT / "outputs/monitoring/http_smoke_test.json"
if http.exists():
    receipt = json.loads(http.read_text())
    display(pd.DataFrame(receipt["predictions"]).T)
    print("Live HTTP telemetry:", receipt["status"]["delivery"])'''),
        md('''## Run and inspect
```bash
.venv/bin/python scripts/setup_monitoring.py
.venv/bin/python -m uvicorn api.main:app --host 127.0.0.1 --port 8000
.venv/bin/python scripts/smoke_monitoring.py
.venv/bin/python scripts/demo_monitoring.py
.venv/bin/python scripts/check_drift.py --model risk
```
Rebuild baselines and restart after selecting new model versions. Logs are
bounded local files for one API worker; concurrent multi-process logging and
durable event delivery require a different backend. See `docs/MONITORING.md`.
Containerization and cloud deployment begin after lecture 98.'''),
    ])
    print("Built monitoring notebook (lectures 92–98).")


if __name__ == "__main__":
    main()
