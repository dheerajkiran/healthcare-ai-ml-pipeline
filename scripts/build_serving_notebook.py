"""Build the typed API and Gradio walkthrough, lectures 78–91."""
from build_notebooks import bootstrap, code, md, write


def main():
    write("10_FastAPI_and_Gradio.ipynb", [
        md('''# FastAPI prediction service and Gradio interface — lectures 78–91
Continue after notebook **09**. The path is user form → HTTP POST → typed
request → prediction service → fitted local pipeline → labeled JSON result.
These are local demonstrations using the existing retrospective course models.
Serving a claim model for this exercise does not promote it in MLflow.'''), bootstrap(),
        md('''## 78–81 · Application entry point and task routers
`api/main.py` creates the FastAPI app and registers risk/claim routers.
GET `/` and `/health` provide status; POST `/predict/risk` and `/predict/claim`
accept prediction bodies. Swagger documentation is at `/docs`.
Prediction routes use POST, correcting the early GET/body mismatch in the lesson.'''),
        code('''import json
import pandas as pd
from fastapi.testclient import TestClient
from api.main import create_app
from api.services.model_loader import ModelStore
from api.schemas.risk_schema import RISK_EXAMPLE, RiskPredictionRequest
from api.schemas.claim_schema import CLAIM_EXAMPLE, ClaimPredictionRequest
from monitoring.logger import PredictionLogger

store = ModelStore(ROOT)
store.load_all()
app = create_app(store, PredictionLogger(ROOT, log_dir=ROOT / ".runtime/notebook10-logs"))
print("OpenAPI paths:", list(app.openapi()["paths"]))
with TestClient(app) as client:
    print("Health:", client.get("/health").json())
assert not store.errors'''),
        md('''## 82–84 · Request schemas and validation
Pydantic models define the 14 risk and 18 claim inputs, numeric bounds, finite
values, nonempty categories, and the claim risk-label vocabulary.
Unexpected, missing, and post-outcome columns are rejected with HTTP 422.
Unknown valid category strings can still pass to the encoder's unknown-safe
behavior. The service expects complete engineered feature rows, not raw CSVs.
`model_dump()` provides a current Pydantic dictionary conversion.'''),
        code('''print("Risk fields:", list(RiskPredictionRequest.model_fields))
print("Claim fields:", list(ClaimPredictionRequest.model_fields))
for task, cls in [("risk", RiskPredictionRequest), ("claim", ClaimPredictionRequest)]:
    assert set(cls.model_fields) == set(store.get(task).features)
with TestClient(app) as client:
    invalid = client.post("/predict/risk", json={**RISK_EXAMPLE, "visit_month": 13})
    print("Invalid month status:", invalid.status_code)
    assert invalid.status_code == 422
    assert client.get("/predict/risk").status_code == 405'''),
        md('''## 85–86 · Service separation and cached model loading
Routers validate input; the prediction service constructs a one-row DataFrame
in fitted feature order; the loader owns model files. Both complete pipelines
load once at startup, with their training-receipt hashes and schema checked.
Requests do not fit or reload models. Missing models return HTTP 503 and a
degraded health status instead of a fabricated prediction.

Model source is explicit: local Joblib pipeline snapshots from lecture 67,
as in lecture 86. A snapshot ID is a file-hash identifier, not a registry
promotion claim. Restart the API to activate changed local files.'''),
        code('''display(pd.DataFrame([{"task": task, "model": item.name, "snapshot": item.version,
                       "feature_count": len(item.features)} for task, item in store.models.items()]))'''),
        md('''## 87 · Real predictions and labeled probabilities
Call `predict()` for the class and **`predict_proba()`** for numeric probability
estimates. The instructor example calls `predict()` again for probabilities,
which returns a string label; checking for `.tolist()` does not fix that error.
The response maps probabilities to `classes_`, includes the predicted class's
probability, and identifies the local model snapshot. These probabilities
are not claimed to be calibrated confidence guarantees.'''),
        code('''responses = {}
with TestClient(app) as client:
    for task, payload in [("risk", RISK_EXAMPLE), ("claim", CLAIM_EXAMPLE)]:
        response = client.post(f"/predict/{task}", json=payload)
        assert response.status_code == 200
        responses[task] = response.json()
        assert abs(sum(responses[task]["probabilities"].values()) - 1.) < 1e-6
display(pd.DataFrame(responses).T)
display(pd.DataFrame({task: result["probabilities"] for task, result in responses.items()}))'''),
        md('''## 88–90 · Gradio forms consume the API
Run the API and UI in separate terminals from the project directory:

```bash
MODEL_SOURCE=local .venv/bin/python -m uvicorn api.main:app --host 127.0.0.1 --port 8000
.venv/bin/python -m ui.gradio_app
```

Open http://127.0.0.1:7860. Each tab groups patient, visit, and history inputs;
claim inputs add billing details. Gradio sends server-side HTTP POST requests
to FastAPI, then displays the predicted outcome, class probabilities, and
snapshot identifier. No public Gradio sharing link is created. The API/UI
can serve these local files while the MLflow UI is stopped.'''),
        code('''from ui.gradio_app import build_demo, RISK_FIELDS, CLAIM_FIELDS
demo = build_demo()
print("Built form fields:", len(RISK_FIELDS), "risk /", len(CLAIM_FIELDS), "claim")
assert len(RISK_FIELDS) == 14 and len(CLAIM_FIELDS) == 18
print("API docs: http://127.0.0.1:8000/docs")
print("Gradio: http://127.0.0.1:7860")'''),
        md('''## 91 · Keep the UI/API response contract consistent
Both sides use the exact `prediction` key, numeric `probabilities` mapping,
and optional `confidence`. Malformed responses produce a clear error rather
than a silent “No prediction returned” fallback. Connection failures,
timeouts, validation failures, and server errors have separate useful messages.
Tests exercise both tasks and these failure paths.

The live HTTP and headless-browser results below are saved separately from
the in-process notebook checks. Browser evidence uses synthetic form values.'''),
        code('''report = ROOT / "outputs/serving/smoke_test.json"
if report.exists():
    display(pd.DataFrame(json.loads(report.read_text())["predictions"]).T)
browser_report = ROOT / "outputs/serving/browser_test.json"
if browser_report.exists():
    print(browser_report.read_text())
for name in ["gradio-risk.png", "gradio-claim.png"]:
    path = ROOT / "outputs/serving" / name
    if path.exists():
        display(Image(filename=str(path), width=900))'''),
        md('''## Completed through lecture 91
DVC pipeline/remote recovery and the typed API/UI path are implemented and
verified separately. The earlier model/registry contracts remain available.
The source features and claim model retain their documented limitations.
Notebook 11 adds API prediction logging, registry-backed serving, and drift
monitoring in lectures 92–98. Container deployment follows later.'''),
    ])
    print("Built serving notebook (lectures 78–91).")


if __name__ == "__main__":
    main()
