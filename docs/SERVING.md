# FastAPI and Gradio through lecture 98

Notebook 10 preserves the explicit local snapshot exercise from lectures 78–91. Lecture 95 changes the application default to registry-backed serving; notebook 11 and [monitoring notes](MONITORING.md) document the current default and prediction audit/PSI additions. The local-specific descriptions below apply when `MODEL_SOURCE=local` is selected.

Notebook 10 recreates lectures 78–91. The application flow is Gradio form → HTTP POST → FastAPI router/Pydantic request → prediction service → fitted pipeline → typed JSON response → displayed prediction/probabilities. The server files are separated into `api/main.py`, `api/routers/`, `api/schemas/`, `api/services/`, and `ui/gradio_app.py`.

## Run locally

From the project directory, install `requirements.txt` and restore/build the DVC assets first. Then run two terminals:

```bash
MODEL_SOURCE=local .venv/bin/python -m uvicorn api.main:app --host 127.0.0.1 --port 8000
.venv/bin/python -m ui.gradio_app
```

Open http://127.0.0.1:7860 or Swagger at http://127.0.0.1:8000/docs. `GRADIO_SERVER_PORT` can select another UI port, and `FASTAPI_BASE_URL` configures the UI's backend address. Both services bind loopback; Gradio public sharing and analytics are disabled. MLflow is needed for the training/registry workflow, but serving these local snapshots does not require its server or database. [Gradio launch configuration](https://gradio.app/docs/gradio/blocks).

## API and model contracts

GET `/` describes the service. GET `/health` returns ready status when both models are available and HTTP 503/degraded otherwise. POST `/predict/risk` accepts the 14 course risk predictors. POST `/predict/claim` accepts the 18 claim predictors, including the observed risk score and billed amount. Swagger provides complete synthetic examples. Prediction routes use POST, correcting the initial GET/body mismatch in the source lessons.

Pydantic validates required inputs, finite nonnegative numeric quantities, age/month/weekday bounds, 0/1 flags, nonempty category strings, and the claim risk-label vocabulary. Missing, extra, invalid, and post-outcome fields are rejected with HTTP 422. Valid unseen category strings are permitted and handled by the saved encoder. `model_dump()` replaces the deprecated dictionary conversion. The API deliberately requires complete engineered feature rows; it does not join raw CSV tables or calculate patient history automatically.

At startup, `ModelStore` loads the two `*_model_complete_pipeline.joblib` files once. It verifies their SHA-256 against the DVC run receipts, or the earlier MLflow training receipts when DVC metadata is absent. It validates ordered features against the DVC contract or original schema and checks the model label vocabulary. A DVC-restored package containing the models/contract/receipts can serve with no registry database. Only the project's trusted local artifacts are loaded.

Requests reuse the loaded pipelines, align DataFrame columns to fitted order, and never call fit. A missing/unverified model produces HTTP 503 for its task rather than a dummy class. Model loading does not silently promote a model or fall back from a failed production selection. Restart the API to activate changed local files; cached snapshots intentionally do not reload halfway through a request.

The response contract includes `prediction`, `probabilities`, `confidence`, `model_name`, `model_version`, and `model_source`. `model_source` explicitly says `local_joblib`. The version field is a SHA-256 snapshot fingerprint, not a registry version or production claim. The claim model can be exercised as a local teaching artifact while it remains blocked from MLflow production promotion.

## Probability correction

The instructor predictor calls `predict()` again when constructing probabilities. That returns another string class label. Checking whether the result has `.tolist()` does not turn it into probability estimates.

This implementation calls `predict_proba()`, verifies numeric shape/range/finiteness/sum, and maps values to `classes_`. The confidence field is the probability assigned to the predicted class. It is not presented as a calibrated guarantee. Models without probability support can return a prediction with null probability/confidence fields; the UI handles that explicitly.

## UI and errors

The Gradio app has Visit risk and Claim outcome tabs, grouped patient/visit/history inputs, and claim-specific billing inputs. The result panel displays the outcome, labeled class probabilities, the predicted class probability, and a model snapshot ID. A short banner identifies the retrospective synthetic-data exercise.

Each form constructs the exact request schema and sends a server-side HTTP POST with connection/read timeouts. Both sides share the `PredictionResponse` contract. The UI reads `prediction` exactly, correcting the source's mismatched key and silent fallback. Connection failures, timeouts, HTTP validation/server failures, and malformed response bodies produce clear error messages. Raw payload debug prints and fake predictions are not used as substitutes for a working contract.

The API request/response tests compare outputs with the actual saved pipelines, validate class-probability alignment, reject invalid requests, exercise missing models, and prove requests do not reload model files. Tests also verify that DVC-restored models serve without MLflow state. UI tests check payloads, response shapes, and error paths.

The lecture-91 verification completed eleven notebooks and passed 64 regression tests. Both live browser forms matched the API outputs: the supplied risk example returned Medium (51.5% predicted-class probability), and the claim example returned Pending (40.1%). The DVC recovery check restored all ten tracked assets with matching hashes and clean status. These are demonstration results for the supplied example inputs, not measures of clinical accuracy.

`scripts/smoke_serving.py` exercises both real HTTP endpoints, Swagger, and an invalid-input response. `scripts/verify_gradio_browser.py` uses an optional isolated Playwright installation to click both live form buttons and compare displayed predictions/probabilities with the HTTP results. It writes screenshots and a receipt under `outputs/serving/`. Browser testing used a local headless browser because the in-app browser execution tool was unavailable.

## Scope and limitations

The models retain the earlier retrospective features and synthetic-label limitations. Final LOS and whole-dataset patient/insurer aggregates do not become legitimate arrival/submission-time predictors merely by exposing an endpoint. The observed risk-score claim input is not an evaluated chain of predicted risk feeding predicted claim outcome. No clinical or financial readiness is asserted.

Notebook 11 implements dedicated API audit and PSI monitoring through lecture 98. The existing MLflow training smoke audit remains separate. Docker and cloud deployment follow later. No Gradio public link, cloud credentials, or cloud hosting was configured.
