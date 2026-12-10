# Prediction logging and PSI through lecture 98

Lectures 92–98 add an API audit trail, canonical payload hashing, exact MLflow model identity, a training-derived feature baseline, and working PSI monitoring. Notebook `11_Prediction_Logging_and_Drift.ipynb` walks through each lecture with executed examples. The implementation preserves both numeric probabilities and the existing Gradio forms.

## Run locally

Restore the earlier DVC assets and retain/rebuild the local MLflow registry first. From the project directory:

```bash
.venv/bin/python scripts/setup_monitoring.py
.venv/bin/python -m uvicorn api.main:app --host 127.0.0.1 --port 8000
```

In a second terminal:

```bash
.venv/bin/python -m ui.gradio_app
.venv/bin/python scripts/smoke_monitoring.py
.venv/bin/python scripts/demo_monitoring.py
.venv/bin/python scripts/check_drift.py --model risk
```

Open [Swagger](http://127.0.0.1:8000/docs), [monitoring status](http://127.0.0.1:8000/monitoring/status), or [risk LOS PSI](http://127.0.0.1:8000/monitoring/psi?model=risk&feature=length_of_stay_hours). `check_drift.py` saves a local report; it does not contact a team or start training.

The API defaults to `MODEL_SOURCE=registry`: risk resolves `HealthcareRiskRFModel@production`, and claims resolve `HealthcareClaimRFModel@staging`. Each alias resolves once at startup; the loader then loads its immutable numeric version and validates fitted columns, class vocabulary, and a finished matching-task run. The response, audit, and telemetry identify the same cached version/run. The native sklearn flavor preserves `predict_proba()`. Restart after changing aliases; no request performs another registry lookup or silently falls back to local files. These aliases remain local course labels, and serving the claim staging version does not promote it.

For the previous offline DVC snapshot workflow, select it explicitly:

```bash
MODEL_SOURCE=local .venv/bin/python -m uvicorn api.main:app --host 127.0.0.1 --port 8000
```

Local files still require matching training-receipt hashes and schemas. `ModelStore(root)` retains local defaults for the earlier notebooks and DVC restore tests; the application chooses registry mode by default. Baseline setup writes entries for both modes, with separate source/version/run identities. A restored snapshot can use its matching saved baseline without MLflow. To rebuild only offline snapshot baselines, run `scripts/setup_monitoring.py --source local`; the output bundle then contains only that selected mode. Missing registry/model assets produce HTTP 503, while missing monitoring baselines leave predictions available and explicitly disable the PSI conclusion.

## Event flow and privacy boundary

```mermaid
flowchart LR
    A[Validated request] --> B[Cached immutable pipeline]
    B --> C[Prediction response with UUID and version]
    C --> D[Background task]
    D --> E[Audit JSONL: hash and prediction]
    D --> F[Feature JSONL: numeric bin IDs]
    G[Matching training-only baseline] --> F
    F --> H[GET monitoring/psi]
    G --> H
    H --> I[Review data and labels]
    I --> J[Evaluate a retraining candidate]
    J --> K[Existing promotion gate and reviewed rollout]
```

`monitoring/logger.py` owns two independent, bounded rotating JSONL streams:

| Stream | Path | Content |
|---|---|---|
| API audit | `logs/audit.jsonl` | UTC timestamp, prediction UUID, task, model identity/alias/run, canonical input SHA-256, prediction, predicted-class probability |
| Feature telemetry | `logs/features.jsonl` | Same event/model identity, baseline ID, allowlisted numeric feature bin IDs |
| Earlier training audit | `logs/predictions.log` | Existing lecture-66 training/inference smoke audit; not consumed by API PSI |

The response contains `prediction_id`, `model_source`, and `model_alias` alongside the previous response fields. Hashing occurs over Pydantic-normalized values using sorted canonical JSON, so key order does not change the fingerprint. For example, an integer supplied for a declared float field is normalized before hashing. Neither API stream stores raw request bodies, patient IDs, city, insurer, or raw numeric feature values. A hash cannot reconstruct feature distributions. Hashing is not encryption or guaranteed anonymity; bin combinations, outcomes, and stable fingerprints can still reveal information. Production access/retention requirements remain a separate design concern.

Each stream rotates at approximately 2 MB with three backups. Handlers are owned by the application, avoiding duplicate global handlers, and close at shutdown. This is a **single-worker local demonstration**; independent processes must not share these rotating files. Monitoring synchronizes reads with writes/rotation in that process. It reads backups oldest first and selects the last matching appended events, rather than claiming a time-based or random sample.

FastAPI `BackgroundTasks` runs after the response body is sent. Logging failures are caught and counted separately for audit and features at `/monitoring/status`; a successful prediction is preserved. A request UUID does not promise durable storage: a process crash can lose queued events, and audit/feature streams are not an atomic transaction. A durable queue/event store, delivery tracking, and multi-process aggregation are later production work. [FastAPI background task documentation](https://fastapi.tiangolo.com/tutorial/background-tasks/).

## Training baseline and PSI calculation

`scripts/setup_monitoring.py` writes `outputs/monitoring/feature_baseline.json`. It verifies the current dataset SHA-256 against each model's training record. For registry models it also checks the recorded schema hash, training row count, sort column, and split strategy. It reconstructs the same chronological split and fits edges **only on the training partition**, excluding the complete holdout period. The baseline records data/schema hashes, date ranges, counts, model source/version/run, fixed edges, and training bin counts. Its content hash becomes `baseline_id`. A changed version/run or changed baseline cannot silently reuse old feature events.

The baseline follows the existing retrospective training protocol; this does not remove the earlier whole-dataset feature leakage limitations. It prevents additional holdout leakage while constructing monitoring edges.

| Task | Numeric allowlist |
|---|---|
| Risk | `age`, `length_of_stay_hours` |
| Claim | `age`, `length_of_stay_hours`, `billed_amount` |

Quantile interior edges define fixed `[left, right)` bins using `searchsorted(..., side="right")`. Unbounded outer bins retain finite outliers instead of dropping values outside the training range. A final missing bin participates in both distributions. Repeated quantiles are deduplicated. Constant features use an interval of ±max(abs(value) × 1e-6, 1e-6), allowing downward and upward shifts to leave the training bin. Entirely missing features cannot define numeric edges and are rejected during baseline fitting.

For expected fractions E and observed fractions A:

`PSI = sum((A - E) * ln(A / E))`

The implementation validates equal-length, finite, normalized, nonnegative distributions. Zero fractions are clipped to epsilon 1e-6 and **both distributions are renormalized** before evaluation. This explicit smoothing convention differs slightly from the instructor's direct clamp and matters when bins have zero counts. Scores are returned at full precision; rounding is only for display.

| Course threshold | Status | Suggested action |
|---|---|---|
| PSI < 0.1 | `stable` | Continue monitoring |
| 0.1 ≤ PSI < 0.2 | `moderate_drift` | Review quality and monitor the trend |
| PSI ≥ 0.2 | `significant_drift` | Review data/labels and evaluate a training candidate |

These are course heuristics, not universal significance thresholds. PSI measures univariate input-distribution change. It does not establish concept drift, accuracy deterioration, causality, or the need to promote another model.

## Endpoint behavior

`GET /monitoring/psi` accepts `model=risk|claim`, an allowlisted `feature`, `min_records` (default 10), and `window_size` (default 1000). Require `10 <= min_records <= window_size <= 10000`; invalid parameters return HTTP 422. `GET /monitoring/status` shows loaded versions, baseline availability, in-process write counters/failures, and missing-baseline counts. `/health` continues to report model availability separately.

PSI matches task, model name/source/version, run ID, and baseline ID. It excludes and counts malformed JSON, duplicate UUIDs, wrong identities, and invalid bins. Hash-only historical records cannot supply observations. The response includes counts, fractions, edges, missing-bin index, observed window boundaries, smoothing, thresholds, and a review action. Empty/short windows return `insufficient_data` with `psi: null`; missing/stale baselines return `baseline_unavailable`. Neither is mislabeled as stable.

Ten records demonstrate the mechanism; operational windows need representative sampling and threshold calibration. Fixed numeric bins cannot detect all within-bin, categorical, joint-distribution, or label/accuracy changes. Outcome-based evaluation requires reliable delayed labels.

## Verification and saved evidence

`scripts/demo_monitoring.py` sends real predictions through a TestClient using the actual selected registry pipeline, with isolated temporary logs. It monitors LOS only: 100 training-quantile midpoints produce stable PSI about 0.000009; twenty deliberately extreme LOS values produce significant PSI about 12.433347. Other fields use a fixed synthetic example, so this is not evidence that every input feature is stable. It writes `demo_results.json` and `psi_comparison.png` under `outputs/monitoring/` and never mixes demonstration events into the running API's logs.

`scripts/smoke_monitoring.py` sends ten synthetic requests per task to the real loopback HTTP service, verifies all twenty UUID/hash/version audit joins, and queries both PSI endpoints. These repeated example requests intentionally create concentrated distributions, so a drift flag describes the test traffic, not a hospital population. The receipt is `outputs/monitoring/http_smoke_test.json`.

Tests cover fixed bins, missing/outlying/constant values, formula and threshold boundaries, invalid distributions, model/baseline isolation, bounded windows, rotation, duplicate/corrupt events, background scheduling, failed writes, exact registry versions, real pipeline predictions, and training-only baseline reconstruction. The verified build passed **89 tests**, with one third-party MLflow/SQLAlchemy deprecation warning. All **12 notebooks** retain executed code without error outputs; the updated serving notebook and new monitoring notebook were executed for this extension. Both live Gradio browser forms matched the registry-backed API. DVC status is clean. `outputs/monitoring/verification.json` records this validation. The new notebook and the earlier notebooks are included in the execution-integrity checks.

## Feedback loop and scope

A significant result produces a local investigation recommendation. Data quality, upstream changes, population shifts, and label reliability should be reviewed before preparing a fresh dataset. Then use the existing DVC/MLflow evaluation workflow, compare holdout and subgroup results, and apply the existing promotion gate before any reviewed rollout. Drift does not automatically run `dvc repro`, move aliases, or contact anyone.

The source is branch `10-monitoring`, pinned at `ff5177e3ed8508c8b86d6b28e1d85f08004f0f08`, preserved under `reference/instructor/monitoring/`. Its hardcoded early version labels, separate stage/model lookups, arbitrary expected proportions, and hash-only/raw-input mismatch are replaced by exact version binding, trained baselines, and separate fixed-bin telemetry. Docker and AWS/Kubernetes are beyond lecture 98.
