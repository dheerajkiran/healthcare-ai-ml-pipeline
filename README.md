# Healthcare AI & MLOps pipeline

The supplied healthcare AI and MLOps course is implemented through **lecture 123 — Conclusion**, with execution completed **locally**. It includes SQL/EDA, risk/claim modeling, MLflow, DVC, FastAPI/Gradio, audit/PSI monitoring, Docker Compose, CI/CD workflows, cloud infrastructure configuration, and a verified local Kubernetes deployment. AWS provisioning remains deferred. The project is published privately on GitHub with separate course-phase commits.

Open the running [Docker UI](http://127.0.0.1:7860), [Docker API docs](http://127.0.0.1:8000/docs), [local Kubernetes UI](http://127.0.0.1:7861), or [local Kubernetes API docs](http://127.0.0.1:8001/docs). Kubernetes access uses the running loopback service forwards. See [final deployment guide](docs/DEPLOYMENT.md) for reproduction and scope.

The two scenarios have separate databases and output directories. Rerunning corrected data will not overwrite the original analysis. All source CSVs remain unchanged.

Verified locally: **116 tests**, **14 executed notebooks**, **25 fresh-environment CI checks**, clean DVC status, and both actual Docker/Kubernetes application paths. The final receipts are under `outputs/deployment/`.

## GitHub publication

The project is published privately at [https://github.com/dheerajkiran/healthcare-ai-ml-pipeline](https://github.com/dheerajkiran/healthcare-ai-ml-pipeline). The completed work is split into nine course-phase commits, followed by a publication documentation update. See [phase-by-phase commit links](docs/GIT_PHASES.md) or [the full commit history](https://github.com/dheerajkiran/healthcare-ai-ml-pipeline/commits/main/).

The local completion receipts describe the earlier local-only verification. This later GitHub publication enables the portable CI checks; AWS resources, DVC S3 transfers, ECR/EKS deployment, and cloud delivery remain deferred. [GitHub Actions](https://github.com/dheerajkiran/healthcare-ai-ml-pipeline/actions).

## Open the notebooks

The `.venv` environment is already installed in this workspace. From this folder:

```bash
.venv/bin/jupyter lab
```

Open `notebooks/00_Start_Here.ipynb`, then follow this order:

| Notebook | Content | Lectures |
|---|---|---|
| `00_Start_Here.ipynb` | Architecture, stack, relationships, scope | 1–11 |
| `01_SQL_Original.ipynb` | Original CSV ingestion, SQL analytics, audits, model table | 7–21 |
| `02_EDA_Original.ipynb` | Distributions, outliers, correlations, class weights, features | 22–32 |
| `03_SQL_Corrected.ipynb` | Rebuild SQL using the supplied corrected CSVs | 31, 33 |
| `04_EDA_Corrected.ipynb` | Rerun the same analysis and feature creation | 32–33 |
| `05_Comparison_and_Feature_Design.ipynb` | Measured comparisons and feature selection principles | 31, 33–34 |
| `06_Risk_Modeling.ipynb` | Feature selection, temporal split, preprocessing, LR/RF/XGBoost, forward-only tuning | 35–44 |
| `07_Claim_Modeling_and_Exports.ipynb` | Claim models by billing date, evaluation, both model exports, feature schema | 45–52 |
| `08_MLflow_Tracking_and_Pipeline.ipynb` | Tracking, registry aliases, gated promotion, inference audit, modular training | 53–67 |
| `09_DVC_Data_and_Pipelines.ipynb` | Data/model pointers, local remote, pipeline lockfile, isolated recovery | 68–77 |
| `10_FastAPI_and_Gradio.ipynb` | Typed POST routes, cached local models, probabilities, working UI forms | 78–91 |
| `11_Prediction_Logging_and_Drift.ipynb` | Structured audit, payload hashing, registry serving, fixed-bin PSI and feedback loop | 92–98 |
| `12_Docker_and_Image_Publishing.ipynb` | Separate images, Compose, verified offline model bundle, prepared ECR publishing | 99–107 |
| `13_CICD_Kubernetes_and_Final_Verification.ipynb` | CI tests, S3/OIDC configuration, local Kubernetes, immutable CD and endpoint checks | 108–123 |

Each notebook contains code, explanations, and saved results after verification. HTML copies are available in `outputs/notebook_html/`, including the overview and comparison, for reading without Jupyter.

For a fresh installation, use Python 3.12:

```bash
uv venv --python 3.12
source .venv/bin/activate
uv pip install -r requirements.txt
jupyter lab
```

`requirements.in` names the training/notebook packages; `requirements.txt` preserves their tested pins. `requirements/api.txt`, `gradio.txt`, and `ci.txt` provide smaller model-compatible serving/test environments. `requirements/cloud.txt` locks the DVC S3 tooling separately to avoid SDK conflicts with the training lock. On macOS, XGBoost requires OpenMP (`brew install libomp`) if unavailable.

In this cloud-managed workspace, `.venv` points to an identical locked environment under `/private/tmp/` to prevent package files from being unloaded during execution. If that temporary environment is removed, recreate a local virtual environment and reinstall `requirements.txt`; a non-cloud-synced location is preferable. The earlier workspace environment is preserved under `.runtime/`.

## Reproduce everything

Run from the project directory:

```bash
# Generate both scenarios, tables, reports, and PNG charts.
.venv/bin/python run.py

# Fit risk models and run 10-candidate, three-fold temporal RF tuning.
.venv/bin/python train_risk.py

# Compare claim models and export both course RF pipelines plus the feature schema.
.venv/bin/python train_claims.py

# Train new pipelines, log/register them, and apply local demo promotion gates.
.venv/bin/python -m src.training_pipeline --model both

# Reproduce the DVC schema/risk/claim stages (unchanged stages are skipped).
.venv/bin/python -m dvc repro

# Verify push/pull using an isolated checkout without deleting working assets.
.venv/bin/python scripts/verify_dvc.py

# Execute all fourteen notebooks and save HTML reading copies (also runs training).
.venv/bin/python scripts/execute_notebooks.py

# Validate source integrity and the important data/output contracts.
.venv/bin/python -m pytest -q
```

The execution script starts local Jupyter kernels, which require permission to bind local ports in restricted environments. It does not call an external service. `run.py` works without Jupyter kernels and uses a noninteractive plotting backend.

To continue directly from the existing lecture-34 outputs, run `train_risk.py`, or execute only the new notebook:

```bash
.venv/bin/python scripts/execute_notebooks.py --notebook 06_Risk_Modeling.ipynb
```

Risk results are separated into `outputs/risk/lecture/` (the instructor's 14 retrospective predictors) and `outputs/risk/arrival/` (12 predictors with earlier-visit counts and no final LOS). Each folder includes a model comparison, full classification reports, labeled confusion matrices, test predictions, split membership, metadata, and a chart. The arrival folder also contains all tuning scores and temporal fold boundaries. Tuning uses only training data, with 30 CV fits plus one refit. `--jobs` controls concurrency; `--tuning-iterations` can reduce work for exploratory runs, but the saved verified run uses 10 candidates.

Read the measured [risk-model results](docs/RISK_RESULTS.md) and [modeling assumptions](docs/RISK_MODELING.md).

To continue from lecture 44, open notebook 07 or run:

```bash
.venv/bin/python train_claims.py
# Or execute just the new notebook and save its HTML copy:
.venv/bin/python scripts/execute_notebooks.py --notebook 07_Claim_Modeling_and_Exports.ipynb
```

Claim results are in `outputs/claims/lecture/` (18 course predictors) and `outputs/claims/submission/` (14 conservative predictors). Both compare Logistic Regression, Random Forest, XGBoost, and a training-derived majority baseline using the same billing-date holdout. Reports include rejection recall and actual-Rejected/predicted-Paid errors. See [claim results](docs/CLAIM_RESULTS.md) and [claim/model-export notes](docs/CLAIM_MODELING.md).

Lecture 52 writes `models/risk_model.joblib`, `models/claim_model.joblib`, and `outputs/feature_schema.json`. These are the instructor's **Random Forest course models**, with 14 and 18 input columns respectively, regardless of which estimator has the highest score. Each pipeline contains its fitted preprocessing and predicts string labels. `outputs/model_artifacts.json` records SHA-256 hashes and full-holdout round-trip checks. The exports accept already engineered features, not the raw relational tables, and retain the course's documented retrospective-feature limitations.

## Continue with MLflow, lectures 53–67

From the existing lecture-52 outputs:

```bash
# Install the updated pinned environment.
uv pip install --python .venv/bin/python -r requirements.txt

# Log the saved models, exercise registry inference, and train new pipelines.
.venv/bin/python scripts/execute_notebooks.py --notebook 08_MLflow_Tracking_and_Pipeline.ipynb

# Or run the modular lecture-67 workflow without Jupyter.
.venv/bin/python -m src.training_pipeline --model both

# Inspect runs and registered models in the local UI (keep this terminal open).
.venv/bin/python scripts/serve_mlflow.py
```

Open [MLflow UI](http://127.0.0.1:5000). The UI and Python workflow use the same project-root SQLite `mlflow.db` and local `mlartifacts/` directory. Training works without the HTTP server; `--tracking-uri http://127.0.0.1:5000` explicitly selects it when desired. `--staging-only` registers a candidate while preserving the selected production version.

The instructor's deprecated stage APIs are implemented with `staging`/`production` aliases. Both course gates require accuracy ≥ 0.55 **and** target recall ≥ 0.70 (High for risk, Rejected for claims). Risk passes; claims fail and leave any prior production selection intact. These aliases are **local teaching selections**, not deployment or clinical/financial approval. Full-holdout registry reloads are checked before the workflow requests promotion. Prediction logs record each exact payload's hash and resolved immutable version.

Lecture 67 saves `models/{risk,claim}_model_complete_pipeline.joblib` and `outputs/mlflow/pipeline_feature_schema.json`, preserving the lecture-52 exports/schema. Its claim RF has 200 trees/depth 8, while the saved lecture-51 claim RF has 250/depth 14. Runs log actual fitted parameters, dependencies, signatures, class reports, split membership, data/schema/code hashes, and source code. Reruns add registry history. See [MLflow results](docs/MLFLOW_RESULTS.md) and [implementation notes](docs/MLFLOW.md).

## Continue with DVC, FastAPI, and Gradio, lectures 68–91

The local Git/DVC setup is already initialized. `scripts/setup_dvc.py` records the dataset and lecture-52 models, creates a sibling `healthcare-dvc-storage/` remote, and preserves the lecture's directory-snapshot example. The final pipeline gives each output one owner: a shared schema stage, a risk stage, and a claim stage. `dvc.lock` records the hashes. No Git commit, GitHub push, S3 bucket, or cloud credentials were created.

```bash
# From the project root, after installing the updated requirements:
.venv/bin/python -m dvc repro
.venv/bin/python -m dvc status
.venv/bin/python scripts/verify_dvc.py

# Terminal 1: reproduce the lecture-86 local snapshot exercise.
MODEL_SOURCE=local .venv/bin/python -m uvicorn api.main:app --host 127.0.0.1 --port 8000

# Terminal 2: local UI; public Gradio sharing is disabled.
.venv/bin/python -m ui.gradio_app
```

Open [Gradio](http://127.0.0.1:7860) or [API documentation](http://127.0.0.1:8000/docs). Both risk and claim forms send validated HTTP POST requests. The API loads the two saved complete pipelines once at startup, checks their hashes/contracts, aligns the engineered columns, and returns a prediction, labeled numeric probabilities, the predicted class probability, and a snapshot ID. Probabilities come from `predict_proba`, correcting the instructor example's second `predict()` call. Missing models return 503; invalid requests return 422. Restart the API after changing model files.

This explicit mode uses **local Joblib snapshots**, matching lecture 86. It can run without an MLflow server or database using the DVC-restored contract/receipts. Lecture 95 changes the application's default to registry-backed serving; see the monitoring section below. The claim model remains an educational demo and is not promoted to the registry's production alias. Local snapshot IDs are content fingerprints. The UI reports connection, timeout, validation, and response-contract errors clearly.

Read [DVC notes](docs/DVC.md) and [serving notes](docs/SERVING.md). Real HTTP results, headless-browser receipts, and screenshots are under `outputs/serving/`; DVC recovery evidence is under `outputs/dvc/`. The cached stage outputs do not replay MLflow registration/promotion when restored. Source feature leakage and model-quality limitations from earlier lectures still apply.

## Continue with prediction logging and drift, lectures 92–98

The API now defaults to immutable MLflow versions resolved from the risk `production` and claim `staging` aliases. `MODEL_SOURCE=local` explicitly selects the verified DVC snapshots used by notebook 10. Each successful prediction schedules a canonical-hash audit event and a separate feature-bin event; raw request bodies are not logged. Training-derived baselines bind PSI to the exact model version/run and data contract.

```bash
.venv/bin/python scripts/setup_monitoring.py
.venv/bin/python -m uvicorn api.main:app --host 127.0.0.1 --port 8000
# In another terminal:
.venv/bin/python scripts/smoke_monitoring.py
.venv/bin/python scripts/demo_monitoring.py
.venv/bin/python scripts/check_drift.py --model risk
.venv/bin/python scripts/execute_notebooks.py --notebook 11_Prediction_Logging_and_Drift.ipynb
```

GET `/monitoring/psi` compares matching-version numeric feature bins with their training distribution. Empty/undersized windows and missing baselines are explicit states. A significant result recommends review; it does not start retraining or move model aliases. The saved isolated demonstration shows stable and deliberately shifted LOS populations. See [monitoring implementation](docs/MONITORING.md) and `outputs/monitoring/` for receipts and the comparison plot. Rebuild baselines and restart after choosing new versions. Logging uses bounded single-worker local files and best-effort background delivery.

## Finish locally with Docker and Kubernetes, lectures 99–123

```bash
.venv/bin/python scripts/build_release.py
bash scripts/local_deploy.sh compose
bash scripts/local_deploy.sh kubernetes
```

The final walkthroughs are notebooks 12/13. Both deployments are checked against native model probabilities, both real Gradio callbacks, validation, and PSI. The local Kubernetes base uses private Services and explicit loopback forwarding. CI/CD definitions, scoped S3/ECR/OIDC resources, EKS configuration, exact tested-commit/digest delivery, and public-Service verification are prepared for future cloud use. The saved receipts document local execution. Current hosted CI status is available in GitHub Actions; no cloud deployment is claimed. See [deployment guide](docs/DEPLOYMENT.md) and `outputs/deployment/`.

## Project contents

```text
data/                         Original instructor CSVs
  Corrected-Data/             Instructor's corrected CSVs
notebooks/                    Fourteen recreated, annotated notebooks
src/course.py                 Shared SQL, audit, EDA, demo, and feature functions
src/risk.py                   Risk models, temporal features/splits, metrics, tuning
src/claims.py                 Billing-date claim models and evaluation
src/artifacts.py              Verified fitted pipeline and schema exports
src/config.py                 Lecture-67 risk/claim configuration and course gates
src/train.py                  Independent preprocessing + RF construction
src/evaluate.py               Metrics and fail-closed promotion eligibility
src/utils.py                  Data/schema loading, canonical hashing, audit helpers
src/tracking.py               MLflow runs, registry lifecycle, versioned inference
src/training_pipeline.py      Modular lecture-67 CLI/orchestrator
api/main.py                   FastAPI application, health, routers, lifecycle
api/schemas/                  Typed 14/18-feature requests and shared response
api/services/                 Verified startup loading and prediction/probability logic
ui/gradio_app.py              Risk/claim forms consuming FastAPI over HTTP
Dockerfile.*; compose.yaml     Verified API/UI images and local orchestration
k8s/                          Private local base and prepared AWS overlay
deploy/                       Private S3/ECR/OIDC resources and EKS configuration
.github/workflows/            Portable CI and explicitly enabled future CD
outputs/deployment/           Release hashes, real local deployment tests, final receipts
monitoring/                   Audit, training bins, bounded telemetry, PSI
outputs/monitoring/           Versioned baselines, API/demo receipts, PSI chart
dvc.yaml; dvc.lock            Disjoint stages and recorded content hashes
.dvc/                         DVC configuration/cache (runtime cache ignored)
train_risk.py                 Reproduce lectures 35–44 without Jupyter
train_claims.py               Reproduce lectures 45–52 without Jupyter
models/                       Fitted course risk and claim Random Forest pipelines
sql/                          Thirteen extracted instructor SQL queries
db/original/hospital.db        Regenerated original-data SQLite database
db/corrected/hospital.db       Regenerated corrected-data SQLite database
outputs/original/             Original tables, audit, metrics, and plots
outputs/corrected/            Corrected tables, audit, metrics, and plots
outputs/comparison/           Side-by-side measured results
outputs/risk/                 Retrospective course and arrival model comparisons
outputs/claims/               Retrospective course and submission model comparisons
outputs/feature_schema.json   Ordered predictors, targets, splits, types, limitations
outputs/model_artifacts.json  Artifact hashes and serialization verification
outputs/mlflow/               Run/lifecycle receipts, summary, pipeline contract
outputs/dvc/                  DVC feature contract, task metrics/receipts, recovery proof
outputs/serving/              HTTP/browser verification and UI screenshots
mlflow.db                     Local run/registry metadata (ignored by Git)
mlartifacts/                  Logged models/reports/code/contracts (ignored by Git)
logs/predictions.log          Earlier training/inference smoke audit (ignored)
logs/audit.jsonl              API prediction UUID, version, hash, result (ignored)
logs/features.jsonl           Matching baseline and numeric feature bins (ignored)
outputs/notebook_html/        Executed notebooks exported to HTML
reference/instructor/         Unmodified instructor notebooks, README, requirements
reference/transcripts/        Lectures 01–123 extracted from the supplied ZIP
reference/source_manifest.json  Provenance and SHA-256 checksums
docs/LECTURE_MAP.md            Coverage of every lecture
docs/IMPLEMENTATION_NOTES.md   Differences, assumptions, and limitations
docs/images/                  Sixteen supplied diagrams relevant to this scope
tests/                        Integrity, date parsing, and output regression checks
```

For each scenario, `model_table.csv` has **25,000 rows × 20 columns**. `model_table_engineered.csv` has **25,000 rows × 30 columns**: the original 20, three diagnostic helpers, and seven features. `data_quality.json` records actual business-rule violations; they are reported rather than silently repaired. SQL results and EDA tables are saved as CSV, full classification reports as JSON, and charts as PNG.

## Interpreting the results

The logistic regression in lecture 30 uses only length of stay and chronic flag, then predicts on its training data. Those metrics remain labeled **in-sample demonstrations**. Notebook 06 evaluates visit-risk models on a later held-out period and includes a training-derived majority-class baseline.

The supplied corrected dataset changes the underlying records as well as labels. This is not a controlled label-only experiment. Its exact clinical-rule generator is not present in the referenced branch, so this project uses the provided corrected CSVs directly.

The lecture's 14 risk predictors include final length of stay and whole-dataset patient aggregates. Their retrospective scores do not demonstrate prediction performance at arrival. The separate arrival comparison drops final/average LOS, counts strictly earlier visits (excluding same-day visits), and uses a signed registration duration. Both temporal holdout and CV keep dates strictly separated. Repeated patients can appear in both sets; this evaluates future visits within the same population. Scores on synthetic data do not establish clinical readiness. See [risk modeling notes](docs/RISK_MODELING.md).

## Sources

The code and CSV references come from Rahul Sahay's [healthcare-ai-ml-pipeline, branch 3-eda-layer](https://github.com/rahulsahay19/healthcare-ai-ml-pipeline/tree/3-eda-layer), commit `62d86dbe2b8849fcfd22a7a032f4674252f229eb`. Lecture text and diagrams come from the materials supplied in the parent directory. Instructor originals retain their original content and attribution; see `reference/ATTRIBUTION.md`.

The modeling reference is [branch 4-modeling-layer](https://github.com/rahulsahay19/healthcare-ai-ml-pipeline/tree/e217ec5b7cdc1cd0fab4967d5addd4f97157453c), commit `e217ec5b7cdc1cd0fab4967d5addd4f97157453c`. Its original notebook is preserved separately with a SHA-256 checksum.

The claim/export reference is [branch 5-claims-modeling-layer](https://github.com/rahulsahay19/healthcare-ai-ml-pipeline/tree/c550a89a48c91fb6833f1508dc412be5028fc8ed), commit `c550a89a48c91fb6833f1508dc412be5028fc8ed`. Its notebook and feature schema are preserved under `reference/instructor/claims/` with checksums.

MLflow references are preserved under `reference/instructor/mlflow/`: the notebook from [6-ml-flow](https://github.com/rahulsahay19/healthcare-ai-ml-pipeline/tree/6eddd50312d184e58200362541c60565e3369fea), and the five modular source files from [7-prod-version-mlflow](https://github.com/rahulsahay19/healthcare-ai-ml-pipeline/tree/2e480205d40e9d91adc7223ffbc5bb3edd282f59). Exact commits and checksums are recorded in the source manifest.

DVC and serving references are preserved under `reference/instructor/dvc/` and `reference/instructor/serving/`, from [8-dvc](https://github.com/rahulsahay19/healthcare-ai-ml-pipeline/tree/f43c5d45474e290891a360b2ddbf001f08389280) and [9-fast-api](https://github.com/rahulsahay19/healthcare-ai-ml-pipeline/tree/4aa22070c2ea50cb9fe207e75a38fe7c3d4db0b6). The original request/probability/UI response bugs are documented beside their corrections.


Monitoring source is preserved from [10-monitoring](https://github.com/rahulsahay19/healthcare-ai-ml-pipeline/tree/ff5177e3ed8508c8b86d6b28e1d85f08004f0f08), with pinned commit and checksums in the manifest.

The final Docker/delivery references are preserved from `11-docker` and `12-github-actions`, at the exact commits recorded in `reference/source_manifest.json`. All 123 transcripts are retained.
