# MLflow implementation through lecture 67

Notebook `08_MLflow_Tracking_and_Pipeline.ipynb` reproduces lectures 53–67. The saved-model tracking experiment is `healthcare-risk-classification`; the modular training experiment is `healthcare-classification`, preserving the course names. Registry names are normalized to `HealthcareRiskRFModel` and `HealthcareClaimRFModel`, matching lecture 67 (the earlier instructor notebook uses `HealthRiskRFModel`).

## Storage and UI

Use the pinned environment in `requirements.txt`. The verified installation is MLflow 3.18.1. Every entry point explicitly points tracking and registry at an absolute project-root SQLite URI by default. Launching from a notebook directory does not create another database there. The workflow does not select an ambient remote tracking endpoint. An explicit `--tracking-uri` can use a local HTTP server instead.

`mlflow.db` stores runs, experiments, metrics, parameters, model versions, tags, and aliases. `mlartifacts/` stores model binaries, dependency manifests, code, feature contracts, examples, evaluation reports, and split membership. Run IDs/version numbers are generated and increase across reruns. SQLite, artifact storage, legacy `mlruns/`, and prediction logs are ignored by Git. The course CSV/source manifests and run receipts remain reviewable separately. MLflow telemetry is disabled for these local workflows.

Start `.venv/bin/python scripts/serve_mlflow.py`, then open http://127.0.0.1:5000. The server binds loopback only and shares the same database as direct SQLite clients. `--port 5001` selects another port. Training does not require this server. With the server running, `.venv/bin/python -m src.training_pipeline --model risk --tracking-uri http://127.0.0.1:5000 --staging-only` uses HTTP without changing the production demo alias. The artifact paths are local filesystem URIs, appropriate for this single-machine course setup, not a remote multi-host artifact service. [MLflow tracking server documentation](https://mlflow.org/docs/latest/tracking/server/).

## Tracking the lecture-52 exports

Lectures 57–61 load the saved Joblib pipelines, corrected enriched table, and feature schema. Their hashes are checked against the lecture-52 artifact manifest; a changed source table is rejected for saved-model evaluation. No fit call occurs in `log_saved_model`. The original visit-date risk split and billing-date claim split are recreated, with complete cutoff days kept in testing.

The logged parameters come from the actual fitted classifier. This matters because the saved claim model has 250 trees/depth 14, while lecture 67 trains a different 200-tree/depth-8 claim model. Each run logs accuracy, weighted F1, macro F1, task recall (High/Rejected), train accuracy, and majority-baseline accuracy. Artifacts contain full class reports and confusion matrices, split membership, ordered feature contracts, actual date ranges/row counts, source/schema/code hashes, copied Python source, and the complete dependency lockfile.

Each MLflow model contains the complete fitted sklearn pipeline, an input/output signature, an input example, and explicit versioned runtime requirements. Numeric signature inputs are doubles to support missing numeric values without integer-schema ambiguity. Native sklearn loading and generic PyFunc inference are both checked. MLflow 3 model URIs are obtained from `log_model` rather than assumed to be a particular artifact path.

Cloudpickle serialization is selected explicitly to preserve the instructor's sklearn model persistence behavior for pipelines trained or checksum-verified locally. MLflow 3.18 defaults to Skops, whose type allowlist rejects these Random Forest tree/dtype objects without extra trust configuration. These examples load only the project's own trusted local models, and registered reload predictions are compared against the originals. Warnings remain visible. Explicit pip requirements are pinned; uv environments have no pip distribution by default, so MLflow can warn that its generated auxiliary Conda YAML contains an unversioned pip installer. The model's supplied pip requirements and copied project lockfile remain versioned.

## Registry and guarded promotion

Current MLflow deprecates fixed model stages. This implementation uses named `staging` and `production` aliases. Their names are user-defined labels, not a new fixed set of stages. Each registration creates an immutable numeric version and sets the candidate staging alias. Reassigning production retains prior versions for inspection or a deliberate rollback; it does not delete history or automatically archive versions. [MLflow model-registry workflows and stage migration](https://mlflow.org/docs/latest/ml/model-registry/workflow/).

The course gate requires accuracy ≥ 0.55 AND task recall ≥ 0.70. Missing, NaN, infinite, or out-of-range values fail closed. Promotion reads persisted metrics from a finished MLflow run and verifies that the exact candidate version references that run and task. A failing candidate or `--staging-only` request cannot change production. The pipeline checks all held-out predictions after local serialization and registry loading before requesting promotion.

This corrects the instructor notebook's unconditional promotion cell following its separate eligibility printout. A rejected claim model stays staged and does not trigger a production inference call, even if an older claim production alias exists. Lifecycle receipts record before/after production versions, eligibility, whether promotion was applied, and registry/local round-trip checks. Tests exercise an existing production pointer to establish that failing and staging-only candidates leave it intact.

The configured thresholds are educational checks. They are not clinical acceptance criteria, financial validation, independent approval, or a deployment authorization system. Both pipelines retain the retrospective course features and their leakage limits. Reusing the earlier holdout for model comparisons and promotion remains exploratory; a real selection process needs a separate evaluation design. No service is deployed by setting a local registry alias.

## Versioned inference and audit

Inference resolves an alias once, loads the selected numeric version, predicts the supplied feature rows, and records that same version/run ID. This avoids a version mismatch if an alias changes between loading and auditing. The audit writes one JSON line per predicted row under project-root `logs/predictions.log`: timezone-aware UTC timestamp, registered model name, immutable model version, run ID, canonical input SHA-256, and prediction.

The input hash is computed from the exact row sent to prediction. Notebook 08 fixes the instructor's lecture-66 example that predicts one batch but hashes a different custom payload. Hashes use sorted keys and consistent JSON handling of NumPy scalars/nulls. Raw payloads are omitted from the prediction log; MLflow's explicit input examples still contain a few rows of the supplied synthetic teaching data. Hashing supports traceability and is not encryption or guaranteed anonymization.

## Modular lecture-67 pipeline

The course's five responsibilities are maintained: `config.py` defines features, types, RF settings, model names, and thresholds; `train.py` builds independent preprocessing/classifier pipelines; `evaluate.py` computes metrics and eligibility; `utils.py` handles portable paths, validated loading, canonical hashes, and audit; `training_pipeline.py` orchestrates the workflow. Shared MLflow lifecycle code lives in `tracking.py`. Imports do not create experiments or runs.

Run `.venv/bin/python -m src.training_pipeline --model risk`, `--model claim`, or `--model both` from the project directory. The source lecture-67 RF uses 200 trees, depth 8, split minimum 20, leaf minimum 10, balanced subsampling, and seed 42 for both tasks. The claim numeric column order also follows its lecture-67 config. CPU concurrency is set to one for repeatability and to avoid oversubscription. Imputers/one-hot vocabularies are fitted only on training rows.

Save `models/risk_model_complete_pipeline.joblib` and `models/claim_model_complete_pipeline.joblib`. Save the complete configuration/feature contract to `outputs/mlflow/pipeline_feature_schema.json`. These paths preserve the distinct lecture-52 model files and schema. Log/register new versions, verify registry predictions, apply the course gate, and smoke-test/audit five exact test rows only after successful promotion. No full-data refit, new clinical dataset, remote deployment, API, or DVC stage is introduced here.

`outputs/mlflow/` contains latest run/lifecycle receipts and summary CSV; MLflow itself retains earlier runs and versions. `docs/MLFLOW_RESULTS.md` is regenerated from the receipts. Tracking helps preserve provenance but cannot alone guarantee bit-identical reproduction without matching data, code, dependency versions, and execution conditions. DVC begins in lecture 68.
