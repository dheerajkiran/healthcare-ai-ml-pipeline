# Lecture-by-lecture coverage

Notebook numbers refer to files in `notebooks/`. SQL and EDA notebooks retain the instructor's step-by-step cells. Each dataset has separate outputs.

| Lecture | Transcript title | Recreated in | Content |
|---|---|---|---|
| 01 | Introduction | 00 | Business objectives: visit risk and claim outcome, with future cloud architecture. |
| 02 | TechStack Introduction | 00; requirements.in | Explain Python, SQLite, sklearn, uv, and the later MLOps/serving/cloud stack. |
| 03 | Architecture Walkthrough | 00; docs/images/capstone_architecture.png | Walk the full architecture; current implementation extends through DVC, FastAPI/Gradio, prediction audit, and PSI in lecture 98. |
| 04 | Github Strategy | reference/source_manifest.json | Use the instructor branch appropriate to the SQL/EDA phase; preserve commit provenance. |
| 05 | Solution Walkthrough | README.md; 00 | Recreate data, notebooks, SQL, outputs, tests, and source structure relevant to this phase. |
| 06 | HealthCare Project Demo | 00 | Document the future risk/claim UI demonstration; its implementation is later in the course. |
| 07 | Introduction | 01 | Introduce SQL as a relational analysis and feature discovery tool. |
| 08 | Understanding Patients Dataset | 00; 01 | Inspect 5,000 patients, patient_id, demographics, insurer, chronic flag, registration. |
| 09 | Understanding Visits Dataset | 00; 01 | Inspect 25,000 visits, patient_id join, visit date/type, department, LOS, risk, doctor. |
| 10 | Understanding Billing Dataset | 00; 01 | Inspect 25,000 bills; distinguish billed amount from post-outcome approval/payment fields. |
| 11 | Relationship between the Datasets | 00; 01 | Understand patient-to-visits 1:N and visits-to-billing 1:1 in these data. |
| 12 | Creating the Solution | README.md; project folders | Create the project structure; later service folders are described in the overview. |
| 13 | Adding Requirements.txt file | requirements.in; requirements.txt | Install dependencies needed through lecture 98; preserve full instructor requirements separately. |
| 14 | Installing Requirements using UV Package Manager | README.md | Reproduce the uv virtual environment and dependency installation workflow. |
| 15 | Loading CSV Files | 01 | Read the original patients, visits, and billing CSVs and inspect their shapes. |
| 16 | Loading CSV into SQLite Tables | 01 | Normalize dates and load tables into a separate original-data SQLite database. |
| 17 | Fetching Tables Data | 01 | Preview the first three records with pandas read_sql and SELECT LIMIT. |
| 18 | Department Workload Analysis | 01; sql/dept_workload.sql | Aggregate visit count, average/max LOS, and high-risk counts by department. |
| 19 | Operational and Financial Analytics | 01; sql/ | Doctor case mix, patient visit buckets, department risk, insurer billing/rejection/recovery. |
| 20 | Data Quality Check | 01 | Count nulls, duplicate IDs, orphan rows, invalid LOS, and payment-day values. |
| 21 | Exporting the Model Table | 01 | Export a chronological 25,000-row, 20-column model table and close the connection. |
| 22 | Introduction | 02 | Ask about label quality, imbalance, useful signal, and legitimate extreme observations. |
| 23 | Importing and Describing the Data | 02 | Load the model table; parse dates; inspect info and transposed descriptive statistics. |
| 24 | Distribution Analysis | 02 | Measure missingness overall and in approved_amount, payment_days, and LOS. |
| 25 | Business Logic Validation | 02 | Investigate paid claims with missing approval/payment data and impossible LOS. |
| 26 | Distribution Analysis - Part 2 | 02 | Create ordered categorical counts and bar charts for department, visit type, insurer, city. |
| 27 | Understanding Histogram Distribution | 02 | Plot age/LOS histograms with KDE; compute quartiles, IQR, and upper fences dynamically. |
| 28 | Detecting Outliers | 02 | Inspect billing/payment/LOS boxplots and two-sided Tukey fences; retain real extremes. |
| 29 | Understanding Feature Coorelations | 02 | Encode targets for exploratory Pearson heatmaps; compare LOS by risk and insurer rejection rates. |
| 30 | Understanding Class Imbalance | 02 | Majority baseline and two-feature logistic regression with/without balanced weights; full class metrics. |
| 31 | Bad Data Vs Correct Data | 03; 04; 05 | Compare supplied original/corrected chronology, clinical relationships, insurer outcomes, and missingness. |
| 32 | Understanding Feature Enginnering | 02; 04 | Create seven lecture features and distinguish three target-derived diagnostic helpers. |
| 33 | Correcting the Dataset | 03; 04; 05 | Rebuild SQLite/model table from corrected CSVs and rerun the same EDA/demo; compute comparisons. |
| 34 | How to Think Like an ML Architect_ Choosing the Right Features | 05; docs/IMPLEMENTATION_NOTES.md | Business-led feature choice, prediction-time availability, leakage, and future validation principles. |
| 35 | Introduction | 06 | Introduce visit-risk modeling; distinguish the later claim-outcome task. |
| 36 | Importing Required Libraries | 06; src/risk.py; requirements.in | sklearn pipelines, imputers, encoding, models, metrics, randomized search, XGBoost, and joblib. |
| 37 | Selecting the Features | 06; src/risk.py | Preserve the 14 course predictors; separately measure 12 arrival predictors with strictly earlier visit counts and no final LOS. |
| 38 | Doing Time Based Train_Test Split | 06; chronological_split | Approximate earliest 80% train / latest 20% test; keep the complete cutoff day in test for strictly separated dates. |
| 39 | Building Preprocessing Pipeline | 06; make_preprocessor | Train-only median/mode imputation and unknown-safe one-hot encoding; independent transforms per estimator. |
| 40 | Building the Logistic Regression Model | 06; make_models | Balanced LR with max_iter=4000; train/test metrics, per-class reports, and majority baseline. |
| 41 | Building the Random Forest Model | 06; make_models | 200-tree RF with depth 8, split 20, leaf 10, balanced subsample; measured nonlinear-model comparison. |
| 42 | Building Label Encoder | 06; fit_models | Fit XGBoost label vocabulary on training labels; High=0, Low=1, Medium=2; decode predictions. |
| 43 | Understanding XG Boost Model Outcome | 06; make_models | 500-tree multiclass XGBoost, identical holdout membership; metrics, labeled matrices, high-to-low errors. |
| 44 | Hyper Parameter Tuning | 06; tune_random_forest | Ten RF candidates, three expanding distinct-date folds, weighted F1, train-only refit; saved scores/fold boundaries. Correct default-CV narration. |
| 45 | Introduction | 07; docs/CLAIM_MODELING.md | Claim outcome before submission, billing-date time axis, exclusion of post-outcome approval/payment fields. |
| 46 | Defining Claim Features | 07; src/claims.py | Preserve 18 lecture predictors; separately compare 14 conservative submission predictors. |
| 47 | Claim Status Distribution | 07; class_distribution.csv | Paid/Pending/Rejected counts and percentages for all, training, and test rows. |
| 48 | Time Based Splitting | 07; claims.split_data | Approximate earliest 80% by billing date; complete cutoff day in test, distinct from the risk split. |
| 49 | Creating the PreProcessing Pipeline | 07; claims.make_preprocessor | Train-only median/mode imputation and unknown-safe one-hot encoding; observed risk is categorical. |
| 50 | Logistic Regression Baseline Model | 07; claims.make_models | Balanced LR, max_iter=1000; majority baseline, train/test metrics, rejection recall and errors. |
| 51 | Comparing LR, RF and XGBoost Models | 07; src/claims.py | 250-tree RF, multiclass XGBoost, train-fitted label encoder, full measured reports and signal limits. |
| 52 | Saving the Model and Feature Schema | 07; src/artifacts.py | Export both fitted course RF pipelines plus feature schema; full-holdout reload verification and artifact hashes. |
| 53 | Introduction | 08; docs/MLFLOW.md | Tracking, model registry, provenance, and limits of reproducibility. |
| 54 | Installing ML FLow | requirements.in; requirements.txt; 08 | Install and pin MLflow in the existing environment. |
| 55 | Running ML Flow | scripts/serve_mlflow.py; 08 | Local loopback UI/REST server with explicit project-root SQLite/artifact locations. |
| 56 | Setting up Healthcare Experiment | 08; tracking.select_experiment | Idempotently create/select the named notebook experiment. |
| 57 | Loading the Saved Model | 08; tracking.log_saved_model | Load checksum-verified lecture-52 pipelines without retraining. |
| 58 | Loading the DataSet | 08; utils.load_model_table | Corrected enriched table, parsed dates, source hash verification. |
| 59 | Loading the Feature Schema | 08; utils.load_feature_schema | Reuse/validate the 14/18-feature contract. |
| 60 | Doing Time Based Split for Risk and Claim | 08; utils.prepare_task | Separate visit-/billing-date splits matching earlier holdouts. |
| 61 | Running ML Flow for Risk and Claim Model | 08; tracking.log_model_run | Actual fitted parameters, class metrics, signature, complete pipeline, code/data/schema/dependency provenance. |
| 62 | Registering the Model | 08; tracking.register_candidate | Register returned model URI under a named immutable version. |
| 63 | Promoting the Model to Staging | 08; staging alias | Current-API staging candidate selection; deprecated stage APIs preserved only in the reference. |
| 64 | Moving the Model to Production | 08; tracking.promote_candidate | Persisted accuracy AND task-recall gate; failed/staging-only candidates preserve existing production alias. |
| 65 | Fetching the Current Production Version | 08; tracking.get_alias_version | Resolve the selected alias and load a fixed numeric version. |
| 66 | Predicting the Risk from Production Version | 08; tracking.predict_from_alias | Predict exact payload, log matching hash/version/run/UTC; one audit record per row. |
| 67 | Building a Production Ready MLflow Training Pipeline | 08; src/{config,train,evaluate,utils,training_pipeline}.py | Train/evaluate/log/register new RFs; reload checks, gated alias promotion and smoke audit; preserve lecture-52 exports. |
| 68 | Introduction | 09; docs/DVC.md | Git metadata versus DVC content, cache, and remote responsibilities. |
| 69 | DVC Initialization | 09; scripts/setup_dvc.py; .dvc/ | Local Git/DVC initialization, ignored cache/runtime files, no invented commit history. |
| 70 | Adding Model Table in DVC | 09; outputs/corrected/model_table_engineered.csv.dvc | Track exact enriched input bytes with a small content pointer. |
| 71 | Adding Models Folder in DVC | 09; outputs/dvc/models_snapshot_example.txt | Actual directory snapshot example, then remove only its pointer for stage ownership. |
| 72 | Adding Remote Storage | 09; scripts/verify_dvc.py | Local-folder remote, push, fresh empty-cache pull, SHA-256 comparisons without deleting originals. |
| 73 | Creating DVC Pipeline for Risk | 09; dvc.yaml | Explicit source/data/contract dependencies and risk-owned model/metrics/receipt outputs. |
| 74 | Fixing the Pipeline Issue | 09; prepare_schema stage | Single owner for shared contract; preserve lecture-52 schema and explicit MLflow side effects. |
| 75 | Creating the Claim Pipe line and Verifying the Pipelines | 09; train_claim | Independent claim outputs; complete lockfile for both models. |
| 76 | Checking Pipeline Status | 09; dvc status/dag/repro | Clean current status and unchanged-stage skip verification. |
| 77 | Wrapping up the DVC Flow | 09; docs/DVC.md | Data/model restoration, code/metadata handoff, cache versus registry-state limitations. |
| 78 | Introduction | 10; docs/SERVING.md | Validated HTTP inference over saved local pipelines. |
| 79 | Creating the Main File | 10; api/main.py | Application lifecycle, root/health endpoints, router registration. |
| 80 | Creating the Risk and Claim Routers | 10; api/routers/ | Separate task prediction routes. |
| 81 | Fixing the Claim Route | 10; api/routers/claim.py | Correct claim prefix/path and response wiring. |
| 82 | Creating Risk and Claim Schema | 10; api/schemas/ | Typed 14/18-feature inputs, bounds, finite values, synthetic Swagger examples. |
| 83 | Using the Schemas inside Router | 10; risk/claim request handlers | Pydantic validation and model_dump conversion before prediction. |
| 84 | Fixing the Router | 10; POST /predict/risk and /predict/claim | Correct POST/body semantics; 422 validation and 405 GET checks. |
| 85 | Creating the Services | 10; api/services/ | Separate model loading from ordered DataFrame/prediction logic. |
| 86 | Using the JobLib to load the Models | 10; ModelStore | Verified local complete pipelines loaded once at startup; missing-model 503 behavior. |
| 87 | Connecting the Predictor and Testing | 10; predictor.py; tests/test_serving.py | Real predictions and labeled predict_proba values, correcting the source probability bug. |
| 88 | About Gradio UI | 10; ui/gradio_app.py | Two task forms over server-side FastAPI POST calls. |
| 89 | Installing Required Packages | requirements.in; requirements.txt | Pin Gradio/requests and explicit serving dependencies. |
| 90 | Implementing Gradio App | 10; build_demo | Grouped patient/visit/history/billing inputs and outcome/probability result panels. |
| 91 | Fixing the Gradio App | 10; UI request/response contract | Exact prediction key, validated response, useful failure messages, live HTTP/browser checks. |

| 92 | Introduction | 11; monitoring/; api/routers/monitoring.py | Audit flow, background logging, request IDs, monitoring architecture. |
| 93 | Creating Logger | 11; monitoring/; api/routers/monitoring.py | Structured bounded JSONL with lifecycle-owned handlers and UTC event metadata. |
| 94 | Wiring up Logger in Predictor | 11; monitoring/; api/routers/monitoring.py | Successful predictions schedule audit/feature writes; failures remain visible. |
| 95 | Hashing the Input before Logging | 11; monitoring/; api/routers/monitoring.py | Canonical normalized payload SHA-256 and exact immutable MLflow version serving. |
| 96 | Understanding PSI | 11; monitoring/; api/routers/monitoring.py | Validated smoothed PSI, fixed training bins, zero/missing/outlier handling, threshold boundaries. |
| 97 | Understanding MLOps Feedback Loop | 11; monitoring/; api/routers/monitoring.py | Investigate data and labels, evaluate candidates, apply existing promotion gates; no blind retraining. |
| 98 | Implementing Drift Monitor | 11; monitoring/; api/routers/monitoring.py | Version/baseline-filtered PSI endpoint, training-only reference, minimum sample/window checks, isolated live-pipeline demo. |

| 99 | Introduction | 12; docs/DEPLOYMENT.md | Container boundaries, reproducible image contents, and local/cloud execution separation. |
| 100 | Gradio file changes for Docker Setup | 12; docs/DEPLOYMENT.md | Environment-configured backend DNS, bounded timeouts, and container Gradio binding. |
| 101 | Creating Docker File for API | 12; docs/DEPLOYMENT.md | Model-compatible API image, offline artifacts, non-root user, ports, and health check. |
| 102 | Creating Docker File for Gradio | 12; docs/DEPLOYMENT.md | Separate minimal UI image and shared typed response contracts. |
| 103 | Model Loader Change to load the Local File | 12; docs/DEPLOYMENT.md | Explicit local snapshot loading without a live MLflow dependency. |
| 104 | Creating Docker Compose File | 12; docs/DEPLOYMENT.md | Health-gated Compose startup, service DNS, loopback ports, and named log volume. |
| 105 | Docker Compose Demo | 12; docs/DEPLOYMENT.md | Real Compose predictions, native probabilities, UI callbacks, validation, and PSI. |
| 106 | Creating ECR Repo and Doing AWS Configuration | 12; docs/DEPLOYMENT.md | Prepared scoped AWS/OIDC configuration and immutable ECR resources; local-only execution. |
| 107 | Docker Tag & Push | 12; docs/DEPLOYMENT.md | Exact tested-commit tags and digest-based image publishing commands; no cloud push claimed. |
| 108 | Introduction | 13; docs/DEPLOYMENT.md | Separate portable CI, privileged artifact validation, and gated delivery. |
| 109 | Creating Routes Test | 13; docs/DEPLOYMENT.md | Route/liveness/readiness/validation tests independent of model artifacts. |
| 110 | Creating Schema Test | 13; docs/DEPLOYMENT.md | Exact feature-schema fields, unique predictors, and outcome exclusions. |
| 111 | Creating Artifacts Test | 13; docs/DEPLOYMENT.md | Load and verify actual artifacts/data/schema/baselines and predictions. |
| 112 | Running Python Test Locally | 13; docs/DEPLOYMENT.md | Run meaningful portable and complete local regression tests. |
| 113 | Creating the CI Pipeline | 13; docs/DEPLOYMENT.md | Pinned-action CI workflow with least-privilege pull-request checks. |
| 114 | Fixing the CI Pipeline | 13; docs/DEPLOYMENT.md | Restore DVC assets before artifact checks; avoid missing-file false success. |
| 115 | Creating S3 Bucket for DVC | 13; docs/DEPLOYMENT.md | Private versioned encrypted S3 CloudFormation resource and transport/public-access policies. |
| 116 | Configuring DVC Remote on S3 | 13; docs/DEPLOYMENT.md | Prepared prefix-scoped S3 DVC remote; separate tool environment preserves training pins. |
| 117 | Updating Github Actions with DVC S3 Remote | 13; docs/DEPLOYMENT.md | OIDC S3 artifact gate and explicit cloud-configuration status in CI. |
| 118 | Installing EKSCTL Tool for EKS | 13; docs/DEPLOYMENT.md | Matching verified local Kubernetes client and separate cloud tooling. |
| 119 | Creating EKS Cluster | 13; docs/DEPLOYMENT.md | Explicit EKS managed-cluster specification and local Kubernetes deployment. |
| 120 | Verifying the EKS Cluster | 13; docs/DEPLOYMENT.md | Actual local node readiness, explicit kubeconfig, deployment rollout, and status receipts. |
| 121 | Creating K8s Deploy Files | 13; docs/DEPLOYMENT.md | Working Deployments/Services, DNS, probes, resource/security settings, and private local services. |
| 122 | Creating the CD Pipeline | 13; docs/DEPLOYMENT.md | Exact tested-commit CD, immutable digests, trusted events, disabled-by-default cloud execution, rollout waits. |
| 123 | Conclusion | 13; docs/DEPLOYMENT.md | Both local Compose/Kubernetes applications exercised end to end; future public-Service verifier prepared. |

## Scope at the end of lecture 34

The completed work produces original and corrected databases, SQL reports, business-rule audits, EDA plots and tables, class-weight demonstration reports, seven engineered features, and a measured comparison. Lecture 34 discusses feature validation principles; a held-out model evaluation is not claimed here.

## Scope at the end of lecture 44

Notebook 06 and `train_risk.py` add visit-risk comparisons on the corrected dataset, a separate arrival feature protocol, date-separated holdout evaluation, and forward-only Random Forest tuning. Reports, predictions, metadata, fold boundaries, and charts are saved under `outputs/risk/`. The lecture-feature protocol remains explicitly retrospective because of final LOS and whole-dataset aggregates. See `docs/RISK_MODELING.md` for assumptions and corrections.

## Scope at the end of lecture 52

Notebook 07 adds claim-model comparisons on billing-date holdouts, saved distribution/evaluation outputs, both fitted course Random Forest artifacts, and the JSON feature contract. The exports retain the 14/18 course feature sets and their retrospective limitations. The separate submission comparison excludes identified future/outcome-derived features. See `docs/CLAIM_MODELING.md` and `docs/CLAIM_RESULTS.md`.

## Scope at the end of lecture 67

Notebook 08 adds saved-model experiments, a local MLflow database/artifact store and UI, named registry versions, alias-based gated lifecycle, matching-payload prediction audit, and a modular risk/claim training CLI. The verified course risk pipeline passes the demo gate; claims remain staged. Earlier export/schema contracts are preserved. See `docs/MLFLOW.md` and `docs/MLFLOW_RESULTS.md`.

## Scope at the end of lecture 91

Notebook 09 adds local DVC pointers, disjoint pipeline stages, lockfile/status checks, and isolated remote recovery. Notebook 10 adds the typed FastAPI service, verified cached local model snapshots, corrected class probabilities, and working Gradio forms. Source feature/model limitations remain documented. See `docs/DVC.md`, `docs/SERVING.md`, and `outputs/serving/` for measured verification evidence.

Dedicated API prediction logging and monitoring are added in notebook 11. Docker, application CI/CD, S3 configuration, and cloud deployment remain later-course work.

## Scope at the end of lecture 98

Notebook 11 adds registry-backed immutable serving, background audit with normalized hashes, separate numeric feature bins, matching training-derived baselines, and the PSI/status endpoints. Empty or stale monitoring data remains explicit, while a drift result recommends investigation and candidate evaluation. The saved real-pipeline demonstration detects a deliberate LOS shift without triggering training or promotion. See `docs/MONITORING.md` and `outputs/monitoring/`.

## Scope at the end of lecture 123

Notebooks 12/13 finish Docker, CI tests, S3/ECR/EKS configuration, immutable delivery, Kubernetes resources, and final application verification. Both actual Docker Compose and local Kubernetes applications are exercised. Cloud resources, S3/ECR transfers, hosted Actions, public endpoints, and GitHub pushes remain deferred under the final local-only instruction. See `docs/DEPLOYMENT.md` and `outputs/deployment/`.
