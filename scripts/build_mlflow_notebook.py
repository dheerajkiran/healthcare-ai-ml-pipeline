"""Build the tracking, registry and modular-pipeline notebook, lectures 53–67."""
from build_notebooks import bootstrap, code, md, write


def main():
    cells = [md('''# MLflow tracking, registry and training pipeline — lectures 53–67
Continue after notebook **07**. This notebook logs the saved lecture-52 models
without retraining, registers a risk version, applies the course promotion gate,
loads the selected registry version for inference, and runs the modular
lecture-67 pipeline for both tasks.

All tracking and artifacts stay local. The alias named `production` is a
course demonstration pointer; no clinical/financial service is deployed.
Retrospective feature limitations from notebooks 06/07 still apply.'''), bootstrap(),
        md('''## 53–55 · Install MLflow and configure a local store/UI
`requirements.txt` pins the tested MLflow installation. Use an explicit absolute
SQLite URI rooted in the project, rather than an implicit database under notebooks/.
Run the optional UI in another terminal from the project folder:

```bash
.venv/bin/python scripts/serve_mlflow.py
```

Open http://127.0.0.1:5000. This notebook can also use SQLite directly while
the UI is stopped. Both use the same database/artifact locations. SQLite
stores run/registry metadata; `mlartifacts/` stores model/report files.
These runtime files and prediction logs are excluded from Git.'''),
        code('''import json
import joblib
import numpy as np
import pandas as pd
import mlflow
import mlflow.sklearn
from src import tracking
from src.config import get_config
from src.utils import load_feature_schema, load_model_table, prepare_task

client = tracking.configure_tracking(ROOT)
print("MLflow:", mlflow.__version__)
print("Tracking URI:", mlflow.get_tracking_uri())
print("Registry URI:", mlflow.get_registry_uri())'''),
        md('''## 56 · Create the experiment
Keep the notebook experiment name `healthcare-risk-classification` from the
instructor. The modular pipeline later uses `healthcare-classification`.
Experiments group runs; registered model names group versioned models.'''),
        code('''experiment_id = tracking.select_experiment(client, "healthcare-risk-classification", ROOT)
print("Experiment ID:", experiment_id)'''),
        md('''## 57–59 · Load the saved pipelines, data, and feature schema
Models include their fitted imputers/encoders. The schema supplies 14 risk
predictors and 18 claim predictors. Verify hashes before tracking the exports.
Do not refit these saved models merely to log a run.'''),
        code('''schema = load_feature_schema(ROOT)
source = load_model_table(ROOT)
risk_model = joblib.load(ROOT / "models/risk_model.joblib")
claim_model = joblib.load(ROOT / "models/claim_model.joblib")
print("Data shape:", source.shape)
print("Risk features:", len(schema["risk_model_features"]))
print("Claim features:", len(schema["claim_model_features"]))
display(source.head(3))'''),
        md('''## 60 · Recreate each task's original temporal split
Risk uses visit date; claim uses billing date. The entire cutoff day stays
in test, matching notebooks 06/07. This is a later-row evaluation; the
retrospective course aggregates can still encode future information.'''),
        code('''(risk_train, risk_test), risk_features = prepare_task(source, "risk", schema)
(claim_train, claim_test), claim_features = prepare_task(source, "claim", schema)
for task, train, test in [("risk", risk_train, risk_test), ("claim", claim_train, claim_test)]:
    column = schema[f"{task}_time_column"]
    print(task, len(train), "train /", len(test), "test", train[column].max().date(), "<", test[column].min().date())
    assert train[column].max() < test[column].min()'''),
        md('''## 61 · Track the saved risk and claim models
Log the actual fitted classifier parameters, accuracy, weighted/macro F1,
High/Rejected recall, train accuracy, and majority baseline accuracy.
Save the full class report, confusion matrix, split membership, source/schema/code
hashes, feature contract, dependencies, model signature, and input example.
Store the complete pipeline with MLflow's sklearn flavor.

The saved claim RF has 250 trees/depth 14 from lecture 51; do not label it
with lecture 67's different RF parameters. A run ID records this experiment's
provenance; it does not by itself guarantee identical future hardware/results.'''),
        code('''saved_risk = tracking.log_saved_model("risk", ROOT)
saved_claim = tracking.log_saved_model("claim", ROOT)
display(pd.DataFrame([{"task": run["task"], "run_id": run["run_id"], **run["metrics"]}
                      for run in [saved_risk, saved_claim]]))'''),
        md('''## 62–63 · Register a version and mark it as a staging candidate
Use the model URI returned by `log_model`, which works with MLflow 3's
logged-model storage. Normalize registry names to `HealthcareRiskRFModel`
and `HealthcareClaimRFModel`, matching the lecture-67 configuration.
The instructor notebook uses `HealthRiskRFModel` for the earlier risk demo.

Current MLflow deprecates fixed stages. Use a `staging` alias for the candidate
and a `production` alias for the selected version. Aliases are names we assign;
they are not a deployment or clinical approval. Historical versions remain
available after an alias moves. Rerunning creates new versions.'''),
        code('''risk_candidate = tracking.register_candidate(saved_risk, ROOT)
registry_check = tracking.verify_registered_predictions(risk_candidate, risk_model, risk_test[risk_features])
print("Registered version:", risk_candidate["registered_version"])
print("Registry reload check:", registry_check)
print("Staging:", client.get_model_version_by_alias("HealthcareRiskRFModel", "staging").version)'''),
        md('''## 64 · Gate promotion on persisted run metrics
The source course thresholds are accuracy ≥ 0.55 AND task recall ≥ 0.70.
For risk, task recall means High; for claim, Rejected.
Missing, non-finite, or invalid scores fail closed. Read metrics from the
finished run associated with this exact registered version.

Unlike the instructor notebook's separate unconditional promotion cell,
the helper changes `production` only inside the passing branch.
A rejected or staging-only candidate leaves the prior production alias intact.
These thresholds are educational rules, not a real deployment standard.'''),
        code('''risk_lifecycle = tracking.promote_candidate(risk_candidate, ROOT)
display(pd.Series({k: risk_lifecycle[k] for k in ["eligible", "promoted", "accuracy_threshold",
    "recall_threshold", "production_version_before", "production_version_after"]}).to_frame("value"))
assert risk_lifecycle["eligible"] and risk_lifecycle["promoted"]'''),
        md('''## 65 · Fetch the selected version and load it for inference
Resolve the alias once, then load the immutable numeric model version.
This keeps the logged version consistent if an alias is reassigned between
lookup and prediction. It is a current registry selection, not an arbitrary
highest version number.'''),
        code('''current = tracking.get_alias_version(client, "HealthcareRiskRFModel")
print("Current local production version:", current.version)
production_model = mlflow.sklearn.load_model(f"models:/HealthcareRiskRFModel/{current.version}")
np.testing.assert_array_equal(production_model.predict(risk_test[risk_features]), risk_model.predict(risk_test[risk_features]))'''),
        md('''## 66 · Predict the actual payload and audit the matching input hash
The instructor's example predicts a batch, then hashes a different custom
payload. Here the custom payload is the exact row passed to `predict`.
Every logged prediction records its actual model version, run ID, UTC time,
and a canonical SHA-256 input hash. The audit log omits the raw input payload.
Hashing supports correlation; it is not encryption or guaranteed anonymization.'''),
        code('''input_payload = {
    "age": 52, "gender": "M", "city": "Bangalore", "insurance_provider": "CareOne",
    "chronic_flag": 1, "department": "Cardiology", "visit_type": "ER", "doctor_id": 101,
    "length_of_stay_hours": 48., "days_since_registration": 300, "visit_frequency": 4,
    "avg_los_per_patient": 36.5, "visit_month": 3, "visit_dayofweek": 2,
}
prediction_result = tracking.predict_from_alias("risk", pd.DataFrame([input_payload]), ROOT)
display(pd.DataFrame(prediction_result["records"]))
assert prediction_result["records"][0]["input_hash"] == tracking.hash_input(input_payload)
print("Audit file:", ROOT / "logs/predictions.log")'''),
        md('''## 67 · Run the modular training pipeline
Five source responsibilities: `config.py`, `train.py`, `evaluate.py`,
`utils.py`, and `training_pipeline.py`; shared MLflow lifecycle helpers live
in `tracking.py`. Train new 200-tree/depth-8 pipelines for **both** tasks,
matching the lecture-67 config. This differs from lecture 51's claim RF.

Save `*_model_complete_pipeline.joblib` and a separate pipeline feature contract.
Preserve the lecture-52 model files/schema. Register each new version, verify
all held-out predictions after registry loading, then apply the gate. Passing
versions get a five-row registry smoke test and a matching audit record per row.
Failed claim promotion must not fetch or replace a previous production version.

The same workflow is available from any working directory with the project
on Python's module path (normally run from the project root):

```bash
.venv/bin/python -m src.training_pipeline --model both
# Register without changing the production demo alias:
.venv/bin/python -m src.training_pipeline --model risk --staging-only
```'''),
        code('''from src.training_pipeline import run_pipeline
pipeline_risk = run_pipeline("risk", ROOT)
pipeline_claim = run_pipeline("claim", ROOT)
display(pd.DataFrame([{"task": result["task"], "version": result["registered_version"],
    "eligible": result["eligible"], "promoted": result["promoted"], **result["metrics"]}
    for result in [pipeline_risk, pipeline_claim]]))
assert pipeline_risk["promoted"]
assert not pipeline_claim["eligible"] and not pipeline_claim["promoted"]
assert pipeline_claim["production_version_before"] == pipeline_claim["production_version_after"]
tracking.write_results(ROOT)'''),
        md('''## Verified outputs and limits
The UI reads the same `mlflow.db` and local `mlartifacts/` tree. Inspect the
two experiments, risk/claim registry versions, aliases, reports, signatures,
and actual estimator settings. `outputs/mlflow/` contains run/lifecycle receipts,
a summary CSV, and the separate lecture-67 contract. `docs/MLFLOW_RESULTS.md`
records the measured outcome; `logs/predictions.log` contains JSON lines.

These are local teaching workflows on retrospective synthetic features.
There is no real clinical promotion, authorization system, remote deployment,
or guarantee that the claim training labels had resolved before the holdout.
The test period reused across earlier comparisons remains exploratory.
DVC begins in lecture 68.''')]
    write("08_MLflow_Tracking_and_Pipeline.ipynb", cells)
    print("Built MLflow notebook (lectures 53–67).")


if __name__ == "__main__":
    main()
