"""Lectures 53–66: local MLflow runs, registry aliases, verified inference/audit."""
from __future__ import annotations

import json
import os
from importlib.metadata import version
from pathlib import Path

os.environ.setdefault("MLFLOW_ENABLE_TELEMETRY", "false")
os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
import mlflow
import mlflow.sklearn
from mlflow import MlflowClient
from mlflow.exceptions import MlflowException
from mlflow.models import infer_signature
import numpy as np
import pandas as pd

from src.artifacts import sha256
from src.config import get_config
from src.course import ROOT
from src.evaluate import detailed_evaluation, evaluate_model, is_eligible_for_production
from src.utils import hash_input, load_feature_schema, load_local_model, load_model_table, prepare_task, write_prediction_log


def tracking_uri(root=ROOT):
    return f"sqlite:///{(Path(root).resolve() / 'mlflow.db').as_posix()}"


def configure_tracking(root=ROOT, uri=None):
    """Explicit project-root SQLite by default; no ambient remote URI is used."""
    root = Path(root).resolve()
    root.mkdir(parents=True, exist_ok=True)
    uri = uri or tracking_uri(root)
    mlflow.set_tracking_uri(uri)
    mlflow.set_registry_uri(uri)
    return MlflowClient(tracking_uri=uri, registry_uri=uri)


def select_experiment(client, name, root=ROOT):
    experiment = client.get_experiment_by_name(name)
    if experiment is None:
        location = (Path(root).resolve() / "mlartifacts" / name).as_uri()
        experiment_id = client.create_experiment(name, artifact_location=location)
    else:
        experiment_id = experiment.experiment_id
    return experiment_id


def log_model_run(task, model, train, test, features, root=ROOT,
                  experiment_name="healthcare-risk-classification", origin="saved", uri=None):
    """Evaluate a fitted model; log its ACTUAL parameters, contract and provenance."""
    root = Path(root)
    config = get_config(task)
    client = configure_tracking(root, uri)
    if list(model.feature_names_in_) != list(features):
        raise ValueError("Fitted model columns do not match the logged feature contract")
    target, time_column = config["target_column"], config["sort_column"]
    if train[time_column].max() >= test[time_column].min():
        raise ValueError("Training dates must precede every test date")
    prediction = model.predict(test[features])
    metrics = evaluate_model(test[target], prediction, config["positive_label_for_recall"])
    metrics["train_accuracy"] = float(np.mean(model.predict(train[features]) == train[target].to_numpy()))
    metrics["majority_baseline_accuracy"] = float(test[target].eq(train[target].mode().iloc[0]).mean())
    metrics[f"{config['positive_label_for_recall'].lower()}_recall"] = metrics["target_recall"]
    details = detailed_evaluation(test[target], prediction, model.classes_.tolist())
    source = root / "outputs/corrected/model_table_engineered.csv"
    schema = root / "outputs/feature_schema.json"
    provenance = {
        "task": task, "origin": origin, "features": list(features),
        "target": target, "time_column": time_column,
        "train_rows": len(train), "test_rows": len(test),
        "train_period": [str(train[time_column].min().date()), str(train[time_column].max().date())],
        "test_period": [str(test[time_column].min().date()), str(test[time_column].max().date())],
        "source_sha256": sha256(source), "schema_sha256": sha256(schema),
        "limitations": "Retrospective synthetic course features. Passing local demo thresholds is not clinical/financial validation.",
    }
    code_files = sorted(Path(__file__).parent.glob("*.py"))
    provenance["code_sha256"] = hash_input({p.name: sha256(p) for p in code_files})
    classifier = model.named_steps["classifier"]
    requirements = [f"{package}=={version(package)}" for package in
                    ("mlflow", "scikit-learn", "numpy", "pandas", "scipy", "joblib", "cloudpickle")]
    example = test[features].head(5).copy()
    # Float signatures allow missing numeric values without integer-schema ambiguity.
    for name in example.select_dtypes(include="number").columns:
        example[name] = example[name].astype(float)
    signature = infer_signature(example, model.predict(example))
    experiment_id = select_experiment(client, experiment_name, root)
    with mlflow.start_run(experiment_id=experiment_id, run_name=f"{config['run_name']}-{origin}") as run:
        mlflow.set_tags({"task": task, "origin": origin, "feature_protocol": "retrospective_course",
                         "deployment_scope": "local_course_demo", "code_sha256": provenance["code_sha256"]})
        mlflow.log_params(classifier.get_params(deep=False))
        mlflow.log_params({"target_column": target, "sort_column": time_column,
                           "input_feature_count": len(features), "train_rows": len(train), "test_rows": len(test),
                           "source_sha256": provenance["source_sha256"], "schema_sha256": provenance["schema_sha256"],
                           "split_strategy": "chronological_complete_cutoff_day_in_test"})
        mlflow.log_metrics(metrics)
        mlflow.log_dict(provenance, "reports/provenance.json")
        mlflow.log_dict(details, "reports/evaluation.json")
        mlflow.log_dict(config, "reports/task_config.json")
        mlflow.log_artifact(str(schema), artifact_path="contracts")
        if (root / "requirements.txt").exists():
            mlflow.log_artifact(str(root / "requirements.txt"), artifact_path="environment")
        for path in code_files:
            mlflow.log_artifact(str(path), artifact_path="code/src")
        membership = pd.concat([
            train[["visit_id", time_column, target]].assign(split="train"),
            test[["visit_id", time_column, target]].assign(split="test"),
        ])
        mlflow.log_text(membership.to_csv(index=False), "reports/split_membership.csv")
        model_info = mlflow.sklearn.log_model(
            sk_model=model, name="model", signature=signature, input_example=example,
            pip_requirements=requirements, serialization_format="cloudpickle",
        )
        result = {"task": task, "origin": origin, "run_id": run.info.run_id,
                  "experiment_id": experiment_id, "model_uri": model_info.model_uri,
                  "tracking_uri": mlflow.get_tracking_uri(), "metrics": metrics, "provenance": provenance}
    output = root / "outputs/mlflow"
    output.mkdir(parents=True, exist_ok=True)
    (output / f"{origin}_{task}.json").write_text(json.dumps(result, indent=2) + "\n")
    return result


def log_saved_model(task, root=ROOT, uri=None):
    schema = load_feature_schema(root)
    source = load_model_table(root)
    if sha256(Path(root) / "outputs/corrected/model_table_engineered.csv") != schema["source_table_sha256"]:
        raise ValueError("Current data differs from the data used to export these saved models")
    (train, test), features = prepare_task(source, task, schema)
    model = load_local_model(f"{task}_model.joblib", root, verify_course_export=True)
    return log_model_run(task, model, train, test, features, root, origin="saved", uri=uri)


def register_candidate(logged, root=ROOT):
    client = configure_tracking(root, logged["tracking_uri"])
    name = get_config(logged["task"])["registered_model_name"]
    registered = mlflow.register_model(logged["model_uri"], name, await_registration_for=30)
    client.set_model_version_tag(name, registered.version, "task", logged["task"])
    client.set_model_version_tag(name, registered.version, "deployment_scope", "local_course_demo")
    client.set_registered_model_alias(name, "staging", registered.version)
    return {**logged, "registered_model_name": name, "registered_version": str(registered.version)}


def promote_candidate(candidate, root=ROOT, request_promotion=True):
    """Read persisted run metrics; an ineligible candidate never changes production."""
    client = configure_tracking(root, candidate["tracking_uri"])
    config = get_config(candidate["task"])
    name, number = candidate["registered_model_name"], candidate["registered_version"]
    if name != config["registered_model_name"]:
        raise ValueError("Candidate registry name does not match the selected task")
    model_version = client.get_model_version(name, number)
    if model_version.run_id != candidate["run_id"]:
        raise ValueError("Candidate version and evaluation run differ")
    run = client.get_run(candidate["run_id"])
    metrics = run.data.metrics
    if run.info.status != "FINISHED" or run.data.tags.get("task") != candidate["task"]:
        raise ValueError("Only a finished matching-task run can be promoted")
    eligible = is_eligible_for_production(metrics.get("accuracy"), metrics.get("target_recall"),
        config["promotion_accuracy_threshold"], config["promotion_recall_threshold"])
    client.set_model_version_tag(name, number, "promotion_eligible", str(eligible).lower())
    client.set_model_version_tag(name, number, "validation_status", "demo_thresholds_passed" if eligible else "demo_thresholds_failed")
    previous = get_alias_version(client, name)
    promoted = False
    if eligible and request_promotion:
        client.set_registered_model_alias(name, "production", number)
        promoted = True
    result = {**candidate, "metrics": dict(metrics), "eligible": eligible, "promoted": promoted,
              "production_version_before": str(previous.version) if previous else None,
              "production_version_after": number if promoted else (str(previous.version) if previous else None),
              "accuracy_threshold": config["promotion_accuracy_threshold"],
              "recall_threshold": config["promotion_recall_threshold"]}
    output = Path(root) / "outputs/mlflow"
    output.mkdir(parents=True, exist_ok=True)
    (output / f"{candidate['origin']}_{candidate['task']}_lifecycle.json").write_text(json.dumps(result, indent=2) + "\n")
    return result


def get_alias_version(client, name, alias="production"):
    try:
        registered = client.get_registered_model(name)
    except MlflowException as error:
        if error.error_code == "RESOURCE_DOES_NOT_EXIST":
            return None
        raise
    number = registered.aliases.get(alias)
    return client.get_model_version(name, number) if number is not None else None


def predict_from_alias(task, inputs, root=ROOT, uri=None, alias="production"):
    """Resolve ONCE, load an immutable version, and log that same version per row."""
    client = configure_tracking(root, uri)
    config = get_config(task)
    name = config["registered_model_name"]
    current = get_alias_version(client, name, alias)
    if current is None:
        raise ValueError(f"No {alias} alias exists for {name}")
    model = mlflow.sklearn.load_model(f"models:/{name}/{current.version}")
    features = list(model.feature_names_in_)
    sample = inputs[features].copy()
    predictions = model.predict(sample)
    records = [write_prediction_log(name, current.version, hash_input(payload), prediction, current.run_id, root)
               for payload, prediction in zip(sample.to_dict(orient="records"), predictions)]
    return {"model_name": name, "version": str(current.version), "run_id": current.run_id,
            "predictions": predictions.tolist(), "records": records}


def verify_registered_predictions(candidate, model, inputs):
    registered = mlflow.sklearn.load_model(
        f"models:/{candidate['registered_model_name']}/{candidate['registered_version']}")
    np.testing.assert_array_equal(model.predict(inputs), registered.predict(inputs))
    return {"rows_checked": len(inputs), "predictions_equal": True}


def write_results(root=ROOT):
    root = Path(root)
    records = []
    for origin in ("saved", "pipeline"):
        for task in ("risk", "claim"):
            path = root / "outputs/mlflow" / f"{origin}_{task}_lifecycle.json"
            if path.exists():
                row = json.loads(path.read_text())
                records.append({"origin": origin, "task": task, "run_id": row["run_id"],
                    "model": row["registered_model_name"], "version": row["registered_version"],
                    "accuracy": row["metrics"]["accuracy"], "target_recall": row["metrics"]["target_recall"],
                    "eligible": row["eligible"], "promoted": row["promoted"]})
    pd.DataFrame(records).to_csv(root / "outputs/mlflow/run_summary.csv", index=False)
    lines = ["# MLflow results through lecture 67", "",
             "Local tracking/registry demonstration on the retrospective synthetic course features. Aliases named staging/production do not deploy a clinical or financial service.", "",
             "| Origin | Task | Version | Accuracy | Target recall | Eligible | Promotion requested and applied |",
             "|---|---|---:|---:|---:|---|---|"]
    for row in records:
        lines.append(f"| {row['origin']} | {row['task']} | {row['version']} | {row['accuracy']:.2%} | {row['target_recall']:.2%} | {row['eligible']} | {row['promoted']} |")
    lines += ["", "The course gate requires accuracy ≥ 0.55 and task recall ≥ 0.70 (High for risk, Rejected for claims). Registration and staging are distinct from promotion. A failed or staging-only candidate leaves any existing production alias unchanged.", "",
              "The saved-model experiment evaluates the lecture-52 pipelines without retraining. Lecture 67 trains new RF pipelines; its claim configuration deliberately differs from lecture 51. Each run records actual fitted parameters, data/schema/code hashes, split membership, model signature, dependencies, full metrics, and evaluation reports.", "",
              "See [MLflow implementation notes](MLFLOW.md) for commands, aliases, limitations, and audit behavior. Run IDs and versions are generated by the local registry; reruns create new history."]
    (root / "docs/MLFLOW_RESULTS.md").write_text("\n".join(lines) + "\n")
