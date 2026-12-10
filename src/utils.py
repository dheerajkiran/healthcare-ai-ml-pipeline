"""Portable course paths, schema checks, canonical hashing, and prediction audit."""
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from src import claims, risk
from src.artifacts import sha256
from src.course import ROOT, parse_dates


def load_model_table(root=ROOT):
    path = Path(root) / "outputs/corrected/model_table_engineered.csv"
    if not path.exists():
        raise FileNotFoundError(f"Run the earlier notebooks or run.py first: {path}")
    return parse_dates(pd.read_csv(path))


def load_feature_schema(root=ROOT):
    path = Path(root) / "outputs/feature_schema.json"
    schema = json.loads(path.read_text())
    for task, module in (("risk", risk), ("claim", claims)):
        if schema[f"{task}_model_features"] != module.LECTURE_FEATURES:
            raise ValueError(f"{task} schema differs from the lecture feature contract")
    return schema


def prepare_task(source, task, schema):
    if task not in ("risk", "claim"):
        raise ValueError("model must be risk or claim")
    module = risk if task == "risk" else claims
    frame, features = module.prepare_data(source, "lecture")
    if features != schema[f"{task}_model_features"]:
        raise ValueError("Source schema and selected model features disagree")
    return risk.chronological_split(frame, time_column=schema[f"{task}_time_column"]), features


def load_local_model(file_name, root=ROOT, verify_course_export=False):
    path = Path(root) / "models" / file_name
    if verify_course_export:
        manifest = json.loads((Path(root) / "outputs/model_artifacts.json").read_text())
        task = "risk" if file_name == "risk_model.joblib" else "claim"
        expected = manifest["models"][task]
        if expected["path"] != f"models/{file_name}" or expected["sha256"] != sha256(path):
            raise ValueError("Saved course model does not match its artifact manifest")
        if manifest["schema_sha256"] != sha256(Path(root) / manifest["schema"]):
            raise ValueError("Feature schema does not match its artifact manifest")
    return joblib.load(path)


def canonical_payload(value):
    if isinstance(value, dict):
        return {str(k): canonical_payload(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [canonical_payload(v) for v in value]
    if isinstance(value, np.generic):
        return canonical_payload(value.item())
    if value is None or value is pd.NA or (isinstance(value, float) and np.isnan(value)):
        return None
    if isinstance(value, (pd.Timestamp, datetime)):
        return value.isoformat()
    return value


def hash_input(payload):
    text = json.dumps(canonical_payload(payload), sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def write_prediction_log(model_name, model_version, input_hash, prediction, run_id, root=ROOT):
    path = Path(root) / "logs/predictions.log"
    path.parent.mkdir(parents=True, exist_ok=True)
    record = {"timestamp": datetime.now(timezone.utc).isoformat(), "model_name": model_name,
              "model_version": str(model_version), "run_id": run_id,
              "input_hash": input_hash, "prediction": str(prediction)}
    with path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(record) + "\n")
    return record


def save_feature_schema_full(configs, root=ROOT):
    """Write a separate lecture-67 contract; preserve the lecture-52 export schema."""
    schema = {"models": configs, "split_strategy": "earliest approximately 80%; entire cutoff day in test",
              "limitation": "Retrospective synthetic course features; production is a local demonstration alias."}
    path = Path(root) / "outputs/mlflow/pipeline_feature_schema.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(schema, indent=2) + "\n")
    return path
