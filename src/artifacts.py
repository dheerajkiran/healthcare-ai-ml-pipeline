"""Lecture 52: self-contained fitted sklearn pipelines and their JSON contract."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import tempfile

import joblib
import numpy as np
import pandas as pd

from src import claims, risk
from src.course import ROOT


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def save_verified_pipeline(model, path, sample):
    """Verify the serialized pipeline before replacing the named artifact."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, suffix=".joblib", delete=False) as stream:
        temporary = Path(stream.name)
    try:
        before = model.predict(sample)
        joblib.dump(model, temporary, compress=3)
        restored = joblib.load(temporary)
        np.testing.assert_array_equal(before, restored.predict(sample))
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)
    return {"rows_checked": len(sample), "predictions_equal": True, "sha256": sha256(path)}


def export_course_models(claim_run, root=ROOT):
    """Match the lecture's explicit RF exports; do not label them best models."""
    root = Path(root)
    source_path = root / "outputs/corrected/model_table_engineered.csv"
    source = pd.read_csv(source_path)
    risk_frame, risk_features = risk.prepare_data(source, "lecture")
    risk_train, risk_test = risk.chronological_split(risk_frame)
    risk_model = risk.make_models(risk_features)["random_forest"]
    risk_model.fit(risk_train[risk_features], risk_train[risk.TARGET])
    claim_features = claim_run["features"]
    if claim_features != claims.LECTURE_FEATURES:
        raise ValueError("Course export requires the 18-feature lecture claim model")
    claim_model = claim_run["models"]["random_forest"]
    if list(claim_model.feature_names_in_) != claim_features:
        raise ValueError("Fitted claim pipeline input does not match its schema")
    checks, model_info = {}, {}
    tasks = {
        "risk": (risk_model, risk_train, risk_test, risk_features, risk.NUMERIC, risk.CATEGORICAL,
                 "risk_score", "visit_date", "Retrospective course features: final LOS and whole-dataset patient aggregates. Not an arrival-time model."),
        "claim": (claim_model, claim_run["train"], claim_run["test"], claim_features, claims.NUMERIC,
                  claims.CATEGORICAL, "claim_status", "billing_date",
                  "Retrospective course features: outcome-derived insurer rate, whole-dataset patient aggregates, and global cost threshold. Not a validated pre-submission model."),
    }
    for task, (model, train, test, features, numeric, categorical, target, time_column, limitation) in tasks.items():
        path = root / "models" / f"{task}_model.joblib"
        checks[task] = save_verified_pipeline(model, path, test[features])
        model_info[task] = {
            "artifact": str(path.relative_to(root)), "estimator": "RandomForestClassifier",
            "protocol": "lecture", "features": features,
            "numeric_features": [f for f in numeric if f in features],
            "categorical_features": [f for f in categorical if f in features],
            "input_dtypes": {f: str(train[f].dtype) for f in features},
            "output_classes": model.classes_.tolist(), "output_type": "string label",
            "train_rows": len(train), "test_rows": len(test),
            "train_period": [str(train[time_column].min().date()), str(train[time_column].max().date())],
            "test_period": [str(test[time_column].min().date()), str(test[time_column].max().date())],
            "preprocessing": "fitted median numeric imputer; most-frequent categorical imputer; one-hot encoder with unknown categories ignored",
            "limitation": limitation,
        }
    schema = {
        "risk_model_features": risk_features, "claim_model_features": claim_features,
        "risk_target": risk.TARGET, "claim_target": claims.TARGET,
        "risk_time_column": "visit_date", "claim_time_column": "billing_date",
        "split_strategy": "earliest approximately 80 percent train, latest approximately 20 percent test; complete cutoff day in test",
        "schema_version": 1,
        "export_policy": "Fixed course Random Forest models, fitted only on training partitions; no test-based winner selection or full-data refit.",
        "models": model_info,
        "claim_risk_input": "Observed risk_score assumed available at billing; no evaluated chain of predicted risk feeding claim inference.",
        "source_table_sha256": sha256(source_path),
    }
    output = root / "outputs"
    schema_path = output / "feature_schema.json"
    schema_path.write_text(json.dumps(schema, indent=2) + "\n")
    manifest = {"schema": "outputs/feature_schema.json", "schema_sha256": sha256(schema_path),
                "models": {task: {"path": model_info[task]["artifact"], **check} for task, check in checks.items()}}
    (output / "model_artifacts.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return schema, manifest
