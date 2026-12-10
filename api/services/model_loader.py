"""Resolve trusted models once; serve and audit the same immutable version."""
from dataclasses import dataclass
import hashlib
import json
import logging
import os
from pathlib import Path

import joblib

ROOT = Path(__file__).resolve().parents[2]
logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class LoadedModel:
    pipeline: object
    features: tuple[str, ...]
    name: str
    version: str
    source: str = "local_joblib"
    alias: str | None = None
    run_id: str | None = None
    training: dict | None = None


class ModelStore:
    def __init__(self, root=ROOT, source="local"):
        if source not in ("local", "registry"):
            raise ValueError("MODEL_SOURCE must be local or registry")
        self.root = Path(root)
        self.source = source
        self.models = {}
        self.errors = {}

    def load_all(self):
        for task in ("risk", "claim"):
            if task in self.models:
                continue
            try:
                schema_path = self.root / "outputs/dvc/feature_schema.json"
                if not schema_path.exists():
                    schema_path = self.root / "outputs/feature_schema.json"
                schema = json.loads(schema_path.read_text())
                expected = schema[f"{task}_model_features"]
                if self.source == "registry":
                    self.models[task] = self._load_registry(task, expected)
                    self.errors.pop(task, None)
                    continue
                path = self.root / "models" / f"{task}_model_complete_pipeline.joblib"
                digest = hashlib.sha256(path.read_bytes()).hexdigest()
                receipt_path = self.root / f"outputs/dvc/{task}/run.json"
                if receipt_path.exists():
                    expected_digest = json.loads(receipt_path.read_text())["model_sha256"]
                else:
                    receipt = json.loads((self.root / f"outputs/mlflow/pipeline_{task}_lifecycle.json").read_text())
                    expected_digest = receipt["local_roundtrip"]["sha256"]
                if expected_digest != digest:
                    raise ValueError("Pipeline differs from its verified training receipt")
                pipeline = joblib.load(path)
                if list(pipeline.feature_names_in_) != expected:
                    raise ValueError("Pipeline input features differ from the feature schema")
                expected_labels = {"High", "Low", "Medium"} if task == "risk" else {"Paid", "Pending", "Rejected"}
                if set(pipeline.classes_) != expected_labels:
                    raise ValueError("Unexpected model classes")
                training = json.loads(receipt_path.read_text()) if receipt_path.exists() else None
                self.models[task] = LoadedModel(pipeline, tuple(expected), f"Healthcare{task.title()}RFModel",
                    f"sha256:{digest[:12]}", run_id=training.get("run_id") if training else None, training=training)
                self.errors.pop(task, None)
            except Exception as error:
                self.errors[task] = type(error).__name__
                logger.warning("%s model unavailable: %s", task, type(error).__name__)

    def _load_registry(self, task, expected):
        os.environ.setdefault("MLFLOW_ENABLE_TELEMETRY", "false")
        os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
        import mlflow.sklearn
        from src.config import get_config
        from src.tracking import configure_tracking, get_alias_version

        # The registry DB and trusted artifacts are local to this project.
        if not (self.root / "mlflow.db").is_file():
            raise FileNotFoundError("Local registry database is missing")
        client = configure_tracking(self.root)
        name = get_config(task)["registered_model_name"]
        alias = "production" if task == "risk" else "staging"
        current = get_alias_version(client, name, alias)
        if current is None:
            raise ValueError("Requested model alias is unavailable")
        number = str(current.version)
        pipeline = mlflow.sklearn.load_model(f"models:/{name}/{number}")
        expected_labels = {"High", "Low", "Medium"} if task == "risk" else {"Paid", "Pending", "Rejected"}
        if list(pipeline.feature_names_in_) != expected or set(pipeline.classes_) != expected_labels:
            raise ValueError("Registry model differs from the serving contract")
        run = client.get_run(current.run_id)
        if run.info.status != "FINISHED" or run.data.tags.get("task") != task:
            raise ValueError("Registry model requires a finished matching-task training run")
        return LoadedModel(pipeline, tuple(expected), name, number, "mlflow_registry", alias,
                           current.run_id, dict(run.data.params))

    def get(self, task):
        if task not in self.models:
            raise ModelUnavailable(task)
        return self.models[task]


class ModelUnavailable(RuntimeError):
    pass
