"""Real registry/model round trips and promotion/audit behavior."""
import json
from pathlib import Path
from types import SimpleNamespace

import joblib
import mlflow
import mlflow.pyfunc
import mlflow.sklearn
import numpy as np
import pandas as pd
import pytest

from src import tracking
from src.artifacts import sha256
from src.config import get_config
from src.course import ROOT
from src.evaluate import evaluate_model, is_eligible_for_production
from src.train import build_model_pipeline
from src.utils import hash_input, load_feature_schema, load_model_table, prepare_task


@pytest.mark.parametrize("accuracy,recall,expected", [
    (.55, .70, True), (.54, .99, False), (.99, .69, False),
    (None, .99, False), (.99, None, False), (float("nan"), .99, False),
    (.99, float("inf"), False), (1.01, .99, False),
])
def test_course_gate_requires_both_valid_metrics(accuracy, recall, expected):
    assert is_eligible_for_production(accuracy, recall, .55, .70) is expected


@pytest.mark.parametrize("passed,requested", [(False, True), (True, False), (True, True)])
def test_promotion_reads_stored_metrics_and_preserves_prior_alias(monkeypatch, tmp_path, passed, requested):
    class Client:
        def __init__(self):
            self.production = "4"

        def get_registered_model(self, name):
            return SimpleNamespace(aliases={"production": self.production})

        def get_model_version(self, name, number):
            return SimpleNamespace(run_id="run-9", version=str(number))

        def get_run(self, run_id):
            return SimpleNamespace(info=SimpleNamespace(status="FINISHED"), data=SimpleNamespace(
                metrics={"accuracy": .95, "target_recall": .9 if passed else .1}, tags={"task": "risk"}))

        def set_model_version_tag(self, *args):
            pass

        def set_registered_model_alias(self, name, alias, number):
            assert alias == "production"
            self.production = number

    client = Client()
    monkeypatch.setattr(tracking, "configure_tracking", lambda *args: client)
    # Forged candidate metrics must not override persisted MLflow run metrics.
    candidate = {"task": "risk", "tracking_uri": "unused", "run_id": "run-9", "origin": "test",
        "registered_model_name": "HealthcareRiskRFModel", "registered_version": "9",
        "metrics": {"accuracy": 1.0, "target_recall": 1.0}}
    result = tracking.promote_candidate(candidate, tmp_path, request_promotion=requested)
    expected = "9" if passed and requested else "4"
    assert client.production == result["production_version_after"] == expected
    assert result["production_version_before"] == "4"
    assert result["eligible"] is passed
    assert result["promoted"] is (passed and requested)


def test_hash_is_canonical_for_order_nulls_and_numpy_values():
    assert hash_input({"age": np.int64(52), "value": np.nan}) == hash_input({"value": None, "age": 52})
    assert hash_input({"age": 52}) != hash_input({"age": 53})
    assert len(hash_input({"city": "Pune"})) == 64


def test_modular_training_preprocessor_is_fitted_only_on_training_data():
    config = get_config("risk")
    config["input_features"] = ["age", "city"]
    config["numeric_features"], config["categorical_features"] = ["age"], ["city"]
    config["params"]["n_estimators"] = 5
    pipeline = build_model_pipeline(config)
    train = pd.DataFrame({"age": [10., 20., np.nan, 30.], "city": ["A", "A", "B", np.nan]})
    pipeline.fit(train, ["Low", "High", "Medium", "High"])
    test = pd.DataFrame({"age": [10000., np.nan], "city": ["NEW", "A"]})
    assert len(pipeline.predict(test)) == 2
    assert pipeline.named_steps["preprocessor"].named_transformers_["num"].named_steps["imputer"].statistics_[0] == 20
    assert "NEW" not in pipeline.named_steps["preprocessor"].named_transformers_["cat"].named_steps["onehot"].categories_[0]
    assert get_config("risk")["params"]["n_estimators"] == 200  # no shared-config mutation


@pytest.mark.parametrize("task", ["risk", "claim"])
def test_real_pipeline_registry_versions_metrics_signatures_and_contracts(task):
    client = tracking.configure_tracking(ROOT)
    directory = ROOT / "outputs/mlflow"
    result = json.loads((directory / f"pipeline_{task}_lifecycle.json").read_text())
    config = get_config(task)
    run = client.get_run(result["run_id"])
    assert run.info.status == "FINISHED"
    assert run.data.tags["feature_protocol"] == "retrospective_course"
    assert run.data.params["n_estimators"] == "200"
    assert run.data.params["max_depth"] == "8"
    assert run.data.params["source_sha256"] == sha256(ROOT / "outputs/corrected/model_table_engineered.csv")
    source, schema = load_model_table(ROOT), load_feature_schema(ROOT)
    (train, test), features = prepare_task(source, task, schema)
    model = joblib.load(ROOT / "models" / config["local_model_file"])
    registered = mlflow.sklearn.load_model(f"models:/{result['registered_model_name']}/{result['registered_version']}")
    np.testing.assert_array_equal(model.predict(test[features]), registered.predict(test[features]))
    metrics = evaluate_model(test[config["target_column"]], model.predict(test[features]), config["positive_label_for_recall"])
    for name, value in metrics.items():
        assert run.data.metrics[name] == pytest.approx(value)
    assert train[config["sort_column"]].max() < test[config["sort_column"]].min()
    assert result["registry_roundtrip"]["rows_checked"] == len(test)
    assert result["local_roundtrip"]["predictions_equal"]
    assert list(model.feature_names_in_) == features
    model_info = mlflow.models.get_model_info(result["model_uri"])
    assert model_info.signature.inputs.input_names() == features
    sample = test[features].head(3).copy()
    for column in sample.select_dtypes(include="number").columns:
        sample[column] = sample[column].astype(float)
    pyfunc = mlflow.pyfunc.load_model(result["model_uri"])
    np.testing.assert_array_equal(pyfunc.predict(sample), model.predict(sample))
    version = client.get_model_version(result["registered_model_name"], result["registered_version"])
    assert version.run_id == result["run_id"]
    if task == "risk":
        assert result["eligible"] and result["promoted"]
        assert str(tracking.get_alias_version(client, result["registered_model_name"]).version) == result["registered_version"]
    else:
        assert not result["eligible"] and not result["promoted"]
        assert result["production_version_before"] == result["production_version_after"]


def test_saved_experiment_logs_actual_claim_parameters_without_retraining():
    client = tracking.configure_tracking(ROOT)
    saved = json.loads((ROOT / "outputs/mlflow/saved_claim.json").read_text())
    run = client.get_run(saved["run_id"])
    assert run.data.tags["origin"] == "saved"
    assert run.data.params["n_estimators"] == "250"
    assert run.data.params["max_depth"] == "14"
    assert run.data.params["class_weight"] == "balanced"
    pipeline_run = json.loads((ROOT / "outputs/mlflow/pipeline_claim.json").read_text())
    assert client.get_run(pipeline_run["run_id"]).data.params["n_estimators"] == "200"


def test_audit_prediction_hash_and_version_match_the_actual_input(tmp_path):
    client = tracking.configure_tracking(ROOT)
    current = tracking.get_alias_version(client, "HealthcareRiskRFModel")
    source, schema = load_model_table(ROOT), load_feature_schema(ROOT)
    (_, test), features = prepare_task(source, "risk", schema)
    sample = test[features].head(2)
    # Log to tmp_path while reading the real local registry.
    prediction = tracking.predict_from_alias("risk", sample, tmp_path, uri=tracking.tracking_uri(ROOT))
    assert prediction["version"] == str(current.version)
    assert prediction["run_id"] == current.run_id
    immutable = mlflow.sklearn.load_model(f"models:/HealthcareRiskRFModel/{current.version}")
    assert prediction["predictions"] == immutable.predict(sample).tolist()
    records = [json.loads(line) for line in (tmp_path / "logs/predictions.log").read_text().splitlines()]
    assert len(records) == len(sample)
    for payload, value, record in zip(sample.to_dict(orient="records"), prediction["predictions"], records):
        assert record["input_hash"] == hash_input(payload)
        assert record["prediction"] == value
        assert record["model_version"] == str(current.version)
        assert not {"input", "payload", "age", "patient_id"} & record.keys()
