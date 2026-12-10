"""Audit identity, privacy, fixed-bin PSI, and monitoring failure paths."""
import asyncio
from dataclasses import replace
from datetime import datetime, timezone
import json
from types import SimpleNamespace
from uuid import uuid4

from fastapi import BackgroundTasks
from fastapi.testclient import TestClient
import numpy as np
import pandas as pd
import pytest

from api.main import create_app
from api.schemas.risk_schema import RISK_EXAMPLE, RiskPredictionRequest
from api.services.model_loader import LoadedModel, ModelStore
from api.services.predictor import predict_and_schedule
from monitoring.baseline import BaselineStore, bin_index, fit_baseline, fit_feature, identity
from monitoring.drift_monitor import calculate_psi, interpret_psi, run_psi_monitor
from monitoring.logger import PredictionLogger
from src.course import ROOT
from src.utils import hash_input


@pytest.fixture
def monitored(tmp_path):
    loaded = LoadedModel(None, tuple(RISK_EXAMPLE), "test-risk", "7", "mlflow_registry", "production", "run7")
    train = pd.DataFrame({"age": np.arange(20, 120), "length_of_stay_hours": np.arange(100)})
    baseline = fit_baseline("risk", loaded, train, {"train_rows": 100})
    path = tmp_path / "baseline.json"
    path.write_text(json.dumps({"models": [baseline]}))
    events = PredictionLogger(tmp_path, baseline_path=path)
    yield events, loaded, baseline
    events.close()


def log_sample(events, loaded, value=48.0, event_id=None):
    result = {"prediction_id": event_id or str(uuid4()), "prediction": "Medium", "confidence": .7}
    events.record("risk", loaded, {**RISK_EXAMPLE, "length_of_stay_hours": value}, result,
                  datetime.now(timezone.utc).isoformat())
    return result


def test_psi_matches_hand_formula_and_equal_distributions_are_zero():
    expected, actual = np.array([.2, .5, .3]), np.array([.4, .3, .3])
    assert calculate_psi(expected, actual) == pytest.approx(np.sum((actual - expected) * np.log(actual / expected)))
    assert calculate_psi(expected, expected) == 0
    assert np.isfinite(calculate_psi([1, 0], [0, 1]))


@pytest.mark.parametrize("expected,actual", [([1], [.5, .5]), ([0, 0], [0, 1]),
    ([-.1, 1.1], [.5, .5]), ([float('nan'), 1], [.5, .5]), ([[1]], [[1]])])
def test_invalid_psi_distributions_are_rejected(expected, actual):
    with pytest.raises(ValueError):
        calculate_psi(expected, actual)


@pytest.mark.parametrize("value,label", [(0, "stable"), (.099, "stable"), (.1, "moderate_drift"),
    (.199, "moderate_drift"), (.2, "significant_drift")])
def test_course_threshold_boundaries(value, label):
    assert interpret_psi(value) == label


def test_fixed_bins_retain_outliers_missing_and_constant_feature_shifts():
    spec = fit_feature([1, 2, 3, None])
    assert bin_index(-10000, spec) == 0
    assert bin_index(10000, spec) == spec["missing_bin"] - 1
    assert bin_index(None, spec) == bin_index(float("nan"), spec) == spec["missing_bin"]
    assert sum(spec["expected_counts"]) == 4
    constant = fit_feature([10.] * 100)
    assert len({bin_index(0, constant), bin_index(10, constant), bin_index(20, constant)}) == 3
    with pytest.raises(ValueError):
        fit_feature([None, None])
    with pytest.raises(ValueError):
        bin_index(float("inf"), spec)


def test_logger_writes_canonical_hash_and_bins_without_raw_payload(monitored):
    events, loaded, baseline = monitored
    result = log_sample(events, loaded)
    audit = json.loads((events.log_dir / "audit.jsonl").read_text())
    features = json.loads((events.log_dir / "features.jsonl").read_text())
    assert audit["input_hash"] == hash_input(RISK_EXAMPLE)
    assert audit["input_hash"] == hash_input(dict(reversed(list(RISK_EXAMPLE.items()))))
    assert audit["prediction_id"] == features["prediction_id"] == result["prediction_id"]
    assert audit["model_version"] == "7" and audit["run_id"] == "run7"
    assert datetime.fromisoformat(audit["timestamp"]).utcoffset().total_seconds() == 0
    assert features["baseline_id"] == baseline["baseline_id"]
    assert all(type(value) is int for value in features["feature_bins"].values())
    assert "input_data" not in audit and "input_data" not in features
    assert not any(value in (events.log_dir / "audit.jsonl").read_text() for value in ["Bangalore", "CareOne"])


def test_empty_and_small_windows_do_not_claim_no_drift(monitored):
    events, loaded, _ = monitored
    empty = run_psi_monitor(events, "risk", loaded)
    assert empty["status"] == "insufficient_data" and empty["psi"] is None
    for _ in range(9):
        log_sample(events, loaded)
    result = run_psi_monitor(events, "risk", loaded)
    assert result["records_used"] == 9 and result["psi"] is None


def test_monitor_detects_shift_and_limits_window(monitored):
    events, loaded, _ = monitored
    for value in range(100):
        log_sample(events, loaded, value)
    stable = run_psi_monitor(events, "risk", loaded)
    assert stable["status"] == "stable" and stable["psi"] == pytest.approx(0)
    for _ in range(10):
        log_sample(events, loaded, 100000)
    shifted = run_psi_monitor(events, "risk", loaded, window_size=10)
    assert shifted["records_used"] == 10 and shifted["status"] == "significant_drift"
    assert shifted["automatic_retraining"] is False


def test_monitor_filters_versions_baselines_duplicates_and_corrupt_lines(monitored):
    events, loaded, _ = monitored
    result = log_sample(events, loaded)
    path = events.log_dir / "features.jsonl"
    entry = json.loads(path.read_text())
    bad_version = {**entry, "model_version": "8", "prediction_id": "other-version"}
    bad_baseline = {**entry, "baseline_id": "old", "prediction_id": "other-baseline"}
    bad_task = {**entry, "task": "claim", "prediction_id": "other-task"}
    bad_bin = {**entry, "prediction_id": "bad-bin", "feature_bins": {"length_of_stay_hours": 999}}
    with path.open("a") as stream:
        for row in [entry, bad_version, bad_baseline, bad_task, bad_bin, [], {"input_hash": "legacy"}]:
            stream.write(json.dumps(row) + "\n")
        stream.write('{"partial":')
    report = run_psi_monitor(events, "risk", loaded)
    assert report["records_used"] == 1
    assert report["skipped"] == {"duplicate": 1, "other_model_or_baseline": 4, "invalid_bin": 1, "malformed": 2}
    assert report["psi"] is None


def test_missing_or_stale_baseline_does_not_prevent_audit(monitored):
    events, loaded, _ = monitored
    other = replace(loaded, version="8")
    log_sample(events, other)
    assert (events.log_dir / "audit.jsonl").is_file()
    assert not (events.log_dir / "features.jsonl").exists()
    assert events.diagnostics()["predictions_without_baseline"] == 1
    assert run_psi_monitor(events, "risk", other)["status"] == "baseline_unavailable"


def test_corrupt_baseline_is_rejected(monitored, tmp_path):
    _, _, baseline = monitored
    baseline["features"]["age"]["expected_distribution"][0] = .99
    path = tmp_path / "corrupt.json"
    path.write_text(json.dumps({"models": [baseline]}))
    assert BaselineStore(path).error == "baseline_unavailable"


def test_rotation_retains_bounded_files_without_duplicate_handlers(monitored):
    events, loaded, _ = monitored
    events.max_bytes, events.backups = 2000, 2
    for _ in range(40):
        log_sample(events, loaded)
    paths = list(events.log_dir.glob("features.jsonl*"))
    assert len(paths) == 3
    assert len(events.handlers) == 2
    assert events.written == {"audit": 40, "features": 40}
    report = run_psi_monitor(events, "risk", loaded)
    assert report["records_used"] < 40 and report["skipped"]["duplicate"] == 0


def test_background_work_is_scheduled_after_prediction(monkeypatch, monitored):
    import api.services.predictor as predictor
    from api.schemas.response import PredictionResponse
    events, loaded, _ = monitored
    store = SimpleNamespace(get=lambda task: loaded)
    request = SimpleNamespace(app=SimpleNamespace(state=SimpleNamespace(models=store, events=events)))
    monkeypatch.setattr(predictor, "predict_result", lambda *args: PredictionResponse(
        prediction="Medium", confidence=.7, model_name=loaded.name, model_version=loaded.version))
    tasks = BackgroundTasks()
    response = predict_and_schedule("risk", RISK_EXAMPLE, request, tasks)
    assert response.prediction_id and events.written["audit"] == 0
    asyncio.run(tasks())
    assert events.written["audit"] == 1


def test_registry_resolves_once_and_loads_numeric_versions(tmp_path, monkeypatch):
    import mlflow.sklearn
    import src.tracking as tracking
    from api.schemas.claim_schema import ClaimPredictionRequest
    expected = {"risk": list(RiskPredictionRequest.model_fields), "claim": list(ClaimPredictionRequest.model_fields)}
    schema = tmp_path / "outputs/feature_schema.json"
    schema.parent.mkdir(parents=True)
    schema.write_text(json.dumps({f"{task}_model_features": fields for task, fields in expected.items()}))
    (tmp_path / "mlflow.db").touch()
    lookups, loads = [], []
    def resolve(client, name, alias):
        lookups.append((name, alias))
        return SimpleNamespace(version=42, run_id="risk" if "Risk" in name else "claim")
    def load(uri):
        loads.append(uri)
        task = "risk" if "Risk" in uri else "claim"
        return SimpleNamespace(feature_names_in_=expected[task],
            classes_=["High", "Low", "Medium"] if task == "risk" else ["Paid", "Pending", "Rejected"])
    client = SimpleNamespace(get_run=lambda run: SimpleNamespace(info=SimpleNamespace(status="FINISHED"),
        data=SimpleNamespace(tags={"task": run}, params={})))
    monkeypatch.setattr(tracking, "configure_tracking", lambda *args: client)
    monkeypatch.setattr(tracking, "get_alias_version", resolve)
    monkeypatch.setattr(mlflow.sklearn, "load_model", load)
    store = ModelStore(tmp_path, source="registry")
    store.load_all()
    store.load_all()
    assert not store.errors
    assert len(lookups) == len(loads) == 2
    assert {alias for _, alias in lookups} == {"production", "staging"}
    assert all(uri.endswith("/42") and "@" not in uri for uri in loads)
    assert store.get("risk").version == "42"


def test_registry_failure_never_silently_falls_back_to_local(tmp_path):
    store = ModelStore(tmp_path, source="registry")
    store.load_all()
    assert len(store.errors) == 2 and not store.models


@pytest.fixture(scope="module")
def real_store():
    store = ModelStore(ROOT, source="registry")
    store.load_all()
    assert not store.errors
    return store


def test_real_registry_api_audit_and_monitoring_contract(tmp_path, real_store):
    events = PredictionLogger(ROOT, log_dir=tmp_path)
    with TestClient(create_app(real_store, events)) as client:
        assert client.get("/monitoring/status").json()["models"]["risk"]["baseline_ready"]
        for _ in range(10):
            response = client.post("/predict/risk", json=RISK_EXAMPLE)
            assert response.status_code == 200
        body = response.json()
        loaded = real_store.get("risk")
        assert body["model_source"] == "mlflow_registry"
        assert body["model_version"] == loaded.version and body["model_alias"] == "production"
        row = json.loads((tmp_path / "audit.jsonl").read_text().splitlines()[-1])
        assert row["prediction_id"] == body["prediction_id"] and row["model_version"] == loaded.version
        assert row["input_hash"] == hash_input(RiskPredictionRequest.model_validate(RISK_EXAMPLE).model_dump())
        result = client.get("/monitoring/psi").json()
        assert result["records_used"] == 10 and np.isfinite(result["psi"])
        assert result["automatic_retraining"] is False
        assert client.get("/monitoring/psi?feature=patient_id").status_code == 422
        assert client.get("/monitoring/psi?min_records=9").status_code == 422
        assert client.get("/monitoring/psi?min_records=50&window_size=10").status_code == 422
        assert client.get("/monitoring/psi?model=unknown").status_code == 422


def test_logging_failure_keeps_prediction_successful_and_is_visible(tmp_path, real_store, monkeypatch):
    events = PredictionLogger(ROOT, log_dir=tmp_path)
    def fail(*args):
        raise OSError("Disk unavailable")
    monkeypatch.setattr(events, "_write", fail)
    with TestClient(create_app(real_store, events)) as client:
        assert client.post("/predict/risk", json=RISK_EXAMPLE).status_code == 200
        assert client.get("/monitoring/status").json()["write_failures"] == {"audit": 1, "features": 1}


def test_saved_baselines_use_only_matching_training_rows(real_store):
    from src.utils import load_feature_schema, load_model_table, prepare_task
    from src.artifacts import sha256
    baseline_store = BaselineStore(ROOT / "outputs/monitoring/feature_baseline.json")
    source, schema = load_model_table(), load_feature_schema()
    for task, loaded in real_store.models.items():
        entry = baseline_store.get(task, loaded)
        (train, test), _ = prepare_task(source, task, schema)
        assert entry["training"]["train_rows"] == len(train)
        assert entry["training"]["source_sha256"] == sha256(ROOT / "outputs/corrected/model_table_engineered.csv")
        assert len(train) < len(source) and len(test) > 0
        for name, spec in entry["features"].items():
            assert spec == fit_feature(train[name])
