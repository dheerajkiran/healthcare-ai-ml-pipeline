"""DVC ownership, lockfile, remote restore, and clean reproduction contracts."""
import hashlib
import json
import subprocess
import sys

import yaml

from src.course import ROOT


def test_dvc_dataset_pointer_matches_exact_data_bytes():
    path = ROOT / "outputs/corrected/model_table_engineered.csv"
    pointer = yaml.safe_load(path.with_suffix(".csv.dvc").read_text())
    assert pointer["outs"][0]["md5"] == hashlib.md5(path.read_bytes()).hexdigest()
    assert pointer["outs"][0]["size"] == path.stat().st_size


def test_dvc_stage_outputs_are_disjoint_and_models_are_pipeline_owned():
    pipeline = yaml.safe_load((ROOT / "dvc.yaml").read_text())["stages"]
    assert set(pipeline) == {"prepare_schema", "train_risk", "train_claim"}
    owners = {}
    for stage_name, stage in pipeline.items():
        paths = stage.get("outs", []) + [next(iter(item)) for item in stage.get("metrics", [])]
        for path in paths:
            assert path not in owners
            owners[path] = stage_name
    assert owners["models/risk_model_complete_pipeline.joblib"] == "train_risk"
    assert owners["models/claim_model_complete_pipeline.joblib"] == "train_claim"
    assert not (ROOT / "models.dvc").exists()
    assert (ROOT / "outputs/dvc/models_snapshot_example.txt").exists()


def test_dvc_lock_and_metrics_match_current_models_and_data():
    lock = yaml.safe_load((ROOT / "dvc.lock").read_text())["stages"]
    for task in ("risk", "claim"):
        outs = lock[f"train_{task}"]["outs"]
        model_path = f"models/{task}_model_complete_pipeline.joblib"
        record = next(item for item in outs if item["path"] == model_path)
        assert record["md5"] == hashlib.md5((ROOT / model_path).read_bytes()).hexdigest()
        receipt = json.loads((ROOT / f"outputs/dvc/{task}/run.json").read_text())
        assert receipt["model_sha256"] == hashlib.sha256((ROOT / model_path).read_bytes()).hexdigest()
        metrics = json.loads((ROOT / f"outputs/dvc/{task}/metrics.json").read_text())
        assert metrics["accuracy"] > .45
        assert receipt["promoted"] is (task == "risk")


def test_dvc_is_up_to_date_and_remote_restore_was_verified():
    result = subprocess.run([sys.executable, "-m", "dvc", "status", "--json"], cwd=ROOT,
                            text=True, capture_output=True, check=True, timeout=90)
    assert json.loads(result.stdout) == {}
    verification = json.loads((ROOT / "outputs/dvc/verification.json").read_text())
    assert verification["status"] == {}
    assert not verification["source_files_deleted"]
    assert "Running stage" not in verification["unchanged_repro"]
    assert len(verification["assets"]) >= 8
    assert all(item["sha256"] == item["restored_sha256"] for item in verification["assets"].values())
