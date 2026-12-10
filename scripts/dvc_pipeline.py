"""Lectures 73–77: disjoint DVC outputs around the existing MLflow workflow."""
import argparse
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ.setdefault("MPLCONFIGDIR", str(ROOT / ".runtime/matplotlib"))
os.environ.setdefault("XDG_CACHE_HOME", str(ROOT / ".runtime/cache"))
os.environ.setdefault("MPLBACKEND", "Agg")

from src.artifacts import sha256
from src.config import MODEL_CONFIG
from src.utils import load_feature_schema


def prepare_schema():
    schema = load_feature_schema(ROOT)
    path = ROOT / "outputs/dvc/feature_schema.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    # The one schema stage owns this shared output; model stages never write it.
    result = {key: schema[key] for key in ("risk_model_features", "claim_model_features", "risk_target",
        "claim_target", "risk_time_column", "claim_time_column", "split_strategy")}
    result["pipeline_config"] = MODEL_CONFIG
    path.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")


def train(task):
    from src.training_pipeline import run_pipeline
    contract = ROOT / "outputs/dvc/feature_schema.json"
    if not contract.exists():
        raise FileNotFoundError("Run the DVC prepare_schema stage first")
    expected = json.loads(contract.read_text())["pipeline_config"][task]
    if expected != MODEL_CONFIG[task]:
        raise ValueError("DVC feature contract is stale")
    result = run_pipeline(task)
    output = ROOT / "outputs/dvc" / task
    output.mkdir(parents=True, exist_ok=True)
    (output / "metrics.json").write_text(json.dumps(result["metrics"], indent=2, sort_keys=True) + "\n")
    receipt = {"task": task, "run_id": result["run_id"], "registered_version": result["registered_version"],
        "eligible": result["eligible"], "promoted": result["promoted"],
        "source_sha256": result["provenance"]["source_sha256"], "contract_sha256": sha256(contract),
        "model_sha256": result["local_roundtrip"]["sha256"]}
    (output / "run.json").write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["schema", "train"])
    parser.add_argument("--model", choices=["risk", "claim"])
    args = parser.parse_args()
    if args.action == "schema":
        prepare_schema()
    elif args.model:
        train(args.model)
    else:
        parser.error("train requires --model")
