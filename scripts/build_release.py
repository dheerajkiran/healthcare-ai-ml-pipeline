"""Verify the exact offline serving bundle before building an image or deploying it."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from api.schemas.claim_schema import CLAIM_EXAMPLE, ClaimPredictionRequest
from api.schemas.risk_schema import RISK_EXAMPLE, RiskPredictionRequest
from api.services.model_loader import ModelStore
from api.services.predictor import predict_result
from monitoring.baseline import BaselineStore
from monitoring.hashing import hash_input


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def build_release(root=ROOT, revision="uncommitted"):
    root = Path(root)
    store = ModelStore(root, source="local")
    store.load_all()
    if store.errors:
        raise ValueError(f"Serving models unavailable: {store.errors}")
    baseline_path = root / "outputs/monitoring/feature_baseline.json"
    baselines = BaselineStore(baseline_path)
    source = root / "outputs/corrected/model_table_engineered.csv"
    source_hash = digest(source)
    schema = json.loads((root / "outputs/feature_schema.json").read_text())
    paths = ["outputs/feature_schema.json", "outputs/dvc/feature_schema.json",
             "outputs/monitoring/feature_baseline.json", "outputs/corrected/model_table_engineered.csv"]
    models = {}
    for task, cls, example in [("risk", RiskPredictionRequest, RISK_EXAMPLE),
                                ("claim", ClaimPredictionRequest, CLAIM_EXAMPLE)]:
        loaded = store.get(task)
        if len(loaded.features) != (14 if task == "risk" else 18):
            raise ValueError("Unexpected serving feature count")
        if list(loaded.features) != schema[f"{task}_model_features"] or set(loaded.features) != set(cls.model_fields):
            raise ValueError("Request, schema, and fitted model contracts differ")
        if not loaded.training or loaded.training.get("source_sha256") != source_hash:
            raise ValueError("Serving model training data hash does not match restored data")
        baseline = baselines.get(task, loaded)
        if baseline is None or baseline["training"]["source_sha256"] != source_hash:
            raise ValueError("Missing matching training baseline; rebuild it before releasing")
        paths += [f"models/{task}_model_complete_pipeline.joblib", f"outputs/dvc/{task}/run.json"]
        result = predict_result(task, cls.model_validate(example).model_dump(), store)
        models[task] = {"name": loaded.name, "version": loaded.version, "source": loaded.source,
                        "run_id": loaded.run_id, "baseline_id": baseline["baseline_id"],
                        "features": list(loaded.features), "example_result": result.model_dump()}
    content = {"revision": revision, "files": {name: digest(root / name) for name in sorted(paths)}, "models": models}
    fingerprint = {**content, "models": {task: {key: value for key, value in row.items() if key != "example_result"}
                                        for task, row in models.items()}}
    return {"schema_version": 1, "verified_at": datetime.now(timezone.utc).isoformat(),
            **content, "bundle_sha256": hash_input(fingerprint),
            "scope": "Retrospective synthetic course models; release does not promote claim model in MLflow."}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--revision", default="uncommitted")
    parser.add_argument("--output", type=Path, default=ROOT / "outputs/deployment/release_manifest.json")
    args = parser.parse_args()
    result = build_release(revision=args.revision)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(f"Verified release {result['bundle_sha256'][:16]}: 14 risk / 18 claim features; baselines match.")


if __name__ == "__main__":
    main()
