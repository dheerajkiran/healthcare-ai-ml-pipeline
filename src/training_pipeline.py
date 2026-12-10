"""Lecture 67 entry point: train, evaluate, log, register, gate, and audit."""
import argparse
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("MPLCONFIGDIR", str(ROOT / ".runtime/matplotlib"))
os.environ.setdefault("XDG_CACHE_HOME", str(ROOT / ".runtime/cache"))
os.environ.setdefault("MPLBACKEND", "Agg")

from src.artifacts import save_verified_pipeline
from src.config import MODEL_CONFIG, get_config
from src.train import build_model_pipeline
from src.tracking import (log_model_run, predict_from_alias, promote_candidate,
                          register_candidate, verify_registered_predictions, write_results)
from src.utils import load_feature_schema, load_model_table, prepare_task, save_feature_schema_full


def run_pipeline(model_type, root=ROOT, uri=None, promote=True):
    root = Path(root)
    config = get_config(model_type)
    source, schema = load_model_table(root), load_feature_schema(root)
    (train, test), features = prepare_task(source, model_type, schema)
    print(f"{model_type}: {len(train):,} training / {len(test):,} future test rows", flush=True)
    pipeline = build_model_pipeline(config)
    pipeline.fit(train[features], train[config["target_column"]])
    local_check = save_verified_pipeline(pipeline, root / "models" / config["local_model_file"], test[features])
    save_feature_schema_full(MODEL_CONFIG, root)
    logged = log_model_run(model_type, pipeline, train, test, features, root,
                           experiment_name="healthcare-classification", origin="pipeline", uri=uri)
    candidate = register_candidate(logged, root)
    check = verify_registered_predictions(candidate, pipeline, test[features])
    result = promote_candidate(candidate, root, request_promotion=promote)
    result.update(local_roundtrip=local_check, registry_roundtrip=check)
    if result["promoted"]:
        result["smoke_test"] = predict_from_alias(model_type, test[features].head(5), root, uri)
    (root / "outputs/mlflow" / f"pipeline_{model_type}_lifecycle.json").write_text(json.dumps(result, indent=2) + "\n")
    write_results(root)
    print(f"{candidate['registered_model_name']} v{candidate['registered_version']}: "
          f"accuracy={logged['metrics']['accuracy']:.4f}; target recall={logged['metrics']['target_recall']:.4f}; "
          f"eligible={result['eligible']}; promoted={result['promoted']}", flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, choices=["risk", "claim", "both"])
    parser.add_argument("--tracking-uri", help="Explicit MLflow URI; default is project-root SQLite")
    parser.add_argument("--staging-only", action="store_true", help="Register without changing the production demo alias")
    args = parser.parse_args()
    for task in (["risk", "claim"] if args.model == "both" else [args.model]):
        run_pipeline(task, uri=args.tracking_uri, promote=not args.staging_only)


if __name__ == "__main__":
    main()
