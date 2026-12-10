"""Fit monitoring baselines from the exact model's chronological training partition."""
import json
import argparse
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ.setdefault("MPLCONFIGDIR", str(ROOT / ".runtime/matplotlib"))
os.environ.setdefault("XDG_CACHE_HOME", str(ROOT / ".runtime/cache"))

from api.services.model_loader import ModelStore
from monitoring.baseline import fit_baseline
from src.artifacts import sha256
from src.utils import load_feature_schema, load_model_table, prepare_task


def build_baselines(root=ROOT, source_mode="both"):
    root = Path(root)
    source = load_model_table(root)
    schema = load_feature_schema(root)
    source_hash = sha256(root / "outputs/corrected/model_table_engineered.csv")
    schema_hash = sha256(root / "outputs/feature_schema.json")
    entries = []
    if source_mode not in ("both", "registry", "local"):
        raise ValueError("Expected both, registry, or local")
    for mode in (("registry", "local") if source_mode == "both" else (source_mode,)):
        store = ModelStore(root, source=mode)
        store.load_all()
        if store.errors:
            raise ValueError(f"Cannot build baseline: {mode} models unavailable: {store.errors}")
        for task, loaded in store.models.items():
            (train, test), features = prepare_task(source, task, schema)
            training = loaded.training or {}
            if training.get("source_sha256") != source_hash:
                raise ValueError("Baseline data differs from the model's recorded training source")
            if mode == "registry":
                if (training.get("schema_sha256") != schema_hash
                        or int(training.get("train_rows", -1)) != len(train)
                        or training.get("sort_column") != schema[f"{task}_time_column"]
                        or training.get("split_strategy") != "chronological_complete_cutoff_day_in_test"):
                    raise ValueError("Registry training contract differs from baseline preparation")
            if tuple(features) != loaded.features:
                raise ValueError("Model and training feature order differ")
            column = schema[f"{task}_time_column"]
            provenance = {"source_sha256": source_hash, "schema_sha256": schema_hash,
                "train_rows": len(train), "test_rows_excluded": len(test), "time_column": column,
                "train_period": [str(train[column].min().date()), str(train[column].max().date())],
                "test_period_excluded": [str(test[column].min().date()), str(test[column].max().date())],
                "split_strategy": "chronological_complete_cutoff_day_in_test",
                "features_are_retrospective_synthetic_course_data": True}
            entries.append(fit_baseline(task, loaded, train, provenance))
    output = root / "outputs/monitoring/feature_baseline.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(".tmp")
    temporary.write_text(json.dumps({"schema_version": 1, "models": entries}, indent=2, allow_nan=False) + "\n")
    temporary.replace(output)
    return entries


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", choices=["both", "registry", "local"], default="both")
    args = parser.parse_args()
    for entry in build_baselines(source_mode=args.source):
        print(f"{entry['task']} {entry['model_source']} v{entry['model_version']}: "
              f"{entry['training']['train_rows']} training rows, baseline {entry['baseline_id'][:12]}")
