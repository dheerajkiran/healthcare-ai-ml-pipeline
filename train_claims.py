"""Reproduce lectures 45–52: claim comparisons and verified RF/schema exports."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent
os.environ.setdefault("MPLCONFIGDIR", str(ROOT / ".runtime/matplotlib"))
os.environ.setdefault("XDG_CACHE_HOME", str(ROOT / ".runtime/cache"))
os.environ.setdefault("MPLBACKEND", "Agg")

from src.claims import run_all
from src.artifacts import export_course_models

if __name__ == "__main__":
    runs = run_all()
    _, manifest = export_course_models(runs["lecture"])
    for task, check in manifest["models"].items():
        print(f"Saved {check['path']}: {check['rows_checked']:,} round-trip predictions matched", flush=True)
    print("Saved outputs/feature_schema.json and outputs/model_artifacts.json", flush=True)
