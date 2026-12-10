"""Lectures 69–72: initialize local Git/DVC and track data/legacy exports."""
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]


def run(*arguments):
    result = subprocess.run(arguments, cwd=ROOT, text=True, capture_output=True, check=True)
    print(result.stdout.strip(), flush=True)
    return result.stdout


def main():
    if not (ROOT / ".git").exists():
        run("git", "init", "--initial-branch=main")
    if not (ROOT / ".dvc").exists():
        run(sys.executable, "-m", "dvc", "init")
    run(sys.executable, "-m", "dvc", "config", "core.analytics", "false")
    run(sys.executable, "-m", "dvc", "config", "--local", "core.site_cache_dir", str(ROOT / ".runtime/dvc-site-cache"))
    run(sys.executable, "-m", "dvc", "config", "cache.type", "copy")
    remote = ROOT.parent / "healthcare-dvc-storage"
    remote.mkdir(exist_ok=True)
    run(sys.executable, "-m", "dvc", "remote", "add", "--force", "--default", "localstore", str(remote))
    output = ROOT / "outputs/dvc"
    output.mkdir(parents=True, exist_ok=True)
    # Recreate lecture 71 once, before the pipeline owns individual model outputs.
    if not (ROOT / "dvc.yaml").exists() and not (output / "models_snapshot_example.txt").exists():
        run(sys.executable, "-m", "dvc", "add", "models")
        (output / "models_snapshot_example.txt").write_text((ROOT / "models.dvc").read_text())
        # Removes only metadata; the model files are preserved for pipeline ownership.
        run(sys.executable, "-m", "dvc", "remove", "models.dvc")
    for name in ("outputs/corrected/model_table_engineered.csv", "models/risk_model.joblib", "models/claim_model.joblib"):
        run(sys.executable, "-m", "dvc", "add", name)
    (output / "setup.json").write_text(json.dumps({"remote_name": "localstore", "remote_path": str(remote),
        "git_initialized": True, "cloud_storage": False,
        "note": "No Git commit, GitHub push, cloud bucket, or credential configuration was performed."}, indent=2) + "\n")


if __name__ == "__main__":
    main()
