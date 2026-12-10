"""Push and restore DVC assets into an isolated checkout without deleting originals."""
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

import yaml

ROOT = Path(__file__).resolve().parents[1]


def run(arguments, cwd=ROOT):
    result = subprocess.run(arguments, cwd=cwd, text=True, capture_output=True)
    if result.returncode:
        raise RuntimeError(f"Command failed: {arguments}\n{result.stdout}\n{result.stderr}")
    return result.stdout.strip()


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify():
    command = [sys.executable, "-m", "dvc"]
    # Supply the original venv on PATH for stage commands in repro checks.
    environment_path = str(Path(sys.executable).parent)
    os.environ["PATH"] = environment_path + os.pathsep + os.environ.get("PATH", "")
    pushed = run([*command, "push"])
    pointers = ["outputs/corrected/model_table_engineered.csv.dvc", "models/risk_model.joblib.dvc", "models/claim_model.joblib.dvc"]
    assets = ["outputs/corrected/model_table_engineered.csv", "models/risk_model.joblib", "models/claim_model.joblib"]
    pipeline = yaml.safe_load((ROOT / "dvc.yaml").read_text())
    for stage in pipeline["stages"].values():
        assets += stage.get("outs", [])
        assets += [next(iter(item)) if isinstance(item, dict) else item for item in stage.get("metrics", [])]
    remote = json.loads((ROOT / "outputs/dvc/setup.json").read_text())["remote_path"]
    with tempfile.TemporaryDirectory(prefix="dvc-restore-", dir=ROOT / ".runtime") as directory:
        checkout = Path(directory)
        run(["git", "init", "--initial-branch=main"], checkout)
        (checkout / ".dvc").mkdir()
        shutil.copy2(ROOT / ".dvc/config", checkout / ".dvc/config")
        for name in ["dvc.yaml", "dvc.lock", ".dvcignore", *pointers]:
            target = checkout / name
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(ROOT / name, target)
        # An absolute local override makes the fresh checkout independent of its path.
        run([*command, "remote", "modify", "--local", "localstore", "url", remote], checkout)
        pulled = run([*command, "pull"], checkout)
        comparisons = {name: {"sha256": digest(ROOT / name), "restored_sha256": digest(checkout / name)} for name in assets}
        assert all(value["sha256"] == value["restored_sha256"] for value in comparisons.values())
    status = run([*command, "status", "--json"])
    if json.loads(status):
        raise AssertionError(f"DVC reports changed stages: {status}")
    unchanged = run([*command, "repro"])
    if "Running stage" in unchanged:
        raise AssertionError("An unchanged repro unexpectedly retrained a model")
    result = {"push": pushed, "isolated_pull": pulled, "assets": comparisons,
              "status": json.loads(status), "unchanged_repro": unchanged, "source_files_deleted": False}
    (ROOT / "outputs/dvc/verification.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({"assets_restored": len(comparisons), "all_hashes_match": True, "status": result["status"]}), flush=True)
    return result


if __name__ == "__main__":
    verify()
