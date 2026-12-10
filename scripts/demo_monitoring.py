"""Exercise real registry predictions in isolated logs, then compare stable and shifted LOS."""
import json
import os
from pathlib import Path
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ.setdefault("MPLCONFIGDIR", str(ROOT / ".runtime/matplotlib"))
os.environ.setdefault("XDG_CACHE_HOME", str(ROOT / ".runtime/cache"))
os.environ.setdefault("MPLBACKEND", "Agg")

from fastapi.testclient import TestClient
import matplotlib.pyplot as plt
import numpy as np

from api.main import create_app
from api.schemas.risk_schema import RISK_EXAMPLE
from api.services.model_loader import ModelStore
from monitoring.logger import PredictionLogger
from src.utils import load_feature_schema, load_model_table, prepare_task


def main():
    output = ROOT / "outputs/monitoring"
    output.mkdir(parents=True, exist_ok=True)
    store = ModelStore(ROOT, source="registry")
    store.load_all()
    if store.errors:
        raise ValueError(store.errors)
    (train, _), _ = prepare_task(load_model_table(), "risk", load_feature_schema())
    sample = np.quantile(train.length_of_stay_hours.dropna(), (np.arange(100) + .5) / 100)
    with tempfile.TemporaryDirectory(prefix="healthcare-psi-demo-") as directory:
        events = PredictionLogger(ROOT, log_dir=directory)
        with TestClient(create_app(store, events)) as client:
            empty = client.get("/monitoring/psi").json()
            assert empty["status"] == "insufficient_data"
            for value in sample:
                response = client.post("/predict/risk", json={**RISK_EXAMPLE, "length_of_stay_hours": float(value)})
                response.raise_for_status()
            stable = client.get("/monitoring/psi?window_size=100").json()
            assert stable["status"] == "stable"
            for _ in range(20):
                client.post("/predict/risk", json={**RISK_EXAMPLE, "length_of_stay_hours": 10000}).raise_for_status()
            shifted = client.get("/monitoring/psi?window_size=20").json()
            assert shifted["status"] == "significant_drift"
            assert not shifted["automatic_retraining"]
            first_audit = json.loads((Path(directory) / "audit.jsonl").read_text().splitlines()[0])
            first_bins = json.loads((Path(directory) / "features.jsonl").read_text().splitlines()[0])
    report = {"scope": "Isolated synthetic API demonstration, not operational patient traffic",
              "method": "100 LOS quantile midpoints from training, followed by 20 synthetic LOS=10000 requests",
              "empty": empty, "stable": stable, "shifted": shifted,
              "audit_example": first_audit, "feature_bins_example": first_bins}
    (output / "demo_results.json").write_text(json.dumps(report, indent=2) + "\n")
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.4), sharey=True)
    for ax, (name, result) in zip(axes, [("Training-like input", stable), ("Shifted input", shifted)]):
        positions = np.arange(len(result["actual_distribution"]))
        ax.bar(positions - .2, result["expected_distribution"], width=.4, label="Training baseline", color="#537A94")
        ax.bar(positions + .2, result["actual_distribution"], width=.4, label="API requests", color="#D18A43")
        ax.set(title=f"{name} · PSI {result['psi']:.4f}", xlabel="Fixed feature bin (last = missing)", ylabel="Fraction")
        ax.set_xticks(positions)
        ax.legend(frameon=False)
    fig.suptitle("LOS drift monitoring · synthetic demonstration · fixed registry version", fontsize=13)
    fig.tight_layout()
    fig.savefig(output / "psi_comparison.png", dpi=160)
    plt.close(fig)
    print(f"Stable PSI: {stable['psi']:.6f}; shifted PSI: {shifted['psi']:.6f}; no retraining triggered.")


if __name__ == "__main__":
    main()
