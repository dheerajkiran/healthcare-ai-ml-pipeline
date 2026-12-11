"""Training-only numeric baselines and fixed bins shared by logging and PSI."""
import json
from pathlib import Path

import numpy as np

from monitoring.hashing import hash_input

FEATURES = {"risk": ("age", "length_of_stay_hours"),
            "claim": ("age", "length_of_stay_hours", "billed_amount")}


def identity(task, loaded):
    return {"task": task, "model_name": loaded.name, "model_version": loaded.version,
            "model_source": loaded.source, "run_id": loaded.run_id}


def bin_index(value, spec):
    """Interior boundaries use [left, right); outer bins retain every finite outlier."""
    if value is None:
        return spec["missing_bin"]
    value = float(value)
    if np.isnan(value):
        return spec["missing_bin"]
    if not np.isfinite(value):
        raise ValueError("Infinite feature values cannot be monitored")
    return int(np.searchsorted(spec["interior_edges"], value, side="right"))


def fit_feature(values, bins=10):
    data = np.asarray(values, dtype=float)
    if data.ndim != 1 or len(data) == 0 or np.isinf(data).any():
        raise ValueError("Baseline needs nonempty finite-or-missing one-dimensional data")
    finite = data[np.isfinite(data)]
    if not len(finite):
        raise ValueError("Cannot fit numeric edges from an entirely missing feature")
    if not 2 <= bins <= 100:
        raise ValueError("Expected 2–100 bins")
    if np.ptp(finite) == 0:
        delta = max(abs(float(finite[0])) * 1e-6, 1e-6)
        edges = [float(finite[0] - delta), float(finite[0] + delta)]
    else:
        edges = np.unique(np.quantile(finite, np.linspace(0, 1, bins + 1)[1:-1])).tolist()
    spec = {"interior_edges": edges, "missing_bin": len(edges) + 1,
            "boundary_rule": "searchsorted right; unbounded outer bins; final bin is missing"}
    counts = np.bincount([bin_index(value, spec) for value in data], minlength=len(edges) + 2)
    spec.update(expected_counts=counts.tolist(), expected_distribution=(counts / len(data)).tolist())
    return spec


def fit_baseline(task, loaded, train, provenance):
    result = {**identity(task, loaded), "schema_version": 1, "training": provenance,
              "features": {feature: fit_feature(train[feature]) for feature in FEATURES[task]}}
    result["baseline_id"] = hash_input(result)
    return result


def validate_baseline(entry):
    payload = {key: value for key, value in entry.items() if key != "baseline_id"}
    if entry.get("schema_version") != 1 or hash_input(payload) != entry["baseline_id"]:
        raise ValueError("Baseline content does not match its identity")
    for spec in entry["features"].values():
        edges = np.asarray(spec["interior_edges"], dtype=float)
        expected = np.asarray(spec["expected_distribution"], dtype=float)
        counts = np.asarray(spec["expected_counts"], dtype=float)
        if (edges.ndim != 1 or not np.isfinite(edges).all() or (np.diff(edges) <= 0).any()
                or spec["missing_bin"] != len(edges) + 1 or len(expected) != len(edges) + 2
                or counts.shape != expected.shape or not np.isfinite(counts).all()
                or (counts < 0).any() or counts.sum() <= 0 or not np.isfinite(expected).all()
                or (expected < 0).any() or not np.isclose(expected.sum(), 1)
                or not np.allclose(expected, counts / counts.sum())):
            raise ValueError("Invalid baseline bins or distribution")
    return entry


class BaselineStore:
    def __init__(self, path):
        self.entries = []
        self.error = None
        try:
            self.entries = [validate_baseline(entry) for entry in json.loads(Path(path).read_text())["models"]]
        except (OSError, ValueError, KeyError, TypeError):
            self.entries = []
            self.error = "baseline_unavailable"

    def get(self, task, loaded):
        wanted = identity(task, loaded)
        return next((entry for entry in self.entries
                     if all(entry.get(key) == value for key, value in wanted.items())), None)
