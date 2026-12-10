"""Compare matching-version feature bins with their training distribution."""
from collections import deque
from datetime import datetime
import json

import numpy as np

from monitoring.baseline import identity


def calculate_psi(expected, actual, eps=1e-6):
    expected, actual = np.asarray(expected, dtype=float), np.asarray(actual, dtype=float)
    if (expected.ndim != 1 or expected.shape != actual.shape or not len(expected)
            or not np.isfinite(expected).all() or not np.isfinite(actual).all()
            or (expected < 0).any() or (actual < 0).any()
            or not np.isclose(expected.sum(), 1) or not np.isclose(actual.sum(), 1)
            or not np.isfinite(eps) or not 0 < eps < 1):
        raise ValueError("PSI requires equal-length normalized nonnegative distributions")
    expected, actual = np.maximum(expected, eps), np.maximum(actual, eps)
    expected, actual = expected / expected.sum(), actual / actual.sum()
    return max(0., float(np.sum((actual - expected) * np.log(actual / expected))))


def interpret_psi(value):
    if not np.isfinite(value) or value < 0:
        raise ValueError("PSI must be finite and nonnegative")
    return "stable" if value < .1 else "moderate_drift" if value < .2 else "significant_drift"


def run_psi_monitor(events, task, loaded, feature_name="length_of_stay_hours", min_records=10, window_size=1000):
    if not 10 <= min_records <= window_size <= 10000:
        raise ValueError("Require 10 <= min_records <= window_size <= 10000")
    baseline = events.baselines.get(task, loaded)
    result = {**identity(task, loaded), "feature": feature_name, "window_size": window_size,
              "min_records": min_records, "telemetry": events.diagnostics()}
    if baseline is None:
        return {**result, "status": "baseline_unavailable", "records_used": 0, "psi": None,
                "action": "Build a baseline for the exact loaded model before monitoring."}
    if feature_name not in baseline["features"]:
        raise ValueError("Feature is not in this model's monitoring allowlist")
    spec = baseline["features"][feature_name]
    wanted = identity(task, loaded)
    window = deque(maxlen=window_size)
    seen = set()
    skipped = {"malformed": 0, "other_model_or_baseline": 0, "duplicate": 0, "invalid_bin": 0}
    with events.feature_lines() as lines:
        for line in lines:
            if not line.strip():
                continue
            try:
                entry = json.loads(line)
                if not isinstance(entry, dict):
                    raise ValueError("Expected a JSON object")
                if (entry.get("event_type") != "feature_bins" or entry.get("schema_version") != 1
                        or entry.get("baseline_id") != baseline["baseline_id"]
                        or any(entry.get(key) != value for key, value in wanted.items())):
                    skipped["other_model_or_baseline"] += 1
                    continue
                event_id = entry["prediction_id"]
                stamp = datetime.fromisoformat(entry["timestamp"])
                if not isinstance(event_id, str) or not event_id or stamp.tzinfo is None:
                    raise ValueError("Missing event identity or timezone")
                value = entry["feature_bins"][feature_name]
                if type(value) is not int or not 0 <= value < len(spec["expected_counts"]):
                    skipped["invalid_bin"] += 1
                    continue
                if event_id in seen:
                    skipped["duplicate"] += 1
                    continue
                seen.add(event_id)
                window.append((value, entry["timestamp"]))
            except (ValueError, KeyError, TypeError, OverflowError):
                skipped["malformed"] += 1
    result.update(baseline_id=baseline["baseline_id"], records_used=len(window), skipped=skipped,
                  expected_distribution=spec["expected_distribution"], interior_edges=spec["interior_edges"],
                  missing_bin=spec["missing_bin"], window_order="last matching appended events across retained files")
    if len(window) < min_records:
        return {**result, "status": "insufficient_data", "psi": None,
                "action": "Collect more matching-version feature events; no drift conclusion yet."}
    counts = np.bincount([row[0] for row in window], minlength=len(spec["expected_counts"]))
    actual = counts / len(window)
    psi = calculate_psi(spec["expected_distribution"], actual)
    status = interpret_psi(psi)
    actions = {"stable": "Continue monitoring.", "moderate_drift": "Review data quality and monitor the trend.",
               "significant_drift": "Review source data and labels; evaluate a retraining candidate before promotion."}
    return {**result, "status": status, "psi": psi, "actual_counts": counts.tolist(),
            "actual_distribution": actual.tolist(), "first_event_time": window[0][1], "last_event_time": window[-1][1],
            "smoothing_epsilon": 1e-6, "thresholds": {"stable_below": .1, "significant_at_or_above": .2},
            "action": actions[status], "automatic_retraining": False,
            "limitation": "Univariate feature shift is not proof of accuracy loss or concept drift."}
