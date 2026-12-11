"""Best-effort single-process JSONL audit and feature-bin telemetry, never raw payloads."""
from contextlib import contextmanager
import json
import logging
from logging.handlers import RotatingFileHandler
from pathlib import Path
import threading

from monitoring.baseline import BaselineStore, bin_index, identity
from monitoring.hashing import hash_input

logger = logging.getLogger(__name__)


class RaisingFileHandler(RotatingFileHandler):
    def handleError(self, record):
        # Let our wrapper count failures instead of logging suppressing write errors.
        raise OSError("Prediction telemetry could not be written")


class PredictionLogger:
    def __init__(self, root, baseline_path=None, log_dir=None, max_bytes=2_000_000, backups=3):
        root = Path(root)
        self.baselines = BaselineStore(baseline_path or root / "outputs/monitoring/feature_baseline.json")
        self.log_dir = Path(log_dir) if log_dir is not None else root / "logs"
        self.max_bytes, self.backups = max_bytes, backups
        self.handlers = {}
        self.lock = threading.RLock()
        self.failures = {"audit": 0, "features": 0}
        self.written = {"audit": 0, "features": 0}
        self.unmonitored = 0

    def _write(self, stream, record):
        if stream not in self.handlers:
            self.log_dir.mkdir(parents=True, exist_ok=True)
            handler = RaisingFileHandler(self.log_dir / f"{stream}.jsonl", maxBytes=self.max_bytes,
                                         backupCount=self.backups, encoding="utf-8", delay=True)
            handler.setFormatter(logging.Formatter("%(message)s"))
            self.handlers[stream] = handler
        message = json.dumps(record, separators=(",", ":"), allow_nan=False)
        self.handlers[stream].emit(logging.makeLogRecord({"msg": message, "levelno": logging.INFO}))
        self.written[stream] += 1

    def record(self, task, loaded, inputs, result, timestamp):
        with self.lock:
            common = {"schema_version": 1, **identity(task, loaded), "model_alias": loaded.alias,
                      "prediction_id": result["prediction_id"], "timestamp": timestamp}
            try:
                audit = {**common, "event_type": "prediction", "input_hash": hash_input(inputs),
                         "prediction": result["prediction"], "confidence": result["confidence"]}
                self._write("audit", audit)
            except Exception as error:
                self.failures["audit"] += 1
                logger.error("Prediction audit write failed (%s)", type(error).__name__)
            try:
                baseline = self.baselines.get(task, loaded)
                if baseline is None:
                    self.unmonitored += 1
                    return
                bins = {feature: bin_index(inputs.get(feature), spec)
                        for feature, spec in baseline["features"].items()}
                self._write("features", {**common, "event_type": "feature_bins",
                    "baseline_id": baseline["baseline_id"], "feature_bins": bins})
            except Exception as error:
                self.failures["features"] += 1
                logger.error("Feature telemetry write failed (%s)", type(error).__name__)

    @contextmanager
    def feature_lines(self):
        # Synchronize reads with writes/rotation for this one-worker local service.
        with self.lock:
            paths = [self.log_dir / f"features.jsonl.{number}" for number in range(self.backups, 0, -1)]
            paths += [self.log_dir / "features.jsonl"]
            def lines():
                for path in paths:
                    try:
                        with path.open(encoding="utf-8", errors="replace") as stream:
                            yield from stream
                    except FileNotFoundError:
                        continue
            yield lines()

    def diagnostics(self):
        with self.lock:
            return {"written": dict(self.written), "write_failures": dict(self.failures),
                    "predictions_without_baseline": self.unmonitored,
                    "baseline_status": self.baselines.error or "loaded",
                    "delivery": "best_effort_in_process", "retained_files_per_stream": self.backups + 1}

    def close(self):
        with self.lock:
            for handler in self.handlers.values():
                handler.close()
            self.handlers.clear()
