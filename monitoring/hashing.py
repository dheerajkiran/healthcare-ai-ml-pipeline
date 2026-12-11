"""Serving-only canonical hashing, compatible with the earlier training utility."""
from datetime import datetime
import hashlib
import json

import numpy as np
import pandas as pd


def canonical_payload(value):
    if isinstance(value, dict):
        return {str(key): canonical_payload(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [canonical_payload(item) for item in value]
    if isinstance(value, np.generic):
        return canonical_payload(value.item())
    if value is None or value is pd.NA or (isinstance(value, float) and np.isnan(value)):
        return None
    if isinstance(value, (pd.Timestamp, datetime)):
        return value.isoformat()
    return value


def hash_input(payload):
    encoded = json.dumps(canonical_payload(payload), sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()
