"""Align features and compute a prediction and real class probabilities."""
import numpy as np
import pandas as pd

from api.schemas.response import PredictionResponse


def predict_result(task, data, store):
    loaded = store.get(task)
    frame = pd.DataFrame([data]).loc[:, list(loaded.features)]
    prediction = str(loaded.pipeline.predict(frame)[0])
    probabilities, confidence = None, None
    probability_method = getattr(loaded.pipeline, "predict_proba", None)
    if callable(probability_method):
        values = np.asarray(probability_method(frame), dtype=float)
        labels = [str(label) for label in loaded.pipeline.classes_]
        if (values.shape != (1, len(labels)) or not np.isfinite(values).all()
                or (values < 0).any() or (values > 1).any() or not np.isclose(values.sum(), 1., atol=1e-6)):
            raise ValueError("Model returned invalid probabilities")
        probabilities = dict(zip(labels, values[0].tolist()))
        confidence = probabilities[prediction]
    return PredictionResponse(prediction=prediction, probabilities=probabilities, confidence=confidence,
                              model_name=loaded.name, model_version=loaded.version,
                              model_source=loaded.source, model_alias=loaded.alias)
