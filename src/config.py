"""Lecture 67 configuration. Thresholds are course-demo rules, not clinical criteria."""
from copy import deepcopy

from src import claims, risk

MODEL_CONFIG = {}
for task, module, time_column, positive in (
    ("risk", risk, "visit_date", "High"), ("claim", claims, "billing_date", "Rejected"),
):
    MODEL_CONFIG[task] = {
        "run_name": f"RandomForest-{task.title()}",
        "registered_model_name": f"Healthcare{task.title()}RFModel",
        "target_column": module.TARGET, "sort_column": time_column,
        "positive_label_for_recall": positive,
        "input_features": list(module.LECTURE_FEATURES),
        "numeric_features": list(module.NUMERIC), "categorical_features": list(module.CATEGORICAL),
        "promotion_accuracy_threshold": 0.55, "promotion_recall_threshold": 0.70,
        "local_model_file": f"{task}_model_complete_pipeline.joblib",
        "params": {"n_estimators": 200, "max_depth": 8, "min_samples_split": 20,
                   "min_samples_leaf": 10, "class_weight": "balanced_subsample", "random_state": 42, "n_jobs": 1},
    }
# Preserve the instructor's lecture-67 numeric ordering (different from lecture 51).
MODEL_CONFIG["claim"]["numeric_features"] = [
    "age", "chronic_flag", "length_of_stay_hours", "doctor_id", "billed_amount",
    "days_since_registration", "visit_frequency", "avg_los_per_patient",
    "provider_rejection_rate", "visit_month", "visit_dayofweek", "high_cost_visit_flag",
]


def get_config(task):
    if task not in MODEL_CONFIG:
        raise ValueError("model must be risk or claim")
    return deepcopy(MODEL_CONFIG[task])
