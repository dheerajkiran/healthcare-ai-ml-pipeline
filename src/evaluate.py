"""Evaluation and fail-closed local-demo promotion eligibility."""
import math

from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score, recall_score


def evaluate_model(y_test, predictions, positive_label):
    return {
        "accuracy": float(accuracy_score(y_test, predictions)),
        "weighted_f1": float(f1_score(y_test, predictions, average="weighted", zero_division=0)),
        "macro_f1": float(f1_score(y_test, predictions, average="macro", zero_division=0)),
        "target_recall": float(recall_score(y_test, predictions, labels=[positive_label], average=None, zero_division=0)[0]),
    }


def is_eligible_for_production(accuracy, target_recall, accuracy_threshold, recall_threshold):
    values = (accuracy, target_recall, accuracy_threshold, recall_threshold)
    if any(value is None or not math.isfinite(value) or not 0 <= value <= 1 for value in values):
        return False
    return accuracy >= accuracy_threshold and target_recall >= recall_threshold


def detailed_evaluation(y_test, predictions, labels):
    return {
        "labels": labels,
        "classification_report": classification_report(y_test, predictions, labels=labels, output_dict=True, zero_division=0),
        "confusion_matrix": confusion_matrix(y_test, predictions, labels=labels).tolist(),
    }
