"""Lectures 45–51: billing-date claim classification and measured comparisons."""
from __future__ import annotations

import json
from importlib.metadata import version
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, OneHotEncoder
from xgboost import XGBClassifier

from src.course import ROOT, parse_dates
from src.risk import chronological_split, save_evaluation

TARGET = "claim_status"
LABELS = ["Paid", "Pending", "Rejected"]
LECTURE_FEATURES = [
    "age", "gender", "city", "insurance_provider", "chronic_flag",
    "department", "visit_type", "doctor_id", "length_of_stay_hours",
    "risk_score", "billed_amount", "days_since_registration", "visit_frequency",
    "avg_los_per_patient", "provider_rejection_rate", "visit_month",
    "visit_dayofweek", "high_cost_visit_flag",
]
NUMERIC = [
    "age", "chronic_flag", "doctor_id", "length_of_stay_hours", "billed_amount",
    "days_since_registration", "visit_frequency", "avg_los_per_patient",
    "provider_rejection_rate", "visit_month", "visit_dayofweek", "high_cost_visit_flag",
]
CATEGORICAL = ["gender", "city", "insurance_provider", "department", "visit_type", "risk_score"]
SUBMISSION_FEATURES = [f for f in LECTURE_FEATURES if f not in (
    "length_of_stay_hours", "avg_los_per_patient", "provider_rejection_rate", "high_cost_visit_flag")]


def prepare_data(frame: pd.DataFrame, protocol="lecture"):
    if protocol not in ("lecture", "submission"):
        raise ValueError("protocol must be lecture or submission")
    df = parse_dates(frame)
    if not df.visit_id.is_unique or not df.bill_id.is_unique:
        raise ValueError("Expected unique visit and bill IDs")
    if protocol == "submission":
        df["days_since_registration"] = (df.visit_date - df.registration_date).dt.days
        if df.days_since_registration.lt(0).any() or (df.billing_date < df.visit_date).any():
            raise ValueError("Submission features require registration <= visit <= billing")
        # Conservatively use history observed before the VISIT, hence before billing.
        # No label, final LOS, outcome timestamp, or future visit enters this count.
        counts = (df.dropna(subset=["visit_date"]).groupby(["patient_id", "visit_date"])
                  .size().rename("same_day_visits").reset_index()
                  .sort_values(["patient_id", "visit_date"]))
        counts["prior_visits"] = counts.groupby("patient_id").same_day_visits.cumsum() - counts.same_day_visits
        df = df.drop(columns="visit_frequency", errors="ignore").merge(
            counts[["patient_id", "visit_date", "prior_visits"]],
            on=["patient_id", "visit_date"], how="left", validate="many_to_one")
        df = df.rename(columns={"prior_visits": "visit_frequency"})
        df["visit_month"] = df.visit_date.dt.month
        df["visit_dayofweek"] = df.visit_date.dt.dayofweek
    df = df.dropna(subset=[TARGET, "billing_date"]).copy()
    unknown = set(df[TARGET]) - set(LABELS)
    if unknown:
        raise ValueError(f"Unexpected claim labels: {sorted(unknown)}")
    features = LECTURE_FEATURES if protocol == "lecture" else SUBMISSION_FEATURES
    return df[["visit_id", "bill_id", "patient_id", "visit_date", "billing_date", TARGET] + features].sort_values(
        ["billing_date", "visit_id"], kind="stable").reset_index(drop=True), list(features)


def split_data(frame):
    return chronological_split(frame, time_column="billing_date")


def make_preprocessor(features):
    return ColumnTransformer([
        ("num", Pipeline([("imputer", SimpleImputer(strategy="median", keep_empty_features=True))]),
         [f for f in NUMERIC if f in features]),
        ("cat", Pipeline([
            ("imputer", SimpleImputer(strategy="most_frequent", keep_empty_features=True)),
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
        ]), [f for f in CATEGORICAL if f in features]),
    ])


def make_models(features):
    classifiers = {
        "majority_baseline": DummyClassifier(strategy="most_frequent"),
        "logistic_regression": LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42),
        "random_forest": RandomForestClassifier(
            n_estimators=250, max_depth=14, min_samples_split=8,
            class_weight="balanced", random_state=42, n_jobs=1),
        "xgboost": XGBClassifier(
            objective="multi:softmax", num_class=3, n_estimators=500, max_depth=6,
            learning_rate=0.05, subsample=0.8, colsample_bytree=0.8,
            random_state=42, verbosity=0, n_jobs=1),
    }
    return {name: Pipeline([("preprocessor", make_preprocessor(features)), ("classifier", estimator)])
            for name, estimator in classifiers.items()}


def fit_models(train, features):
    models = make_models(features)
    encoder = LabelEncoder().fit(train[TARGET])
    if list(encoder.classes_) != LABELS:
        raise ValueError("Training set must contain all three claim classes")
    for name, model in models.items():
        model.fit(train[features], encoder.transform(train[TARGET]) if name == "xgboost" else train[TARGET])
    return models, encoder


def evaluate(model, train, test, features, encoder=None):
    train_pred, test_pred = model.predict(train[features]), model.predict(test[features])
    if encoder is not None:
        train_pred = encoder.inverse_transform(np.asarray(train_pred, dtype=int))
        test_pred = encoder.inverse_transform(np.asarray(test_pred, dtype=int))
    report = classification_report(test[TARGET], test_pred, labels=LABELS, output_dict=True, zero_division=0)
    metrics = {
        "train_accuracy": accuracy_score(train[TARGET], train_pred),
        "test_accuracy": accuracy_score(test[TARGET], test_pred),
        "test_weighted_f1": f1_score(test[TARGET], test_pred, average="weighted", zero_division=0),
        "test_macro_f1": f1_score(test[TARGET], test_pred, average="macro", zero_division=0),
        "rejected_recall": report["Rejected"]["recall"],
        "rejected_predicted_paid": int(((test[TARGET].to_numpy() == "Rejected") & (test_pred == "Paid")).sum()),
    }
    matrix = pd.DataFrame(confusion_matrix(test[TARGET], test_pred, labels=LABELS), index=LABELS, columns=LABELS)
    predictions = test[["visit_id", "bill_id", "billing_date", TARGET]].copy()
    predictions["prediction"] = test_pred
    return metrics, report, matrix, predictions


def save_run(train, test, features, models, encoder, directory, protocol):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    rows = [save_evaluation(directory, name, evaluate(
        model, train, test, features, encoder if name == "xgboost" else None))
        for name, model in models.items()]
    summary = pd.DataFrame(rows)
    summary.to_csv(directory / "model_comparison.csv", index=False)
    distributions = []
    for name, frame in (("all", pd.concat([train, test])), ("train", train), ("test", test)):
        for label in LABELS:
            count = int(frame[TARGET].eq(label).sum())
            distributions.append({"split": name, "label": label, "count": count, "percent": 100 * count / len(frame)})
    pd.DataFrame(distributions).to_csv(directory / "class_distribution.csv", index=False)
    metadata = {
        "protocol": protocol, "dataset": "corrected", "features": features, "target": TARGET,
        "time_column": "billing_date", "train_rows": len(train), "test_rows": len(test),
        "train_period": [str(train.billing_date.min().date()), str(train.billing_date.max().date())],
        "test_period": [str(test.billing_date.min().date()), str(test.billing_date.max().date())],
        "split_rule": "earliest approximately 80%; entire cutoff billing day goes to test",
        "label_mapping": {label: i for i, label in enumerate(encoder.classes_)},
        "environment": {name: version(name) for name in ("numpy", "pandas", "scikit-learn", "xgboost")},
        "evaluation": "retrospective_course_features" if protocol == "lecture" else "future_held_out_submission_features",
        "limitation": "Synthetic teaching data. Billing date is a proxy for submission; outcome-resolution times are absent. Observed risk_score is assumed known at billing, not a prediction from the risk model. Training-label availability cannot be proven from these files.",
    }
    (directory / "run_metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    columns = ["visit_id", "bill_id", "billing_date", TARGET]
    pd.concat([train[columns].assign(split="train"), test[columns].assign(split="test")]).to_csv(
        directory / "split_membership.csv", index=False)
    ax = summary.set_index("model")[["test_accuracy", "test_macro_f1", "rejected_recall"]].plot.bar(
        figsize=(10, 5), rot=20, ylim=(0, 1), title=f"Claim outcome — {protocol} protocol (synthetic data)")
    ax.figure.tight_layout()
    ax.figure.savefig(directory / "model_comparison.png", dpi=140)
    plt.close(ax.figure)
    return summary


def write_results(root=ROOT):
    lines = ["# Claim-outcome results through lecture 52", "",
             "Computed on the supplied corrected synthetic dataset. Lecture predictors include whole-dataset aggregates and an outcome-derived insurer rate; the separate submission comparison excludes them.", "",
             "| Protocol | Model | Train accuracy | Test accuracy | Macro F1 | Weighted F1 | Rejected recall | Rejected → Paid errors |",
             "|---|---|---:|---:|---:|---:|---:|---:|"]
    for protocol in ("lecture", "submission"):
        summary = pd.read_csv(root / "outputs/claims" / protocol / "model_comparison.csv")
        for row in summary.itertuples():
            lines.append(f"| {protocol} | {row.model} | {row.train_accuracy:.2%} | {row.test_accuracy:.2%} | {row.test_macro_f1:.4f} | {row.test_weighted_f1:.4f} | {row.rejected_recall:.2%} | {row.rejected_predicted_paid} |")
    meta = json.loads((root / "outputs/claims/lecture/run_metadata.json").read_text())
    lines += ["", f"Billing-date training: {meta['train_rows']:,} rows, {' to '.join(meta['train_period'])}. Test: {meta['test_rows']:,} rows, {' to '.join(meta['test_period'])}.", "",
              "![Submission comparison](../outputs/claims/submission/model_comparison.png)", "",
              "Compare every model against the training-derived majority baseline and examine rejection recall. Accuracy alone can reward predicting Paid for most claims. These fields do not establish why real claims are rejected; billing codes, policy coverage, pre-authorization, and documentation are absent. Pending is a recorded snapshot status, not necessarily a final outcome.", "",
              "Lecture 52 exports the course Random Forest pipelines for both tasks, independently of which model wins a comparison. These are educational retrospective artifacts. The observed risk_score is an input to the claim model; this is not an evaluated chain of risk predictions feeding claim predictions. See [claim modeling and artifact notes](CLAIM_MODELING.md)."]
    (root / "docs/CLAIM_RESULTS.md").write_text("\n".join(lines) + "\n")


def run_all(root=ROOT):
    source = pd.read_csv(root / "outputs/corrected/model_table_engineered.csv")
    runs = {}
    for protocol in ("lecture", "submission"):
        frame, features = prepare_data(source, protocol)
        train, test = split_data(frame)
        print(f"{protocol}: {len(train):,} billing-date train / {len(test):,} test; {len(features)} predictors", flush=True)
        models, encoder = fit_models(train, features)
        summary = save_run(train, test, features, models, encoder, root / "outputs/claims" / protocol, protocol)
        print(summary.round(4).to_string(index=False), flush=True)
        runs[protocol] = {"train": train, "test": test, "features": features, "models": models, "encoder": encoder}
    write_results(root)
    return runs
