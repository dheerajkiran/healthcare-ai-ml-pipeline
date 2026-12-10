"""Lectures 35–44: visit-risk models and forward-only RF tuning.

The lecture protocol deliberately retains the course's retrospective features.
The arrival protocol removes final LOS and uses strictly earlier visit counts.
Neither protocol is evidence of clinical readiness on these synthetic data.
"""
from __future__ import annotations

import json
import platform
from importlib.metadata import version
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.model_selection import RandomizedSearchCV, TimeSeriesSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, OneHotEncoder
from xgboost import XGBClassifier

from src.course import ROOT, parse_dates

TARGET = "risk_score"
LABELS = ["High", "Low", "Medium"]
LECTURE_FEATURES = [
    "age", "gender", "city", "insurance_provider", "chronic_flag",
    "department", "visit_type", "doctor_id", "length_of_stay_hours",
    "days_since_registration", "visit_frequency", "avg_los_per_patient",
    "visit_month", "visit_dayofweek",
]
CATEGORICAL = ["gender", "city", "insurance_provider", "department", "visit_type"]
NUMERIC = ["age", "chronic_flag", "length_of_stay_hours", "days_since_registration",
           "visit_frequency", "doctor_id", "avg_los_per_patient", "visit_month", "visit_dayofweek"]
ARRIVAL_FEATURES = [f for f in LECTURE_FEATURES
                    if f not in ("length_of_stay_hours", "avg_los_per_patient")]
RF_PARAM_GRID = {
    "classifier__n_estimators": [200, 300, 400],
    "classifier__max_depth": [8, 12, 16, None],
    "classifier__min_samples_split": [5, 10, 20],
    "classifier__min_samples_leaf": [1, 2, 4],
}


def prepare_data(frame: pd.DataFrame, protocol: str = "arrival") -> tuple[pd.DataFrame, list[str]]:
    """Drop only missing targets/dates; imputation handles missing predictors."""
    if protocol not in ("lecture", "arrival"):
        raise ValueError("protocol must be lecture or arrival")
    df = parse_dates(frame)
    if not df.visit_id.is_unique:
        raise ValueError("Expected one unique row per visit")
    # Compute history BEFORE dropping unlabeled visits: they are still past visits.
    df = df.sort_values(["visit_date", "visit_id"], kind="stable").copy()
    if protocol == "arrival":
        signed_days = (df.visit_date - df.registration_date).dt.days
        if signed_days.lt(0).any():
            raise ValueError("Arrival features require registration before visit")
        df["days_since_registration"] = signed_days
        # Date precision is one day: same-day visits must not inform one another.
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
    df = df.dropna(subset=[TARGET, "visit_date"]).copy()
    unknown = set(df[TARGET]) - set(LABELS)
    if unknown:
        raise ValueError(f"Unexpected risk labels: {sorted(unknown)}")
    features = LECTURE_FEATURES if protocol == "lecture" else ARRIVAL_FEATURES
    # Keep IDs/date for audit only, never pass them as additional model inputs.
    return df[["visit_id", "patient_id", "visit_date", TARGET] + features].sort_values(
        ["visit_date", "visit_id"], kind="stable").reset_index(drop=True), list(features)


def chronological_split(df: pd.DataFrame, train_fraction: float = 0.8, time_column: str = "visit_date"):
    """Approximately 80/20; place all visits on the cutoff day in the test set."""
    if not 0 < train_fraction < 1 or len(df) < 2:
        raise ValueError("Need at least two rows and 0 < train_fraction < 1")
    ordered = df.sort_values([time_column, "visit_id"], kind="stable").reset_index(drop=True)
    cutoff = ordered[time_column].iloc[min(int(len(ordered) * train_fraction), len(ordered) - 1)]
    train = ordered[ordered[time_column].lt(cutoff)].copy()
    test = ordered[ordered[time_column].ge(cutoff)].copy()
    if train.empty or test.empty:
        raise ValueError("Need at least two distinct visit dates for a temporal split")
    return train, test


def forward_folds(dates: pd.Series, n_splits: int = 3):
    """Expanding windows over distinct dates, keeping same-day rows together."""
    dates = pd.to_datetime(dates).reset_index(drop=True)
    if dates.isna().any() or not dates.is_monotonic_increasing:
        raise ValueError("CV dates must be non-null and chronologically sorted")
    unique = dates.drop_duplicates().to_numpy()
    folds = []
    for train_days, valid_days in TimeSeriesSplit(n_splits=n_splits).split(unique):
        train_idx = np.flatnonzero(dates.isin(unique[train_days]).to_numpy())
        valid_idx = np.flatnonzero(dates.isin(unique[valid_days]).to_numpy())
        folds.append((train_idx, valid_idx))
    return folds


def make_preprocessor(features: list[str]) -> ColumnTransformer:
    numeric = [f for f in NUMERIC if f in features]
    categorical = [f for f in CATEGORICAL if f in features]
    return ColumnTransformer([
        ("num", Pipeline([("imputer", SimpleImputer(strategy="median", keep_empty_features=True))]), numeric),
        ("cat", Pipeline([
            ("imputer", SimpleImputer(strategy="most_frequent", keep_empty_features=True)),
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
        ]), categorical),
    ])


def make_models(features: list[str]) -> dict[str, Pipeline]:
    classifiers = {
        "majority_baseline": DummyClassifier(strategy="most_frequent"),
        "logistic_regression": LogisticRegression(max_iter=4000, class_weight="balanced", random_state=42),
        "random_forest": RandomForestClassifier(
            n_estimators=200, max_depth=8, min_samples_split=20,
            min_samples_leaf=10, class_weight="balanced_subsample", random_state=42, n_jobs=1),
        "xgboost": XGBClassifier(
            objective="multi:softmax", num_class=3, n_estimators=500, max_depth=6,
            learning_rate=0.05, subsample=0.8, colsample_bytree=0.8,
            random_state=42, verbosity=0, n_jobs=1),
    }
    # Each estimator owns its transformer; fitting one cannot mutate another.
    return {name: Pipeline([("preprocessor", make_preprocessor(features)), ("classifier", estimator)])
            for name, estimator in classifiers.items()}


def fit_models(train: pd.DataFrame, features: list[str]):
    models = make_models(features)
    encoder = LabelEncoder().fit(train[TARGET])
    if list(encoder.classes_) != LABELS:
        raise ValueError("Training set must contain all three risk classes")
    for name, model in models.items():
        target = encoder.transform(train[TARGET]) if name == "xgboost" else train[TARGET]
        model.fit(train[features], target)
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
        "high_risk_recall": report["High"]["recall"],
        "high_predicted_low": int(((test[TARGET].to_numpy() == "High") & (test_pred == "Low")).sum()),
    }
    matrix = pd.DataFrame(confusion_matrix(test[TARGET], test_pred, labels=LABELS), index=LABELS, columns=LABELS)
    predictions = test[["visit_id", "visit_date", TARGET]].copy()
    predictions["prediction"] = test_pred
    return metrics, report, matrix, predictions


def tune_random_forest(train, features, n_iter=10, n_jobs=1):
    """Search/refit on training rows only; outer test data is never supplied."""
    folds = forward_folds(train.visit_date)
    for train_idx, valid_idx in folds:
        if set(train.iloc[train_idx][TARGET]) != set(LABELS):
            raise ValueError("Every temporal training fold must contain all risk classes")
    search = RandomizedSearchCV(
        clone(make_models(features)["random_forest"]), RF_PARAM_GRID,
        n_iter=n_iter, cv=folds, scoring="f1_weighted", n_jobs=n_jobs,
        random_state=42, refit=True, error_score="raise", return_train_score=True,
    )
    search.fit(train[features], train[TARGET])
    return search, folds


def save_evaluation(directory, name, result):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    metrics, report, matrix, predictions = result
    (directory / f"{name}_report.json").write_text(json.dumps(report, indent=2) + "\n")
    matrix.to_csv(directory / f"{name}_confusion_matrix.csv", index_label="actual / predicted")
    predictions.to_csv(directory / f"{name}_predictions.csv", index=False)
    return {"model": name, **metrics}


def save_run(train, test, features, models, encoder, directory, protocol, search=None, folds=None):
    """Persist measured reports and enough split/search provenance to audit them."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    rows = [save_evaluation(directory, name, evaluate(
        model, train, test, features, encoder if name == "xgboost" else None))
        for name, model in models.items()]
    metadata = {
        "protocol": protocol, "dataset": "corrected", "features": features,
        "evaluation": "retrospective_course_features" if protocol == "lecture" else "future_held_out_arrival_features",
        "label_mapping": {label: int(i) for i, label in enumerate(encoder.classes_)},
        "train_rows": len(train), "test_rows": len(test),
        "train_period": [str(train.visit_date.min().date()), str(train.visit_date.max().date())],
        "test_period": [str(test.visit_date.min().date()), str(test.visit_date.max().date())],
        "split_rule": "earliest approximately 80%; entire cutoff day goes to test",
        "seed": 42,
        "environment": {"python": platform.python_version(), **{
            name: version(name) for name in ("numpy", "pandas", "scikit-learn", "xgboost")}},
        "limitation": "Synthetic teaching data; recurring patients may appear in both sets. Arrival uses prior visits as observed, with department/doctor/visit type assumed known. No clinical validation.",
    }
    if search is not None:
        rows.append(save_evaluation(directory, "random_forest_tuned", evaluate(search.best_estimator_, train, test, features)))
        pd.DataFrame(search.cv_results_).to_csv(directory / "tuning_results.csv", index=False)
        metadata["tuning"] = {"best_params": search.best_params_, "best_cv_weighted_f1": search.best_score_,
                              "n_iter": search.n_iter, "scoring": "f1_weighted", "cv": "expanding distinct-date windows"}
        fold_rows = []
        for number, (train_idx, valid_idx) in enumerate(folds, 1):
            a, b = train.iloc[train_idx], train.iloc[valid_idx]
            fold_rows.append({"fold": number, "train_rows": len(a), "validation_rows": len(b),
                              "train_start": a.visit_date.min(), "train_end": a.visit_date.max(),
                              "validation_start": b.visit_date.min(), "validation_end": b.visit_date.max()})
        pd.DataFrame(fold_rows).to_csv(directory / "cv_folds.csv", index=False)
    (directory / "run_metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    train[["visit_id", "visit_date", TARGET]].assign(split="train").pipe(
        lambda a: pd.concat([a, test[["visit_id", "visit_date", TARGET]].assign(split="test")])
    ).to_csv(directory / "split_membership.csv", index=False)
    summary = pd.DataFrame(rows)
    summary.to_csv(directory / "model_comparison.csv", index=False)
    ax = summary.set_index("model")[["test_accuracy", "test_macro_f1", "high_risk_recall"]].plot.bar(
        figsize=(10, 5), rot=20, ylim=(0, 1), title=f"Visit risk — {protocol} protocol (synthetic data)")
    ax.figure.tight_layout()
    ax.figure.savefig(directory / "model_comparison.png", dpi=140)
    plt.close(ax.figure)
    return summary


def write_results(root: Path = ROOT):
    lines = ["# Visit-risk results through lecture 44", "",
             "Computed from the corrected synthetic teaching data. The lecture protocol uses retrospective features; the arrival protocol removes final LOS and uses strictly earlier visit counts.", "",
             "| Protocol | Model | Train accuracy | Test accuracy | Macro F1 | Weighted F1 | High recall | High → Low errors |",
             "|---|---|---:|---:|---:|---:|---:|---:|"]
    for protocol in ("lecture", "arrival"):
        directory = root / "outputs/risk" / protocol
        summary = pd.read_csv(directory / "model_comparison.csv")
        for row in summary.itertuples():
            lines.append(f"| {protocol} | {row.model} | {row.train_accuracy:.2%} | {row.test_accuracy:.2%} | {row.test_macro_f1:.4f} | {row.test_weighted_f1:.4f} | {row.high_risk_recall:.2%} | {row.high_predicted_low} |")
    metadata = json.loads((root / "outputs/risk/arrival/run_metadata.json").read_text())
    lines += ["", f"Training: {metadata['train_rows']:,} visits, {' to '.join(metadata['train_period'])}. Test: {metadata['test_rows']:,} visits, {' to '.join(metadata['test_period'])}.", "",
              f"Random Forest tuning: {metadata['tuning']['n_iter']} candidates × 3 forward-only folds. Best training-CV weighted F1: {metadata['tuning']['best_cv_weighted_f1']:.4f}.", "",
              "Best CV parameters: `" + json.dumps(metadata['tuning']['best_params'], sort_keys=True) + "`.", "",
              "![Arrival comparison](../outputs/risk/arrival/model_comparison.png)", "",
              "The course and arrival protocols answer different questions. Scores on synthetic data do not establish clinical readiness. The same patients may recur in both partitions. Model comparisons on this test period are exploratory; deployment selection would require another untouched evaluation period. See [modeling notes](RISK_MODELING.md) for assumptions and [lecture map](LECTURE_MAP.md) for coverage."]
    (root / "docs/RISK_RESULTS.md").write_text("\n".join(lines) + "\n")


def run_all(root: Path = ROOT, n_iter=10, n_jobs=1):
    path = root / "outputs/corrected/model_table_engineered.csv"
    if not path.exists():
        raise FileNotFoundError(f"Run run.py first to generate {path}")
    source = pd.read_csv(path)
    summaries = {}
    for protocol in ("lecture", "arrival"):
        frame, features = prepare_data(source, protocol)
        train, test = chronological_split(frame)
        print(f"{protocol}: {len(train):,} train / {len(test):,} test; {len(features)} features", flush=True)
        models, encoder = fit_models(train, features)
        print(f"{protocol}: fitted baseline, LR, RF, XGBoost", flush=True)
        search, folds = tune_random_forest(train, features, n_iter, n_jobs) if protocol == "arrival" else (None, None)
        summaries[protocol] = save_run(train, test, features, models, encoder,
            root / "outputs/risk" / protocol, protocol, search, folds)
        print(summaries[protocol].round(4).to_string(index=False), flush=True)
    write_results(root)
    return summaries
