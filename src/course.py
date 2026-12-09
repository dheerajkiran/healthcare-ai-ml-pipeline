"""Shared, inspectable implementations for the lecture notebooks and command line."""
from __future__ import annotations

import json
import sqlite3
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix

ROOT = Path(__file__).resolve().parents[1]
DATASETS = ("original", "corrected")
DATE_COLUMNS = ("registration_date", "visit_date", "billing_date")
FEATURES = [
    "days_since_registration", "visit_frequency", "avg_los_per_patient",
    "provider_rejection_rate", "visit_month", "visit_dayofweek",
    "high_cost_visit_flag",
]
CORRELATION_COLUMNS = [
    "age", "chronic_flag", "length_of_stay_hours", "billed_amount",
    "payment_days", "risk_numeric", "claim_numeric",
]
ANALYTICS = (
    "dept_workload", "doctor_risk", "visit_patterns", "risk_by_dept",
    "insurance_billing", "rejection_analysis", "revenue_realization",
)
SQL_CHECKS = (
    "duplicate_patients", "orphan_visits", "orphan_billing",
    "invalid_los", "invalid_payment",
)


def dataset_paths(dataset: str, root: Path = ROOT) -> dict[str, Path]:
    if dataset not in DATASETS:
        raise ValueError(f"dataset must be one of {DATASETS}")
    return {
        "data": root / "data" / ("Corrected-Data" if dataset == "corrected" else ""),
        "db": root / "db" / dataset / "hospital.db",
        "output": root / "outputs" / dataset,
    }


def load_tables(dataset: str, root: Path = ROOT) -> dict[str, pd.DataFrame]:
    data = dataset_paths(dataset, root)["data"]
    return {name: pd.read_csv(data / f"{name}.csv") for name in ("patients", "visits", "billing")}


def parse_dates(frame: pd.DataFrame) -> pd.DataFrame:
    """Handle the ISO and US month/day/year formats in the supplied CSVs."""
    result = frame.copy()
    for column in DATE_COLUMNS:
        if column in result:
            parsed = pd.to_datetime(result[column], format="mixed", errors="coerce")
            invalid = result[column].notna() & parsed.isna()
            if invalid.any():
                raise ValueError(f"{column}: {invalid.sum()} unparseable non-null dates")
            result[column] = parsed
    return result


def read_query(name: str) -> str:
    return (ROOT / "sql" / f"{name}.sql").read_text()


def sql_reports(connection: sqlite3.Connection) -> dict[str, pd.DataFrame]:
    reports = {name: pd.read_sql_query(read_query(name), connection) for name in ANALYTICS + SQL_CHECKS}
    # The instructor's revenue query excludes rows with missing approved_amount.
    # Keep it above for parity; also expose recovery relative to ALL billed claims.
    reports["revenue_realization_all_claims"] = pd.read_sql_query("""
        SELECT p.insurance_provider,
               ROUND(SUM(b.billed_amount), 2) AS all_billed,
               ROUND(COALESCE(SUM(b.approved_amount), 0), 2) AS known_approved,
               ROUND(100.0 * COALESCE(SUM(b.approved_amount), 0)
                     / NULLIF(SUM(b.billed_amount), 0), 2) AS known_approved_pct_of_all_billed,
               SUM(b.approved_amount IS NULL) AS claims_with_unknown_approval
        FROM billing b
        JOIN visits v ON b.visit_id = v.visit_id
        JOIN patients p ON v.patient_id = p.patient_id
        GROUP BY p.insurance_provider
        ORDER BY known_approved_pct_of_all_billed DESC
    """, connection)
    return reports


def build_sql(dataset: str, root: Path = ROOT):
    """Lectures 7–21 and 33: ingest, query, audit, and export 20 columns."""
    paths = dataset_paths(dataset, root)
    paths["db"].parent.mkdir(parents=True, exist_ok=True)
    paths["output"].mkdir(parents=True, exist_ok=True)
    tables = load_tables(dataset, root)
    with sqlite3.connect(paths["db"]) as connection:
        for name, raw in tables.items():
            table = parse_dates(raw)
            for column in DATE_COLUMNS:
                if column in table:
                    table[column] = table[column].dt.strftime("%Y-%m-%d")
            table.to_sql(name, connection, if_exists="replace", index=False)
        reports = sql_reports(connection)
        model_table = pd.read_sql_query(read_query("model_table"), connection)
    # sqlite3's context manager commits transactions; close explicitly as well.
    connection.close()
    if len(model_table) != len(tables["visits"]):
        raise ValueError("Join changed the visit row count; inspect keys and orphan records.")
    if not model_table["visit_id"].is_unique:
        raise ValueError("The model table must contain exactly one row per visit.")
    model_table.to_csv(paths["output"] / "model_table.csv", index=False)
    for name, report in reports.items():
        save_table(report, paths["output"] / "sql" / f"{name}.csv")
    audit = audit_data(model_table, tables)
    (paths["output"] / "data_quality.json").write_text(json.dumps(audit, indent=2) + "\n")
    return model_table, reports, audit


def audit_data(frame: pd.DataFrame, tables: dict[str, pd.DataFrame]) -> dict:
    df = parse_dates(frame)
    paid = df["claim_status"].eq("Paid")
    metrics = {
        "rows": len(df),
        "visits_before_registration": int((df.visit_date < df.registration_date).sum()),
        "bills_before_visit": int((df.billing_date < df.visit_date).sum()),
        "paid_missing_approved_amount": int((paid & df.approved_amount.isna()).sum()),
        "paid_missing_payment_days": int((paid & df.payment_days.isna()).sum()),
        "zero_or_negative_los": int(df.length_of_stay_hours.le(0).sum()),
        "los_over_30_days": int(df.length_of_stay_hours.gt(720).sum()),
        "negative_payment_days": int(df.payment_days.lt(0).sum()),
        "payment_days_over_year": int(df.payment_days.gt(365).sum()),
        "missing_approved_amount": int(df.approved_amount.isna().sum()),
        "missing_payment_days": int(df.payment_days.isna().sum()),
        "orphan_visits": int((~tables["visits"].patient_id.isin(tables["patients"].patient_id)).sum()),
        "orphan_billing": int((~tables["billing"].visit_id.isin(tables["visits"].visit_id)).sum()),
    }
    metrics["duplicate_keys"] = {
        name: int(table[key].duplicated().sum())
        for name, key in (("patients", "patient_id"), ("visits", "visit_id"), ("billing", "bill_id"))
        for table in [tables[name]]
    }
    metrics["missing_by_table"] = {
        name: {column: int(count) for column, count in table.isna().sum().items()}
        for name, table in tables.items()
    }
    metrics["missing_payment_days_by_status"] = {
        status: int(count) for status, count in
        df.loc[df.payment_days.isna(), "claim_status"].value_counts().items()
    }
    return metrics


def diagnostic_columns(frame: pd.DataFrame) -> pd.DataFrame:
    df = parse_dates(frame)
    df["risk_numeric"] = df.risk_score.map({"Low": 0, "Medium": 1, "High": 2})
    df["claim_numeric"] = df.claim_status.map({"Paid": 0, "Pending": 1, "Rejected": 2})
    df["is_rejected"] = df.claim_status.eq("Rejected").astype(int)
    return df


def outlier_table(frame: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for column in ("length_of_stay_hours", "billed_amount", "payment_days"):
        values = frame[column]
        q1, q3 = values.quantile([0.25, 0.75])
        iqr = q3 - q1
        lower, upper = q1 - 1.5 * iqr, q3 + 1.5 * iqr
        rows.append({"feature": column, "q1": q1, "q3": q3, "iqr": iqr,
                     "lower_fence": lower, "upper_fence": upper,
                     "outlier_count": int((values.lt(lower) | values.gt(upper)).sum())})
    return pd.DataFrame(rows).set_index("feature")


def class_weight_demo(frame: pd.DataFrame):
    """Lecture 30: fit and predict on the SAME rows; no test performance claim."""
    x = frame[["length_of_stay_hours", "chronic_flag"]].fillna(0)
    y = frame["risk_score"]
    majority = y.mode().iloc[0]
    results, reports, matrices = [], {}, {}
    variants = [("majority_baseline", None), ("unweighted", None), ("balanced", "balanced")]
    for name, weight in variants:
        if name == "majority_baseline":
            prediction = np.full(len(y), majority, dtype=object)
        else:
            model = LogisticRegression(max_iter=1000, random_state=42, class_weight=weight)
            prediction = model.fit(x, y).predict(x)
        report = classification_report(y, prediction, labels=["High", "Low", "Medium"],
                                       output_dict=True, zero_division=0)
        reports[name] = report
        matrices[name] = confusion_matrix(y, prediction, labels=["High", "Low", "Medium"])
        results.append({"model": name, "evaluation": "in_sample_demonstration",
                        "accuracy": report["accuracy"], "high_risk_recall": report["High"]["recall"],
                        "macro_f1": report["macro avg"]["f1-score"],
                        "weighted_f1": report["weighted avg"]["f1-score"],
                        "majority_class": majority})
    return pd.DataFrame(results).set_index("model"), reports, matrices


def engineer_features(frame: pd.DataFrame) -> tuple[pd.DataFrame, float]:
    """Reproduce lecture 32 exactly, including its explicitly documented limitations.

    These whole-dataset aggregates are exploratory course features. They are not
    a point-in-time training pipeline. is_rejected and target encodings are helpers.
    """
    df = diagnostic_columns(frame)
    df["days_since_registration"] = (df.visit_date - df.registration_date).dt.days.abs()
    df["visit_frequency"] = df.groupby("patient_id")["visit_id"].transform("count")
    df["avg_los_per_patient"] = df.groupby("patient_id")["length_of_stay_hours"].transform("mean")
    df["provider_rejection_rate"] = df.groupby("insurance_provider")["is_rejected"].transform("mean")
    df["visit_month"] = df.visit_date.dt.month
    df["visit_dayofweek"] = df.visit_date.dt.dayofweek
    threshold = float(df.billed_amount.quantile(0.75))
    df["high_cost_visit_flag"] = df.billed_amount.gt(threshold).astype(int)
    return df, threshold


def save_table(frame: pd.DataFrame, path: Path, index: bool = False):
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=index)


def make_plots(frame: pd.DataFrame) -> dict[str, plt.Figure]:
    """Lectures 26–30: return figures so notebooks and the CLI share the charts."""
    df = diagnostic_columns(frame)
    figures = {}
    sns.set_theme(style="whitegrid", context="notebook")
    for column in ("department", "visit_type", "insurance_provider", "city"):
        fig, ax = plt.subplots(figsize=(9, 4))
        sns.countplot(data=df, x=column, order=df[column].value_counts().index, ax=ax, color="#4086a8")
        ax.set(title=f"Visits by {column.replace('_', ' ')}", ylabel="Visits")
        ax.tick_params(axis="x", rotation=30)
        figures[f"counts_{column}"] = fig
    for column, label in (("age", "Age at registration"), ("length_of_stay_hours", "Length of stay (hours)")):
        fig, ax = plt.subplots(figsize=(9, 4))
        sns.histplot(df[column], bins=30, kde=True, ax=ax, color="#4086a8")
        ax.set(title=f"Distribution: {label}", xlabel=label)
        figures[f"histogram_{column}"] = fig
    for column in ("length_of_stay_hours", "billed_amount", "payment_days"):
        fig, ax = plt.subplots(figsize=(9, 3))
        sns.boxplot(x=df[column], ax=ax, color="#82c4ae")
        ax.set_title(f"Outlier check: {column.replace('_', ' ')}")
        figures[f"boxplot_{column}"] = fig
    fig, ax = plt.subplots(figsize=(9, 7))
    sns.heatmap(df[CORRELATION_COLUMNS].corr(), annot=True, fmt=".2f", cmap="coolwarm",
                vmin=-1, vmax=1, center=0, square=True, ax=ax)
    ax.set_title("Pearson correlations — exploratory target encoding")
    figures["correlation_heatmap"] = fig
    fig, ax = plt.subplots(figsize=(8, 4))
    sns.boxplot(data=df, x="risk_score", y="length_of_stay_hours", order=["Low", "Medium", "High"],
                ax=ax, color="#82c4ae")
    ax.set_title("Length of stay by risk score")
    figures["los_by_risk"] = fig
    fig, ax = plt.subplots(figsize=(8, 4))
    rate = df.groupby("insurance_provider").is_rejected.mean().sort_values(ascending=False).mul(100)
    rate.plot.bar(ax=ax, color="#d3765c", rot=25)
    ax.set(title="Claim rejection rate by insurer", ylabel="Rejected (%)", xlabel="Insurance provider")
    figures["provider_rejection_rate"] = fig
    fig, ax = plt.subplots(figsize=(8, 4))
    df.risk_score.value_counts().reindex(["Low", "Medium", "High"]).plot.bar(ax=ax, rot=0, color="#4086a8")
    ax.set(title="Risk class distribution", ylabel="Visits", xlabel="Risk score")
    figures["risk_class_distribution"] = fig
    for figure in figures.values():
        figure.tight_layout()
    return figures


def run_eda(dataset: str, root: Path = ROOT) -> pd.DataFrame:
    output = dataset_paths(dataset, root)["output"]
    base = pd.read_csv(output / "model_table.csv")
    df = diagnostic_columns(base)
    directory = output / "eda"
    save_table(df.describe(include="all").T, directory / "descriptive_statistics.csv", index=True)
    save_table(df.isna().sum().to_frame("missing_count"), directory / "missing_values.csv", index=True)
    for column in ("department", "visit_type", "insurance_provider", "city", "risk_score", "claim_status"):
        save_table(df[column].value_counts().to_frame("count"), directory / f"counts_{column}.csv", index=True)
    save_table(outlier_table(df), directory / "outliers.csv", index=True)
    correlation = df[CORRELATION_COLUMNS].corr()
    save_table(correlation, directory / "correlations.csv", index=True)
    for target in ("risk_numeric", "claim_numeric"):
        save_table(correlation[target].drop(target).sort_values(ascending=False).to_frame("correlation"),
                   directory / f"correlations_{target}.csv", index=True)
    summary, reports, matrices = class_weight_demo(df)
    save_table(summary, directory / "class_weight_demo.csv", index=True)
    (directory / "classification_reports.json").write_text(json.dumps(reports, indent=2) + "\n")
    for name, matrix in matrices.items():
        labels = ["High", "Low", "Medium"]
        save_table(pd.DataFrame(matrix, index=labels, columns=labels), directory / f"confusion_{name}.csv", index=True)
    figures = make_plots(df)
    (output / "plots").mkdir(exist_ok=True)
    for name, figure in figures.items():
        figure.savefig(output / "plots" / f"{name}.png", dpi=140, bbox_inches="tight")
        plt.close(figure)
    enriched, threshold = engineer_features(df)
    enriched.to_csv(output / "model_table_engineered.csv", index=False)
    save_table(enriched[FEATURES].describe().T, directory / "engineered_feature_summary.csv", index=True)
    (output / "feature_metadata.json").write_text(json.dumps({
        "features": FEATURES, "high_cost_threshold": threshold,
        "base_columns": len(base.columns), "enriched_columns": len(enriched.columns),
        "diagnostic_helpers": ["risk_numeric", "claim_numeric", "is_rejected"],
        "limitations": ["Course aggregates use the entire dataset, including future rows.",
                        "Provider rejection rate uses outcome labels; exclude current/future outcomes for training.",
                        "abs(date difference) reproduces the lecture but hides invalid chronology; see data_quality.json.",
                        "High-cost quantile must be fitted using training data only in later modeling.",
                        "Approved amount and payment days are unavailable before claim outcome."]
    }, indent=2) + "\n")
    return summary


def compare_datasets(root: Path = ROOT) -> tuple[pd.DataFrame, pd.DataFrame]:
    metrics, quality = [], []
    for dataset in DATASETS:
        output = dataset_paths(dataset, root)["output"]
        summary = pd.read_csv(output / "eda/class_weight_demo.csv")
        summary.insert(0, "dataset", dataset)
        metrics.append(summary)
        audit = json.loads((output / "data_quality.json").read_text())
        quality.append({"dataset": dataset, **{k: v for k, v in audit.items() if not isinstance(v, dict)}})
    directory = root / "outputs/comparison"
    metrics, quality = pd.concat(metrics, ignore_index=True), pd.DataFrame(quality)
    save_table(metrics, directory / "class_weight_comparison.csv")
    save_table(quality, directory / "data_quality_comparison.csv")
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for ax, metric, title in zip(axes, ("accuracy", "high_risk_recall"), ("Training-data accuracy", "Training-data high-risk recall")):
        pivot = metrics.pivot(index="model", columns="dataset", values=metric)
        pivot.reindex(["majority_baseline", "unweighted", "balanced"]).plot.bar(ax=ax, rot=15, color=["#4086a8", "#d3765c"])
        ax.set(title=title, ylim=(0, 1), xlabel="Demonstration model")
    fig.suptitle("Original vs corrected teaching datasets — in-sample demonstration")
    fig.tight_layout()
    fig.savefig(directory / "class_weight_comparison.png", dpi=140, bbox_inches="tight")
    plt.close(fig)
    lines = ["# Recreated results through lecture 34", "",
             "Computed from the instructor's supplied CSVs. All demonstration metrics below are in-sample, not held-out test scores.", "",
             "| Dataset | Demonstration | Accuracy | High-risk recall | Macro F1 |",
             "|---|---|---:|---:|---:|"]
    for row in metrics.itertuples():
        lines.append(f"| {row.dataset} | {row.model} | {row.accuracy:.2%} | {row.high_risk_recall:.2%} | {row.macro_f1:.3f} |")
    lines += ["", "![Class-weight comparison](../outputs/comparison/class_weight_comparison.png)", "",
              "| Business-rule check | Original | Corrected |", "|---|---:|---:|"]
    indexed = quality.set_index("dataset")
    for key in ["visits_before_registration", "bills_before_visit", "paid_missing_approved_amount",
                "paid_missing_payment_days", "missing_approved_amount", "missing_payment_days"]:
        lines.append(f"| {key.replace('_', ' ')} | {indexed.loc['original', key]:,} | {indexed.loc['corrected', key]:,} |")
    lines += ["", "Each scenario contains a 25,000 × 20 SQL table and a 25,000 × 30 enriched table, plus a separate SQLite database, SQL/EDA reports, and 13 PNG charts.", "",
              "The original unweighted two-feature model collapses to the majority class. Class weights recover some high-risk cases while reducing overall training accuracy. On corrected data, balanced weighting raises high-risk recall relative to the unweighted model, again with an accuracy tradeoff.", "",
              "Both features and outcomes change between the supplied datasets, so this comparison does not isolate the causal effect of correcting labels. Feature-aggregate leakage and the absolute-date workaround are documented in [implementation notes](IMPLEMENTATION_NOTES.md)."]
    (root / "docs").mkdir(exist_ok=True)
    (root / "docs/RESULTS.md").write_text("\n".join(lines) + "\n")
    return metrics, quality


def run_all(root: Path = ROOT):
    for dataset in DATASETS:
        frame, _, audit = build_sql(dataset, root)
        print(f"{dataset}: {len(frame):,} visits, {len(frame.columns)} base columns; "
              f"{audit['visits_before_registration']:,} visits before registration")
        summary = run_eda(dataset, root)
        print(summary[["accuracy", "high_risk_recall"]].round(4).to_string())
    compare_datasets(root)
    print("Saved separate databases, tables, audits, figures, and the dataset comparison.")
