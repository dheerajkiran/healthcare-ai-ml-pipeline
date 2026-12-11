# Reproduction decisions and limits

## Fidelity and source provenance

The reference branch is `3-eda-layer` at commit `62d86dbe2b8849fcfd22a7a032f4674252f229eb`. Six raw CSVs and the three instructor notebooks are preserved byte-for-byte. The SHA-256 manifest allows their integrity to be checked. The recreated SQL and EDA notebooks follow the instructor's cells and add explicit lecture boundaries, portable paths, and explanations. SQL statements are also available separately under `sql/`.

The CSVs are synthetic teaching data, as the transcripts explain. The source README calls them real hospital data in its introduction, but that is not a verified description of these files. The corrected-data generator and clinical rule engine are not provided on this branch. Recreating their exact internals would require inventing information, so the supplied corrected files are the source of truth.

## Dates, outputs, and repeatability

Corrected patients and visits use US month/day/year strings while other dates use ISO strings. Parsing uses `format="mixed"` with the source's month-first interpretation. Non-null values that cannot be parsed raise an explicit error. Dates are normalized to ISO before SQLite ingestion, so chronological ordering is not lexical sorting of US date strings.

The source notebooks write to the same `hospital.db` and `model_table.csv`. Here each scenario gets its own database and output directory. The 20-column SQL snapshot and the 30-column enriched table are separate files, which makes reruns independent of whether feature engineering already ran.

## Missing data and chronology

Lectures 20 and 24 initially describe missing approved amounts/payment days as expected, but lecture 25 identifies paid claims with missing values. Therefore missingness is counted both overall and conditional on claim status. The audit also measures registration-before-visit and visit-before-billing rules, nulls, duplicate keys, orphan relationships, and implausible LOS/payment ranges.

Lecture 32 uses an absolute date difference as a quick fix. The same feature is reproduced, but the signed chronology violations remain in the audit. Taking an absolute value does not repair a wrong registration or visit date. The original and corrected source data are never rewritten to force a desired outcome.

The table relationships are conceptual keys. Pandas `to_sql(..., if_exists="replace")` does not create foreign-key or primary-key constraints. The project checks key uniqueness, referential consistency, and one-row-per-visit join cardinality explicitly.

## Financial denominators

The instructor's `revenue_realization.sql` filters `approved_amount IS NOT NULL` before summing both billed and approved amounts. Its ratio therefore covers that subset of bills. `revenue_realization_all_claims.csv` additionally reports known approvals divided by *all* billed amounts, with the number of unknown approvals. Missing approval is not asserted to mean a final zero recovery, and approved amounts are not necessarily actual cash receipts.

## Statistical interpretation

- Tukey's 1.5 × IQR fences flag observations to investigate; they do not prove data entry errors. Long admissions and large bills can be legitimate. No outlier rows are deleted.
- A negative lower fence is a mathematical threshold. It does not indicate that negative observations exist.
- Logistic regression does not require predictors to be normally distributed.
- Pearson correlation measures linear association. A near-zero value does not prove that no useful relationship exists. Mapping Paid/Pending/Rejected to 0/1/2 imposes an arbitrary ordering; results are diagnostic and encoding-dependent.
- Strong department association can be valid signal. It becomes leakage when it conveys information unavailable at the intended decision time or improperly exposes outcomes.
- The differences in the original and corrected data include demographics, chronology, visits, billing, and labels. Therefore changes in measured performance cannot be isolated to label correction alone.

## Class imbalance demonstration

The majority baseline, unweighted logistic regression, and balanced logistic regression are all evaluated on the same rows used to fit the demonstration. Metrics are recomputed, including per-class precision/recall/F1, macro and weighted F1, accuracy, and confusion matrices. `zero_division=0` defines metrics when a class receives no predictions without suppressing convergence warnings.

These scores reproduce the lesson about majority-class collapse and the accuracy/recall tradeoff; they are not generalization estimates. Full model development, time-based evaluation, Random Forest, XGBoost, and tuning are implemented separately in notebook 06 for lectures 35–44. See [risk modeling notes](RISK_MODELING.md) for the retrospective versus arrival protocols.

## Seven features and three helpers

| Feature | Course calculation | Requirement before later modeling |
|---|---|---|
| days_since_registration | Absolute days between visit and registration | Investigate negative signed durations rather than hiding them |
| visit_frequency | Count all visits per patient | Use only visits known at prediction time |
| avg_los_per_patient | Average all LOS per patient | Use earlier completed stays, excluding current/future final LOS |
| provider_rejection_rate | Mean `is_rejected` per insurer over all rows | Use outcomes known previously; exclude current targets and future outcomes |
| visit_month | Month from visit date | Verify availability and value empirically |
| visit_dayofweek | Weekday from visit date, Monday=0 | Verify availability and value empirically |
| high_cost_visit_flag | Bill greater than the dataset's 75th percentile | Bill must be available; learn threshold on training data only |

`risk_numeric`, `claim_numeric`, and `is_rejected` are target-derived analysis helpers, not predictors. Actual final LOS and billed amount are unavailable at patient arrival. The correct feature set depends on whether prediction occurs at arrival, during the visit, at discharge, or before claim submission.

Lecture 34 discusses feature importance, cross-validation, precision/recall/F1, and simplifying models. The recreation explains those principles without claiming an experiment that was not performed by lecture 34. Later validation should use appropriate future-held-out data, fit transforms within training boundaries, and compare adding/removing features under the same evaluation protocol.

## Serving audit and drift, lectures 92–98

Notebook 11 adds structured background prediction audit, normalized input hashes, exact cached MLflow version serving, training-only fixed bins, and the working PSI endpoint. Separate numeric bin telemetry resolves the instructor demonstration's inability to compute feature distributions from input hashes. Task, source, version, run, and baseline identity prevent mixing populations across models. Empty/short windows and missing baselines remain explicit states; zero bins are smoothed and distributions renormalized. Drift recommends data/label review and candidate evaluation, without automatically retraining or promoting a model. See [monitoring notes](MONITORING.md) for the single-worker logging limits and synthetic-data qualifications.

## Final local completion, lectures 99–123

The implementation adds separate model-compatible Docker images, Compose health/dependency wiring, meaningful route/schema/artifact tests, fresh-environment CI contracts, scoped S3/ECR/OIDC templates, explicit EKS configuration, immutable tested-commit delivery, and verified local Kubernetes applications. Both actual Gradio callbacks and model probability outputs are exercised on Docker and Kubernetes. Cloud resources, S3/ECR transfers, hosted Actions, and GitHub publishing remain deferred under the final local-only instruction. See [deployment guide](DEPLOYMENT.md).
