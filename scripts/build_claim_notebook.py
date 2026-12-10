"""Build the annotated claim-modeling and export notebook, lectures 45–52."""
from build_notebooks import bootstrap, code, md, write


def main():
    cells = [md('''# Claim-outcome modeling and model exports — lectures 45–52
Continue after notebook **06**. Model B predicts `claim_status`:
Paid / Pending / Rejected. Its time axis is **billing date**, unlike Model A's
visit date. The source is the corrected 25,000 × 30 enriched table.

We recreate the instructor's 18-feature comparison, add a conservative
14-feature submission comparison, and export the two course Random Forest
pipelines plus a documented feature schema. Metrics are computed here;
transcript percentages and a particular winning model are never assumed.'''), bootstrap(),
        md('''## 45 · State the prediction decision
The finance team wants to identify rejection-prone claims before submission.
`approved_amount` and `payment_days` are post-outcome fields and are excluded.
Billing date is the available proxy for the submission event. Pending is a
recorded status snapshot; the files contain no final adjudication timestamp.

Avoiding these two columns alone does not remove leakage: the earlier EDA's
insurer rejection rate contains current/future claim outcomes, and patient
aggregates and the high-cost threshold were computed over the whole dataset.
The first comparison preserves these features for course fidelity and is
explicitly retrospective.'''),
        code('''import json
import joblib
import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder
from src import claims, artifacts

get_ipython().run_line_magic("matplotlib", "inline")
df = pd.read_csv(ROOT / "outputs/corrected/model_table_engineered.csv")
print("Corrected source:", df.shape)
display(df.head(3))'''),
        md('''## 46 · Define the 18 claim predictors
Use demographics, visit characteristics, observed risk score, billed amount,
and the course's engineered features. IDs/dates remain for audit and splitting,
never as extra predictors. Drop only missing claim labels and billing dates;
missing predictors are handled by the training-fitted imputers.

`risk_score` is an observed categorical input, assumed known at billing.
This comparison does not evaluate a chain of predicted risk scores feeding
the claim model. Billed amount is assumed known before submission.'''),
        code('''claim_df, claim_features = claims.prepare_data(df, protocol="lecture")
claim_target = claims.TARGET
print("Claim rows:", len(claim_df), "predictors:", len(claim_features))
display(pd.Series(claim_features, name="predictor").to_frame())
assert not {"claim_status", "approved_amount", "payment_days"} & set(claim_features)'''),
        md('''## 47 · Measure class distribution
Count and percentage describe the imbalance. Compare each later model with
a majority-class predictor trained on the same training partition; accuracy
may improve simply by predicting Paid more often.'''),
        code('''distribution = claim_df[claim_target].value_counts().reindex(claims.LABELS)
display(pd.DataFrame({"count": distribution, "percent": (100 * distribution / distribution.sum()).round(2)}))'''),
        md('''## 48 · Split by billing date
Use approximately the earliest 80% for training and the latest 20% for testing.
Keep all bills on the cutoff day in the test set, as in the risk notebook.
Visits and billing events have different dates; do not reuse the risk split.
Patients can recur across partitions. The dataset lacks outcome-resolution
timestamps, so it cannot establish that every training label had resolved
before the test period.'''),
        code('''claim_train, claim_test = claims.split_data(claim_df)
X_train_claim, X_test_claim = claim_train[claim_features], claim_test[claim_features]
y_train_claim, y_test_claim = claim_train[claim_target], claim_test[claim_target]
for name, table in [("train", claim_train), ("test", claim_test)]:
    print(name, table[claim_features].shape, table.billing_date.min().date(), "→", table.billing_date.max().date())
    display(table[claim_target].value_counts().rename("count").to_frame())
assert claim_train.billing_date.max() < claim_test.billing_date.min()'''),
        md('''## 49 · Build the preprocessing pipeline
Numeric median imputation; categorical mode imputation and unknown-safe
one-hot encoding. Treat `risk_score` as categorical. Each model owns an
independent preprocessor, fitted only on training rows.
Preserve numeric doctor IDs and unscaled numeric inputs from the instructor.
Those choices can impair LR conditioning; convergence warnings remain visible.'''),
        code('''claim_models = claims.make_models(claim_features)
display(claim_models["logistic_regression"].named_steps["preprocessor"])

def show_result(name, model, encoder=None):
    metrics, report, matrix, _ = claims.evaluate(
        model, claim_train, claim_test, claim_features, encoder)
    display(pd.Series(metrics, name=name).to_frame())
    display(pd.DataFrame(report).T)
    display(matrix.rename_axis("actual").rename_axis("predicted", axis=1))'''),
        md('''## 50 · Logistic Regression baseline
Use 1,000 iterations and balanced class weights, matching the source.
Report train/test accuracy, weighted F1, macro F1, rejection recall, and
actual-Rejected/predicted-Paid errors. Balanced weights do not guarantee
good rejection recall. A predicted Paid claim is not a revenue guarantee.'''),
        code('''claim_models["majority_baseline"].fit(X_train_claim, y_train_claim)
show_result("majority_baseline", claim_models["majority_baseline"])
claim_baseline_model = claim_models["logistic_regression"]
claim_baseline_model.fit(X_train_claim, y_train_claim)
show_result("logistic_regression", claim_baseline_model)'''),
        md('''## 51 · Compare Random Forest and XGBoost
RF: 250 trees, depth 14, minimum split 8, balanced weights, seed 42.
XGBoost: 500 trees, depth 6, learning rate 0.05, row/column subsampling 0.8.
Fit XGBoost's label vocabulary on training labels only: Paid=0, Pending=1,
Rejected=2. Keep the original string targets for LR/RF and decode XGBoost's
predictions before reporting. All models use identical test bills.'''),
        code('''claim_rf_model = claim_models["random_forest"]
claim_rf_model.fit(X_train_claim, y_train_claim)
show_result("random_forest", claim_rf_model)

claim_label_encoder = LabelEncoder().fit(y_train_claim)
print("XGBoost label mapping:", dict(zip(claim_label_encoder.classes_, claim_label_encoder.transform(claim_label_encoder.classes_))))
assert list(claim_label_encoder.classes_) == claims.LABELS
claim_xgb_model = claim_models["xgboost"]
claim_xgb_model.fit(X_train_claim, claim_label_encoder.transform(y_train_claim))
show_result("xgboost", claim_xgb_model, claim_label_encoder)

lecture_summary = claims.save_run(claim_train, claim_test, claim_features,
    claim_models, claim_label_encoder, ROOT / "outputs/claims/lecture", "lecture")
display(lecture_summary)
display(Image(filename=str(ROOT / "outputs/claims/lecture/model_comparison.png")))'''),
        md('''### Interpret signal limits and compare conservative submission features
The synthetic data lacks procedure/diagnosis codes, policy coverage,
pre-authorization, and documentation details. A weak rejection score does not
prove that a more complex algorithm will solve missing signal. Historical
rejection reasons could be useful; the current claim's eventual reason would
be another post-outcome leak.

The separate submission comparison drops insurer rejection rate (no outcome
resolution dates exist), average patient LOS, global high-cost flag, and final
LOS (not assumed available at billing). Recompute frequency using strictly
earlier visits, excluding the current day; preserve signed registration days.
These 14 inputs avoid those particular leaks. The observed risk score is still
assumed available at billing. Labels are teaching-data snapshots, not a
validated event-time claims dataset.'''),
        code('''submission_df, submission_features = claims.prepare_data(df, protocol="submission")
submission_train, submission_test = claims.split_data(submission_df)
assert submission_train.bill_id.tolist() == claim_train.bill_id.tolist()
assert submission_test.bill_id.tolist() == claim_test.bill_id.tolist()
submission_models, submission_encoder = claims.fit_models(submission_train, submission_features)
submission_summary = claims.save_run(submission_train, submission_test, submission_features,
    submission_models, submission_encoder, ROOT / "outputs/claims/submission", "submission")
display(submission_summary)
display(Image(filename=str(ROOT / "outputs/claims/submission/model_comparison.png")))
claims.write_results(ROOT)'''),
        md('''## 52 · Save both fitted course pipelines and the feature schema
The instructor explicitly exports **Random Forest for both tasks**, independently
of which model wins the score comparison. Preserve that choice and record it.
The exported risk pipeline has 14 retrospective course predictors; the claim
pipeline has 18. They contain fitted imputers, encoders, and classifiers.
Both predict readable string labels, so no separate target encoder is required.

The risk RF is deterministically refitted on its original training partition;
the claim RF was fitted above. Neither is refit on the held-out period. Save
with Joblib, reload, and compare every held-out prediction before replacing
each artifact. The schema retains the instructor's seven contract keys and
adds types, classes, actual periods, feature semantics, and limitations.
The JSON manifest records artifact hashes and round-trip checks.

These pipelines accept **already engineered feature columns**, not raw patient,
visit, and billing tables. Feature construction remains a separate step.
The course aggregate features cannot be justified as pre-submission/arrival
inputs merely by serializing them; the exports remain teaching artifacts.'''),
        code('''course_claim_run = {"train": claim_train, "test": claim_test,
    "features": claim_features, "models": claim_models, "encoder": claim_label_encoder}
feature_schema, artifact_manifest = artifacts.export_course_models(course_claim_run, ROOT)
display(pd.DataFrame(artifact_manifest["models"]).T)
print("Saved models/risk_model.joblib and models/claim_model.joblib")
print("Saved outputs/feature_schema.json and outputs/model_artifacts.json")

# A prediction call uses fitted preprocessing; no fit call is needed after loading.
restored_claim = joblib.load(ROOT / "models/claim_model.joblib")
sample = claim_test[feature_schema["claim_model_features"]].head(3)
display(sample)
print("Reloaded predictions:", restored_claim.predict(sample))
assert np.array_equal(restored_claim.predict(sample), claim_rf_model.predict(sample))'''),
        md('''## Completed through lecture 52
`outputs/claims/{lecture,submission}/` includes comparisons, per-class reports,
confusion matrices, predictions, class distributions, split membership,
metadata, and charts. `docs/CLAIM_RESULTS.md` summarizes the measured results.
The two model files and feature schema are ready to inspect locally.
Export does not establish clinical or financial reliability. MLflow begins
in lecture 53; serving and deployment follow later.''')]
    write("07_Claim_Modeling_and_Exports.ipynb", cells)
    print("Built claim modeling/export notebook (lectures 45–52).")


if __name__ == "__main__":
    main()
