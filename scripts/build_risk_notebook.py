"""Build the annotated lectures 35–44 notebook (no execution here)."""
from build_notebooks import bootstrap, code, md, write


def main():
    cells = [md('''# Visit-risk modeling — lectures 35–44
Continue after notebook **04** (corrected EDA); notebook **05** explains feature limitations.
We build Model A: predict `risk_score` (High / Low / Medium).
Claim modeling starts in lecture 45; model serialization is covered later.

This notebook first reproduces the instructor's **14-feature retrospective protocol**,
then measures a **12-feature arrival protocol** and tunes its Random Forest using
forward-only CV. Scores come from the supplied synthetic data, not the transcript.
The course features include final LOS and dataset-wide aggregates, so that first
comparison does not establish prediction performance at arrival.'''), bootstrap(),
        md('''## 35–36 · Task and imports
`Pipeline` chains preprocessing and the classifier. `ColumnTransformer` routes
numeric and categorical inputs. Every model gets a separate transformer.
`LabelEncoder` is needed for XGBoost targets; LR and RF keep string labels.
JSON saves reports. Joblib is introduced by the course for later model persistence.
Warnings remain visible.'''),
        code('''import json
import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, LabelEncoder
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score, f1_score
from sklearn.model_selection import RandomizedSearchCV, TimeSeriesSplit
from xgboost import XGBClassifier
from src import risk

get_ipython().run_line_magic("matplotlib", "inline")
df = pd.read_csv(ROOT / "outputs/corrected/model_table_engineered.csv")
print("Corrected enriched table:", df.shape)
display(df.head(3))'''),
        md('''## 37 · Select features for the risk task
The instructor selects 14 columns and excludes billed amount, approvals,
claim status, payment days, high-cost flag, and insurer rejection rate.
The raw dates and IDs retained below are for splitting/audit, not predictors.
Missing labels/dates are dropped; missing predictors are imputed in the pipeline.

**Availability caveat:** final length of stay is known after the visit.
`visit_frequency` and `avg_los_per_patient` in notebook 04 summarize the entire
dataset, including future visits. We retain them only in the lecture comparison.
Doctor ID is treated numerically to match the instructor; that imposes an
arbitrary ordering and should be revisited for a deployed model.'''),
        code('''risk_df, risk_features = risk.prepare_data(df, protocol="lecture")
risk_target = risk.TARGET
print("Course predictors:", len(risk_features))
display(pd.Series(risk_features, name="predictor"))
display(risk_df.head(3))'''),
        md('''## 38 · Time-based train/test split
Sort oldest to newest; use approximately the earliest 80% for training.
Unlike a simple row slice, this implementation puts the entire cutoff day
in the test set. The fraction may differ slightly from 80/20, and train dates
are strictly earlier than test dates. Patients can recur in both sets; this
tests future visits in the same patient population, not unseen-patient transfer.'''),
        code('''risk_train, risk_test = risk.chronological_split(risk_df)
X_train_risk, X_test_risk = risk_train[risk_features], risk_test[risk_features]
y_train_risk, y_test_risk = risk_train[risk_target], risk_test[risk_target]
for name, table in [("train", risk_train), ("test", risk_test)]:
    print(name, table[risk_features].shape, table.visit_date.min().date(), "→", table.visit_date.max().date())
    display(table[risk_target].value_counts().rename("count").to_frame())
assert risk_train.visit_date.max() < risk_test.visit_date.min()'''),
        md('''## 39 · Preprocessing pipeline
Numeric: median imputation. Categorical: most frequent imputation and one-hot
encoding, with unseen categories ignored. Fit on training rows only.
The lecture does not scale numeric predictors; we preserve that choice.
Unscaled magnitudes can slow LR convergence; its iteration limit is 4,000,
as stated in the transcript (the reference notebook uses 1,000).'''),
        code('''risk_preprocessor = risk.make_preprocessor(risk_features)
risk_models = risk.make_models(risk_features)
display(risk_preprocessor)

def show_result(name, model, encoder=None):
    metrics, report, matrix, _ = risk.evaluate(
        model, risk_train, risk_test, risk_features, encoder)
    display(pd.Series(metrics, name=name).to_frame())
    display(pd.DataFrame(report).T)
    display(matrix.rename_axis("actual").rename_axis("predicted", axis=1))

majority = risk_models["majority_baseline"].fit(X_train_risk, y_train_risk)
show_result("majority_baseline", majority)'''),
        md('''## 40 · Logistic Regression baseline
Balanced class weights change the training objective. Evaluate on training
and later test visits. Report per-class recall and macro F1 alongside accuracy
and weighted F1. Weighted F1 still weights classes by their support; it does
not give all classes equal importance or guarantee good high-risk recall.'''),
        code('''risk_baseline_model = risk_models["logistic_regression"]
risk_baseline_model.fit(X_train_risk, y_train_risk)
show_result("logistic_regression", risk_baseline_model)'''),
        md('''## 41 · Random Forest
200 trees; depth 8; minimum split 20; minimum leaf 10;
`balanced_subsample`; seed 42. These constraints limit model complexity,
but do not guarantee freedom from overfitting.'''),
        code('''risk_rf_model = risk_models["random_forest"]
risk_rf_model.fit(X_train_risk, y_train_risk)
show_result("random_forest", risk_rf_model)'''),
        md('''## 42 · Label encoding for XGBoost
Fit the target vocabulary on training labels only. Alphabetical encoding is
High=0, Low=1, Medium=2; the numbers do not encode severity.
Keep the LR/RF targets unchanged and decode predictions before reporting.'''),
        code('''risk_label_encoder = LabelEncoder().fit(y_train_risk)
y_train_risk_xgb = risk_label_encoder.transform(y_train_risk)
y_test_risk_xgb = risk_label_encoder.transform(y_test_risk)
print(dict(zip(risk_label_encoder.classes_, risk_label_encoder.transform(risk_label_encoder.classes_))))
assert list(risk_label_encoder.classes_) == risk.LABELS'''),
        md('''## 43 · XGBoost and measured comparison
500 trees, depth 6, learning rate 0.05, row/column subsampling 0.8;
three-class `multi:softmax`, seed 42. Use exactly the same split as LR/RF.
Confusion matrices use rows=actual, columns=predicted in High/Low/Medium order.
The high-to-low error count is reported explicitly.

Compare the measured metrics; do not assume XGBoost wins. No fixed train/test
gap or accuracy threshold proves clinical readiness.'''),
        code('''risk_xgb_model = risk_models["xgboost"]
risk_xgb_model.fit(X_train_risk, y_train_risk_xgb)
show_result("xgboost", risk_xgb_model, risk_label_encoder)
lecture_summary = risk.save_run(risk_train, risk_test, risk_features, risk_models,
    risk_label_encoder, ROOT / "outputs/risk/lecture", protocol="lecture")
display(lecture_summary)
display(Image(filename=str(ROOT / "outputs/risk/lecture/model_comparison.png")))'''),
        md('''## Check the decision time before tuning
For the arrival comparison, remove current final LOS and average final LOS.
Recompute `visit_frequency` as strictly earlier visits for that patient.
Visits on the same date cannot inform each other because no time of day is
available. This history uses prior visits as they become observed during the
test period; it never uses risk/claim outcomes or future visits.
Keep a signed registration duration, rejecting negative chronology.

The resulting 12 predictors assume department, doctor, and visit type are
known at the decision time. This remains a teaching experiment on synthetic
labels. In real data, historical availability and deployment workflow need
separate validation.'''),
        code('''arrival_df, arrival_features = risk.prepare_data(df, protocol="arrival")
arrival_train, arrival_test = risk.chronological_split(arrival_df)
assert arrival_train.visit_id.tolist() == risk_train.visit_id.tolist()
assert arrival_test.visit_id.tolist() == risk_test.visit_id.tolist()
print("Arrival predictors:", arrival_features)
arrival_models, arrival_encoder = risk.fit_models(arrival_train, arrival_features)
arrival_summary = risk.save_run(arrival_train, arrival_test, arrival_features,
    arrival_models, arrival_encoder, ROOT / "outputs/risk/arrival", protocol="arrival")
display(arrival_summary)'''),
        md('''## 44 · Hyperparameter tuning with forward-only validation
Tune the arrival Random Forest using the instructor's 108-combination parameter
space, 10 sampled combinations, three expanding temporal folds, and weighted F1.
This is 30 CV fits plus a final refit. The entire preprocessing pipeline is
refitted inside each training fold. The outer test data never enters the search.

**Correction to the narration:** for classification, `cv=3` normally selects
StratifiedKFold with `shuffle=False`; it does not randomly shuffle by default.
It can still train on future rows while validating past rows. Use expanding
windows over distinct dates to enforce train-on-past/validate-on-future.
The claim that a tuned model must collapse to 44% is not a reproducible rule.
Weighted F1 can still favor common classes; inspect high-risk recall separately.
We do not run the known temporally invalid CV protocol.'''),
        code('''rf_random_search, temporal_folds = risk.tune_random_forest(
    arrival_train, arrival_features, n_iter=10, n_jobs=1)
print("Best CV weighted F1:", rf_random_search.best_score_)
print("Best parameters:", rf_random_search.best_params_)
arrival_summary = risk.save_run(arrival_train, arrival_test, arrival_features,
    arrival_models, arrival_encoder, ROOT / "outputs/risk/arrival", protocol="arrival",
    search=rf_random_search, folds=temporal_folds)
display(pd.read_csv(ROOT / "outputs/risk/arrival/cv_folds.csv"))
display(arrival_summary)
display(Image(filename=str(ROOT / "outputs/risk/arrival/model_comparison.png")))
risk.write_results(ROOT)'''),
        md('''## Outputs and interpretation
`outputs/risk/{lecture,arrival}/` contains model comparisons, full class reports,
confusion matrices, visit-level test predictions, split membership, run metadata,
and charts. The arrival folder also contains candidate scores and CV boundaries.
Use CV for parameter selection; the later test period is a teaching comparison,
and repeatedly selecting models on it would require another untouched evaluation set.

Course and arrival scores answer different questions. A temporal row split alone
does not fix features computed using future information. Neither high accuracy nor
a small training/test gap establishes safe clinical deployment.
Lecture 45 begins the separate claim-outcome modeling task.''')]
    write("06_Risk_Modeling.ipynb", cells)
    print("Built risk modeling notebook (lectures 35–44).")


if __name__ == "__main__":
    main()
