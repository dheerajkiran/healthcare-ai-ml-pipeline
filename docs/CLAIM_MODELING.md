# Claim modeling and artifact export through lecture 52

Notebook `07_Claim_Modeling_and_Exports.ipynb` recreates lectures 45–52. `train_claims.py` provides the same workflow without Jupyter and needs the corrected enriched table produced by the earlier notebooks or `run.py`. No new Python dependencies or external services are required.

## Features and prediction time

The claim target is the recorded `claim_status`: Paid, Pending, or Rejected. Billing date is used as the available proxy for the pre-submission decision, matching the instructor. Exclude `approved_amount` and `payment_days`; they are only known after claim processing. The observed `risk_score` is an input, assumed available at billing. This does not measure a two-model chain using predicted risk as the claim input.

The lecture comparison preserves the instructor's 18 predictors, including current final LOS, whole-dataset visit frequency/average LOS, whole-dataset insurer rejection rate, and a globally learned high-cost flag. The insurer rate contains current and future claim targets. A temporal split cannot repair these already-computed features. Treat the lecture scores and exported course pipelines as retrospective teaching artifacts.

The submission comparison uses 14 predictors. It drops final LOS (not assumed available when the bill is generated), average patient LOS, insurer rejection rate, and the global high-cost flag. It recomputes frequency from strictly earlier visits for that patient, excluding the current day. The count is frozen at visit time, which is a conservative historical input for later billing. Unlabeled earlier visits still count. Signed registration duration replaces the earlier absolute workaround, and invalid registration/visit/billing chronology raises an error.

Insurer rejection rate is excluded entirely from this comparison because the data has no outcome-resolution timestamp to establish when prior outcomes became known. A rate based only on earlier billing dates would still not establish that those claims had resolved. Similarly, the files cannot prove that all training labels were available at the temporal training cutoff. Pending is a recorded snapshot, not necessarily a final disposition. There is no invented adjudication delay or resolution timestamp.

Department, doctor, visit type, billed amount, and observed risk status are assumed available at billing. Static patient attributes do not have historical change timestamps. Repeated patients may appear in training and testing. These limitations remain even after removing the identified feature leaks.

## Models and evaluation

Sort by billing date and visit ID. The date at the 80% row position defines the holdout boundary; all bills on that date go to the test set. This produces approximately 80/20 partitions with strictly separate dates and differs slightly from the instructor's exact row slice. Reuse the same bill membership for every estimator and both feature protocols.

Each pipeline owns its own median numeric imputer, most-frequent categorical imputer, and unknown-safe one-hot encoder. All transforms are fitted on training rows only. Risk score is categorical; doctor ID remains numeric for course fidelity. No numeric scaling is added. Logistic Regression uses 1,000 iterations and balanced weights exactly as in lecture 50. In the verified run, it reaches that limit in both protocols and emits a convergence warning; these scores therefore describe nonconverged course baselines. More iterations or scaling would be a separate experiment. The exported Random Forest models are unaffected by this LR solver limit.

Random Forest uses 250 trees, depth 14, minimum split size 8, balanced weights, and seed 42. XGBoost uses 500 trees, depth 6, learning rate 0.05, subsample/column sampling 0.8, and seed 42. Its label encoder is fitted on training labels only: Paid=0, Pending=1, Rejected=2. Decode predictions before producing reports.

Compare against a training-derived majority baseline and inspect train accuracy, test accuracy, macro F1, weighted F1, per-class precision/recall/F1, rejection recall, and actual-Rejected/predicted-Paid errors. Matrix rows are actual labels and columns are predicted labels, ordered Paid/Pending/Rejected. Counts of these errors are not quantified revenue losses; payment timing and financial impact are not evaluated.

Every metric is recomputed from the supplied data, not copied from the transcript. Missing billing codes, coverage, pre-authorization, and documentation features limit the problem represented by this synthetic dataset. A historical rejection reason could be a feature only when it was already known; the current claim's eventual rejection reason is post-outcome information. Comparing models on this test set is exploratory and does not provide an untouched deployment-selection evaluation.

## Lecture 52 artifacts

The instructor explicitly saves Random Forest for both tasks, independently of the earlier comparisons. Preserve this choice in `models/risk_model.joblib` and `models/claim_model.joblib`; do not label them the best estimators or promote them to production. The risk RF is refitted deterministically on the same course training rows as notebook 06. The claim RF is the one trained in this workflow. Neither is refitted on the full dataset or the holdout.

Each Joblib file contains the fitted `Pipeline`: imputer, categorical encoder, and classifier. The pipelines predict string labels, so they do not need XGBoost's numeric label encoder. They expect already engineered feature columns. The raw-table joins, temporal history construction, and course-wide aggregates are not embedded in the pipelines.

Serialization writes a temporary file, reloads it, compares every held-out prediction with the in-memory model, then replaces the named artifact. `outputs/model_artifacts.json` records the number of checked rows, matching-prediction status, model SHA-256 hashes, and the schema hash. Tests also load both artifacts in a fresh Python process and compare complete holdout predictions with saved reports.

`outputs/feature_schema.json` retains the instructor's contract keys: `risk_model_features`, `claim_model_features`, both targets, both time columns, and `split_strategy`. Additive metadata records ordered inputs, numeric/categorical roles, training dtypes, output classes, actual date periods, row counts, the fixed RF export policy, source-table hash, and feature limitations. Required columns must be supplied; missing predictor values within those columns are imputed. Unknown categories are handled by the fitted encoder. This metadata supports later API implementation; it is not itself an API request validator.

Claim reports and charts are written under `outputs/claims/{lecture,submission}/`, with measured results in `docs/CLAIM_RESULTS.md`. All new instructor references and transcripts are checksummed. MLflow begins in lecture 53; registry, serving, and deployment remain later-course work.
