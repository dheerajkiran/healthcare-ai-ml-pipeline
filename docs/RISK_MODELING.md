# Visit-risk modeling through lecture 44

Notebook `06_Risk_Modeling.ipynb` continues from corrected EDA. `train_risk.py` provides the same reusable workflow without Jupyter. No external tracking server or cloud service is needed.

## Two explicit feature protocols

The lecture comparison uses the instructor's exact 14 predictors and model settings. It preserves numeric doctor IDs, numeric median imputation, most-frequent categorical imputation, and one-hot encoding with unknown categories ignored. Each model has its own preprocessor. No class-report values or winner are hard-coded. Logistic Regression uses 4,000 iterations as narrated in lecture 40; the downloaded reference uses 1,000. Convergence warnings remain visible.

The lecture predictors include final length of stay, whole-dataset patient visit counts, and whole-dataset average LOS. A future-held-out row split cannot remove the future information already embedded in these features. Therefore `outputs/risk/lecture/` is a retrospective course comparison, not an arrival-time generalization estimate.

The arrival comparison removes final LOS and average LOS. It recomputes visit frequency from strictly earlier visits for that patient and excludes same-day visits because timestamps have only day precision. Earlier visits with missing risk labels still contribute to observed visit history. Registration duration is signed; negative durations raise an error. No outcome data contributes to these predictors. During testing, newly observed visits may update the historical count for later visits. Department, assigned doctor, and visit type are assumed available when predicting. This assumption must be checked against a real workflow.

Numeric doctor IDs match the course, but encode an arbitrary order. Repeated patients may occur in both partitions. This evaluates later visits in a known population and is not an unseen-patient evaluation. Age and chronic status are supplied as static teaching-data attributes; there is no timestamped clinical history that establishes their historical availability.

## Temporal split and model comparison

Sort by visit date and visit ID for deterministic same-day ordering. Select the date at the 80% row position, put all earlier dates in training, and put the complete cutoff day in testing. This differs slightly from the instructor's exact 20,000/5,000 row split and ensures strictly separated date ranges. Both protocols and all models use identical visit membership.

Fit imputers, one-hot vocabulary, model parameters, and XGBoost's target vocabulary using training data only. Labels encode alphabetically: High=0, Low=1, Medium=2. Decode XGBoost predictions for human-readable reports. Confusion matrices consistently use rows=actual, columns=predicted, ordered High/Low/Medium.

Models include a majority-class baseline, balanced Logistic Regression, Random Forest (200 trees, depth 8, split 20, leaf 10, balanced subsample), and XGBoost (500 trees, depth 6, learning rate 0.05, row/column subsampling 0.8). Seed 42 is an arbitrary fixed seed for repeatability, not a specially reliable number. No scaler is added, matching the modeling lesson. Numeric scaling can improve LR conditioning but would be a separate experiment.

Compare train accuracy, test accuracy, macro F1, weighted F1, high-risk recall, and high-to-low errors. Full reports include per-class precision, recall, F1, and support. A small accuracy gap does not rule out leakage or establish clinical safety. There is no universal acceptable overfitting gap or production-ready accuracy threshold.

## Lecture 44: randomized tuning

The instructor's parameter space contains 108 Random Forest combinations. Sample 10 with seed 42 and score weighted F1 across three expanding windows. Tuning is performed on the arrival protocol only. The preprocessor is inside the pipeline and is refitted in each fold. Folds use distinct dates, so every training date is strictly earlier than every corresponding validation date. The final temporal test set is never passed to `RandomizedSearchCV`.

`cv=3` for classification normally uses StratifiedKFold with `shuffle=False`; the narration incorrectly describes default random shuffling. It still does not enforce forward-only training, because training folds can contain later dates than validation folds. The original default-CV experiment is preserved in the reference notebook but is not executed here. Its reported 44% outcome is not asserted to reproduce, and a single hyperparameter such as leaf size 1 does not by itself prove overfitting.

Weighted F1 weights classes by their support. It does not give minority classes equal weight or guarantee minority recall. Inspect macro F1 and high-risk recall alongside it. Candidate selection uses CV weighted F1; the best estimator is refit on the complete training partition and then evaluated on the outer test set. Comparing many models on this same test period is exploratory; choosing a deployment model repeatedly from these results would require another untouched evaluation period.

## Saved artifacts and scope

Each protocol writes `model_comparison.csv`, JSON classification reports, CSV confusion matrices, visit-level predictions, `split_membership.csv`, `run_metadata.json`, and a comparison chart. Arrival tuning also writes `tuning_results.csv` and `cv_folds.csv`. Source feature data and previous outputs are preserved. All saved source references are checksummed in `reference/source_manifest.json`.

The dataset contains synthetic teaching examples. The measured results support reproducing the course and examining model behavior; they are not clinical validation. Claim modeling begins in lecture 45. Model serialization/schema export and MLflow belong to later lectures, so no serving artifact or clinical deployment is claimed through lecture 44.
