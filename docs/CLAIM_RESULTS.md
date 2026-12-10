# Claim-outcome results through lecture 52

Computed on the supplied corrected synthetic dataset. Lecture predictors include whole-dataset aggregates and an outcome-derived insurer rate; the separate submission comparison excludes them.

| Protocol | Model | Train accuracy | Test accuracy | Macro F1 | Weighted F1 | Rejected recall | Rejected → Paid errors |
|---|---|---:|---:|---:|---:|---:|---:|
| lecture | majority_baseline | 54.33% | 55.45% | 0.2378 | 0.3956 | 0.00% | 1044 |
| lecture | logistic_regression | 48.43% | 40.89% | 0.3615 | 0.4222 | 45.69% | 338 |
| lecture | random_forest | 85.86% | 50.31% | 0.4065 | 0.4906 | 30.84% | 504 |
| lecture | xgboost | 76.89% | 54.23% | 0.3565 | 0.4707 | 14.66% | 796 |
| submission | majority_baseline | 54.33% | 55.45% | 0.2378 | 0.3956 | 0.00% | 1044 |
| submission | logistic_regression | 48.11% | 42.92% | 0.3855 | 0.4444 | 37.84% | 354 |
| submission | random_forest | 84.91% | 50.27% | 0.4091 | 0.4913 | 33.24% | 496 |
| submission | xgboost | 74.91% | 54.17% | 0.3627 | 0.4753 | 14.85% | 762 |

Billing-date training: 19,979 rows, 2025-01-28 to 2026-01-16. Test: 5,021 rows, 2026-01-17 to 2026-01-20.

![Submission comparison](../outputs/claims/submission/model_comparison.png)

Compare every model against the training-derived majority baseline and examine rejection recall. Accuracy alone can reward predicting Paid for most claims. These fields do not establish why real claims are rejected; billing codes, policy coverage, pre-authorization, and documentation are absent. Pending is a recorded snapshot status, not necessarily a final outcome.

Lecture 52 exports the course Random Forest pipelines for both tasks, independently of which model wins a comparison. These are educational retrospective artifacts. The observed risk_score is an input to the claim model; this is not an evaluated chain of risk predictions feeding claim predictions. See [claim modeling and artifact notes](CLAIM_MODELING.md).
