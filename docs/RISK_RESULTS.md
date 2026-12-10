# Visit-risk results through lecture 44

Computed from the corrected synthetic teaching data. The lecture protocol uses retrospective features; the arrival protocol removes final LOS and uses strictly earlier visit counts.

| Protocol | Model | Train accuracy | Test accuracy | Macro F1 | Weighted F1 | High recall | High → Low errors |
|---|---|---:|---:|---:|---:|---:|---:|
| lecture | majority_baseline | 46.83% | 47.36% | 0.2143 | 0.3044 | 0.00% | 862 |
| lecture | logistic_regression | 92.69% | 93.02% | 0.9296 | 0.9304 | 94.43% | 0 |
| lecture | random_forest | 93.86% | 93.34% | 0.9323 | 0.9334 | 93.50% | 0 |
| lecture | xgboost | 99.40% | 95.43% | 0.9541 | 0.9544 | 93.85% | 0 |
| arrival | majority_baseline | 46.83% | 47.36% | 0.2143 | 0.3044 | 0.00% | 862 |
| arrival | logistic_regression | 91.71% | 91.05% | 0.9106 | 0.9110 | 93.39% | 0 |
| arrival | random_forest | 92.31% | 91.51% | 0.9172 | 0.9150 | 93.04% | 0 |
| arrival | xgboost | 97.68% | 92.44% | 0.9252 | 0.9247 | 92.00% | 0 |
| arrival | random_forest_tuned | 94.16% | 92.65% | 0.9274 | 0.9269 | 92.58% | 0 |

Training: 19,816 visits, 2025-01-21 to 2026-01-01. Test: 5,184 visits, 2026-01-02 to 2026-01-20.

Random Forest tuning: 10 candidates × 3 forward-only folds. Best training-CV weighted F1: 0.9177.

Best CV parameters: `{"classifier__max_depth": 12, "classifier__min_samples_leaf": 1, "classifier__min_samples_split": 10, "classifier__n_estimators": 200}`.

![Arrival comparison](../outputs/risk/arrival/model_comparison.png)

The course and arrival protocols answer different questions. Scores on synthetic data do not establish clinical readiness. The same patients may recur in both partitions. Model comparisons on this test period are exploratory; deployment selection would require another untouched evaluation period. See [modeling notes](RISK_MODELING.md) for assumptions and [lecture map](LECTURE_MAP.md) for coverage.
