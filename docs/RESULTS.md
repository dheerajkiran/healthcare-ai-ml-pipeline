# Recreated results through lecture 34

Computed from the instructor's supplied CSVs. All demonstration metrics below are in-sample, not held-out test scores.

| Dataset | Demonstration | Accuracy | High-risk recall | Macro F1 |
|---|---|---:|---:|---:|
| original | majority_baseline | 49.88% | 0.00% | 0.222 |
| original | unweighted | 49.88% | 0.00% | 0.222 |
| original | balanced | 37.38% | 20.26% | 0.336 |
| corrected | majority_baseline | 46.94% | 0.00% | 0.213 |
| corrected | unweighted | 67.14% | 62.51% | 0.666 |
| corrected | balanced | 65.25% | 74.05% | 0.649 |

![Class-weight comparison](../outputs/comparison/class_weight_comparison.png)

| Business-rule check | Original | Corrected |
|---|---:|---:|
| visits before registration | 12,157 | 0 |
| bills before visit | 12,389 | 0 |
| paid missing approved amount | 817 | 0 |
| paid missing payment days | 459 | 0 |
| missing approved amount | 1,318 | 6,156 |
| missing payment days | 790 | 9,532 |

Each scenario contains a 25,000 × 20 SQL table and a 25,000 × 30 enriched table, plus a separate SQLite database, SQL/EDA reports, and 13 PNG charts.

The original unweighted two-feature model collapses to the majority class. Class weights recover some high-risk cases while reducing overall training accuracy. On corrected data, balanced weighting raises high-risk recall relative to the unweighted model, again with an accuracy tradeoff.

Both features and outcomes change between the supplied datasets, so this comparison does not isolate the causal effect of correcting labels. Feature-aggregate leakage and the absolute-date workaround are documented in [implementation notes](IMPLEMENTATION_NOTES.md).
