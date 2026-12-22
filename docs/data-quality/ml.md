# ML dataset readiness

```python
report = vp.ml.check_dataset(df, target="churn", task="classification")   # classification | regression | time_series | unsupervised
report = vp.ml.compare_splits(train=train_df, test=test_df, target="label", id_columns=["user_id"], time_column="ts")
report.show(); report.ready; report.confirmed; report.heuristic
```

Every finding has a severity, a **kind** and suggested investigation steps. `confirmed` = a verifiable fact about the data (exact duplicate rows across splits, a feature identical to the target, infinities, missing target); `heuristic` = a pattern that deserves a look (class imbalance, near-perfect association with the target, strong correlation, outliers). **A strong association is not proof of leakage**, and imbalance is reported as advice (rare events can be legitimate). `ready` is False only for error/critical findings.

| Area | Checks |
|---|---|
| Target | missing target, single class, rare classes (stratification impossible), imbalance, constant/non-numeric/skewed regression target |
| Features | constant, near-constant, empty, unsupported types (nested/mixed), infinite values, missing values, outliers, extreme scale differences, identifier-like columns, high cardinality, inconsistent categories (case/whitespace) |
| Rows | exact duplicates, duplicate feature vectors, conflicting labels |
| Leakage (heuristic unless exact) | feature equals target (confirmed), name overlap, near-perfect purity/correlation with the target |
| Time series | missing/unparseable timestamps, unsorted, duplicate, irregular intervals |
| Splits | exact train/test(/validation) overlap, feature-vector overlap with different labels, entity (id) overlap, schema/dtype mismatch, unseen/absent classes, label and feature distribution shift (reusing the fingerprint drift engine), chronological inconsistency |
| Sample size | too few rows; too few rows per feature (regression, rule of thumb) |

Nothing is fitted on evaluation data (the training split is only summarised), and no rows/features are ever removed. scikit-learn: `from veripattern.ml.sklearn import DatasetReadinessGate` is a pass-through transformer that checks the data seen by `fit` (training only) and can raise on errors.

CLI: `veripattern ml-check train.csv --target label --test test.csv --id-column id --fail-on error`.

The existing leakage auditor (`veripattern.audit`, `veripattern audit`) remains the tool for evaluation-leakage with real pipelines; this module complements it with dataset-quality checks.
