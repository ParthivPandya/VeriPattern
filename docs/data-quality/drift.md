# Fingerprints and drift detection

```python
baseline = vp.learn(training_data)             # or vp.fingerprint(...)
baseline.save("customers.vpf")                 # JSON, versioned
report = vp.load_fingerprint("customers.vpf").compare(production_data)    # data, a path, or another fingerprint
report.show()
```

## What a fingerprint contains

Schema and column order, types, semantic types, null/empty rates, distinct counts, length distribution, pattern families and shapes (`A{3}-9{6}`), delimiter statistics, numeric quantiles (5 % grid), mean/std, category frequencies (low cardinality only), common prefix/suffix, strong numeric correlations. **No raw records** and no timestamp (identical data gives identical bytes).

| Privacy level | Retains |
|---|---|
| `structure` | schema, types, rates, lengths, **shapes only** (no literals), quantiles 5-95, no min/max, no categories |
| `standard` (default) | + numeric min/max, regex families with literal segments (only for patterns backed by >= `min_count` rows), category frequencies (categories with >= `min_count` rows; the rest pooled in `__other__`) |
| `detailed` | as standard with up to 200 categories |

`min_count` (default 5) suppresses rare values and rare literal patterns. Format: `format: veripattern.fingerprint`, `format_version: 1.0`; same major version loads (newer minors and unknown fields tolerated), a different major raises. Files are parsed as JSON data, never executed. Typical size: a few KB per dozen columns (see [Performance](../performance.md)).

A fingerprint is a statistical and structural summary, **not** proof that two datasets hold the same records.

## Drift report

Findings carry column, kind, severity (`info`, `low`, `medium`, `high`, `critical`), baseline/current values, absolute and relative change, affected records, statistical evidence, explanation and recommended actions.

| Kind | Detected |
|---|---|
| schema | `column_missing`, `column_added`, `column_order` (opt-in), `dtype_change`, `semantic_type_change` |
| missing values | `null_rate_change`, `nullability_change` (two-proportion z-test, Cohen's h) |
| categories | `new_categories`, `removed_categories`, `category_distribution` (Jensen-Shannon, chi-square when expected counts >= 5) |
| numeric | `numeric_distribution` (PSI, normalised Wasserstein, approximate KS from quantile sketches), `range_expansion` (share outside the baseline range) |
| text | `length_distribution`, `pattern_drift` (share of rows in unseen formats, e.g. `CUS-######` -> `CUSTOMER-######`), `pattern_disappeared`, `shape_distribution`, `prefix_change`, `suffix_change` |

Method notes: when the current data is passed as raw data, pattern/range/affix shares are **exact**; when two fingerprints are compared they are **approximate** (and the report says so). Numeric drift between fingerprints uses a 5 %-quantile sketch.
P-values across all tests in a report are adjusted with Benjamini-Hochberg; a difference that is not distinguishable from noise is downgraded to `info`, and *significant but small* differences stay low severity because severity comes from effect size/affected share (thresholds in `DriftConfig`, conventional rules of thumb, e.g. PSI 0.1/0.25). Samples below `min_rows` (30) get an `insufficient_data` note instead of tests. Zero counts, constant columns and sparse categories are handled (floored PSI bins, skipped invalid chi-square).

Declare acceptable changes: `compare(new, accept=["customer_id:pattern_drift", ("age", "*"), {"column": "*", "kind": "category_distribution"}])` - they stay listed (`accepted`) but do not count towards `drifted`/`max_severity`.

**Input drift is not concept drift.** A finding says incoming data differs from the baseline, nothing about model quality.

## Similarity score

`similarity["score"]` is a weighted mean (defaults schema 0.20, types 0.15, nulls 0.15, patterns 0.25, distributions 0.25) of component scores (Jaccard of columns, equal types, 1 - |null-rate change|, format-shape overlap, 1 - JS or 1 - min(W1/std, 1)); missing components are omitted and weights renormalised; all components and the formula are in the report. It is descriptive, not statistical certainty.

CLI: `veripattern fingerprint data.csv -o base.vpf`, `veripattern dq compare base.vpf new.csv --fail-on high --accept "customer_id:*"`.
