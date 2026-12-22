# scikit-learn integration (F18)

`PatternValidator` is a pass-through pipeline step that validates every batch against **approved** structural expectations.

```python
from sklearn.pipeline import Pipeline
from veripattern.integrations import PatternValidator

pipeline = Pipeline([
    ("validation", PatternValidator(learn=True, approve_by="ml-pipeline")),
    ("preprocessing", preprocessing),
    ("model", model),
])
pipeline.fit(train_df, y)
pipeline.predict(new_df)       # raises PatternValidationError if new_df no longer looks like the training data
```

## Where the expectations come from

| Source | Use |
|---|---|
| `contract=` | a reviewed, approved [contract](contracts.md) (recommended for production). A contract that still has unapproved constraints is refused unless `require_approved=False` |
| `learn=True, approve_by="<name>"` | infer a contract from the training data given to `fit` and approve it on the named party's behalf. Inference never enforces by itself; this explicit opt-in is the approval, and it is recorded in `contract_.approvals` |

Passing neither, both, or `learn=True` without `approve_by` raises a clear error.

## What learned expectations cover

By default only **structure**: types, null behaviour and formats (patterns and semantic types). Not learned unless you ask:

* observed numeric and length ranges (`learn_ranges=True`),
* allowed category sets (`learn_allowed=True`),
* uniqueness (never).

Why: they describe the sample, not the rule. This was measured while building the feature: learned min/max bounds made **every fold of a 3-fold cross-validation fail**, because held-out rows legitimately fall outside the training fold's range. One caveat remains: a segment that had only two or three distinct values in training is learned by the pattern itself as exactly those values, so new categories in such a column are flagged even without `learn_allowed`.

## Behaviour

* `transform` validates the batch, stores it in `last_result_` (a normal `ValidationResult`), returns the input unchanged, and never learns from it. `n_batches_` and `n_violating_batches_` count batches for monitoring.
* `on_violation`: `"raise"` (default, `PatternValidationError` carrying `.result`), `"warn"`, or `"ignore"` (inspect `last_result_` yourself).
* `max_invalid_share` tolerates a share of failing rows (default 0). Dataset-level errors such as a missing column always count.
* `strict=True` forbids type coercion and unexpected columns.
* Accepts DataFrames, records, dicts of columns and 2-D arrays (named `feature_0`, ...). Works with `clone`, `Pipeline` and `cross_val_score`.

## Limits

Structural checks cannot tell you the model got worse; they catch format, type and null changes. Validation runs in pure Python (see [performance](../performance.md)), so it adds latency per batch that is noticeable for very large batches.
