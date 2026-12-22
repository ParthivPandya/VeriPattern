# Dataset diff (F17)

What changed between two versions of a dataset, and which changes can break the people who read it.

```python
import veripattern as vp

diff = vp.diff("dataset_v1.csv", "dataset_v2.csv", key="customer_id")
diff.show()
```

```text
Dataset Changes
----------------------------------
Rows added                      30
Rows removed                    20
Rows modified                   12
Columns added                    2
Columns removed                  1
Type changes                     0
Pattern changes                  1
Breaking changes                 1
Potentially breaking             1
```

Inputs are paths, DataFrames, records or dicts of columns. `diff.to_json()`, `to_markdown()`, `to_dict()`, `has_breaking`, `breaking_changes`, `potentially_breaking_changes`, `columns_added`, `columns_removed`, `modified_by_column` are available. CLI: `veripattern diff old.csv new.csv --key customer_id [--fail-on-breaking] [-f json|markdown]`.

## What is compared

| Area | How |
|---|---|
| Rows | with `key` (one or several columns): added/removed/modified/unchanged by key; without a key, rows are compared as multisets over the common columns and **modified is unknown** (`None`, shown as n/a) |
| Columns | added, removed |
| Types | the discovered type per column (integer, float, string, date, ...) |
| Formats | the dominant discovered pattern per column and how much of the new data the old pattern still matches |
| Nulls | missing-value rate changes of at least 5 points, or nulls appearing in a previously complete column |

## Classification

| Change | Class |
|---|---|
| column removed | **breaking** |
| incompatible type change | **breaking** |
| integer to float | potentially breaking (a widening) |
| dominant format changed and the old format now matches under 50 % of the new values | **breaking** |
| ... and matches 50-99 % | potentially breaking |
| nulls appear in a column that had none | potentially breaking |
| other null-rate shifts | info |

A type change suppresses the format finding for the same column, so one edit is reported once. Columns added are never breaking.

## Comparison rules

Values are compared by a canonical form: missing equals missing, `1`, `1.0` and `"1"` are equal, and text is never reinterpreted as a number (`"007"` is not `7`). Duplicate keys use the first row per key and are reported; rows with a missing key cannot be matched and are counted as removed/added with a warning. Output contains **no values or keys** unless you pass `include_values=True`.

## Limits

* Type and format detection uses discovery on at most `sample` rows per side (default 20,000); row counts and row changes use every row.
* It does not measure distribution drift: use [fingerprints and `compare`](drift.md) for that.
* Pure Python. Measured once on this machine (noisy): about 1.4-2.2 s for 10,000 rows and 7-10 s for 100,000 rows per side with five columns ([performance](../performance.md)).
