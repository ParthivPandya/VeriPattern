# Dataset adapters

All features read data through `veripattern.quality.Table`: ordered named columns of Python values, materialised **lazily and per column** (validating 2 columns of a wide frame converts only those 2).

| Source | Support | Notes |
|---|---|---|
| Python scalars, lists, tuples, generators | core | |
| dict of columns, list of dict records, single dict | core | nested JSON via dotted paths (`user.age`, `tags.0`) |
| CSV, TSV, JSON, JSONL/NDJSON, TXT | core | UTF-8 (BOM tolerated); empty CSV fields are *missing* (as in pandas; `empty_as_missing=False` keeps `""`) |
| pandas `DataFrame`/`Series` | optional (only if you pass one) | missing markers `NaN`, `pd.NA`, `NaT` are normalised; duplicate column names are reported, not hidden |
| Polars `DataFrame` | optional (`pip install polars`) | |
| PyArrow `Table`, Parquet files | optional (`pip install pyarrow`) | |
| Excel | optional (`openpyxl`) | `load_table("book.xlsx")` |
| Custom | `register_adapter(name, matches, to_table)` | e.g. DuckDB cursors, SQLAlchemy results |

Limitations: columns become Python lists, so large frames are processed at Python speed (see [Performance](../performance.md)); DuckDB, SQLAlchemy, Hugging Face Datasets, PySpark and Dask have **no built-in adapter** (use `register_adapter` or convert to Arrow). Streaming/chunked execution exists only for **CSV validation** (`validate_file(..., chunk_size=)`, `contract.validate(path, chunk_size=)`); uniqueness checks keep one set of seen values per unique column (memory grows with distinct values), profiling and discovery load the table (use `sample=`).

```python
from veripattern.quality import load_table, iter_csv_chunks, register_adapter
table = load_table("data.parquet")
for chunk in iter_csv_chunks("big.csv", 100_000): ...
```

## Consistency guarantee

`tests/test_profiling_adapters.py` validates, profiles and discovers the same data as records, pandas, Polars and PyArrow and asserts identical summaries and issue lists. The guarantee covers the tested data only: a pandas column of integers with missing values is stored by pandas as `float64`, so it is typed `float` (not `integer`) when passed as a DataFrame; use the nullable `Int64` dtype or Polars/Arrow to keep integer typing. See the [independent review](../reviews/INDEPENDENT_REVIEW.md).

## pandas, Polars, Arrow in practice

`vp.validate(df, rules=...)`, `vp.profile(pl_df)`, `vp.fingerprint(pa_table)`, `vp.suggest_repairs(df).apply(...)` all return/accept the native type (repairs return a **new** DataFrame of the same kind, preserving index and untouched columns' dtypes).
