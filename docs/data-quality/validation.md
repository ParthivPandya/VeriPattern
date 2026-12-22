# Validation

```python
import veripattern as vp

vp.validate("CUS-000123", pattern=r"^CUS-[0-9]{6}$").valid                   # scalar
vp.validate([1, 5, 200], type="int", min=0, max=100)                          # list of values (rule options as keywords)
vp.validate(records_or_dataframe, rules={"age": {"min": 18, "max": 100, "nullable": False}})
vp.validate(records, rules={"user.age": {"min": 18}})                         # nested JSON via dotted paths
vp.validate_file("data.csv", rules, chunk_size=50_000)                       # bounded-memory CSV
```

Input is classified, never guessed: a `str`/number/date is a **scalar**; a list/tuple/generator of plain values is a **column**; a list of dicts, a dict of columns, a DataFrame
(pandas, Polars, PyArrow) is a **table**. A single dict is one record. Mixed lists of records and values raise `UnsupportedInputError`. Rule options given as keywords apply to a
scalar/column; tables need per-column `rules=`.

## Rules

| Key | Meaning | Issue code |
|---|---|---|
| `type` | `str`, `int`, `float`, `number`, `decimal`, `bool`, `date`, `datetime`, `any` | `TYPE_MISMATCH` |
| `nullable` (default True) | missing values allowed | `MISSING_VALUE` |
| `allow_empty` (default True) | `""`/blank text allowed | `EMPTY_VALUE` |
| `required` (default True) | column must exist (tables) | `MISSING_COLUMN` |
| `min`, `max`, `gt`, `lt` | numeric, date or datetime bounds (ISO strings accepted) | `BELOW_MINIMUM`, `ABOVE_MAXIMUM`, `TIMEZONE_MISMATCH` |
| `finite` | infinities rejected (default for numeric rules) | `NON_FINITE` |
| `min_length`, `max_length`, `length` | characters (not bytes) | `LENGTH_TOO_SHORT`, `LENGTH_TOO_LONG`, `LENGTH_MISMATCH` |
| `pattern` | full-match regex (or a registered semantic pattern name) | `PATTERN_MISMATCH`, `SEMANTIC_MISMATCH` |
| `semantic_type` | a registered semantic pattern ([Patterns](patterns.md)) | `SEMANTIC_MISMATCH` |
| `prefix`, `suffix`, `charset` | affixes (case-insensitive with `case_insensitive`), `alpha`/`digits`/`alnum`/`ascii`/... or `[A-Za-z0-9_-]` | `PREFIX_MISMATCH`, `SUFFIX_MISMATCH`, `CHARSET_VIOLATION` |
| `allowed`, `forbidden`, `equals` | value sets / exact value | `NOT_ALLOWED`, `FORBIDDEN_VALUE`, `NOT_EQUAL` |
| `unique` | no duplicates among non-missing values | `NOT_UNIQUE` |
| `predicate` | `callable(value) -> bool` (must return a real bool) | `PREDICATE_FAILED`, `RULE_ERROR` |
| `any_of`, `all_of` | lists of nested rule dicts | `ANY_OF_FAILED` (all_of reports the nested codes) |
| `severity` | `info`, `warning`, `error` (default), `critical` | - |

Dataset `constraints=[...]`: `{"type": "unique", "columns": [...]}`, `{"type": "compare", "left": "start", "op": "<=", "right": "end"}`,
`{"type": "when", "if": {"column": "country", "equals": "US"}, "then": {"zip": {...}}}`, `{"type": "at_least_one", "columns": [...]}`,
`{"type": "predicate", "columns": [...], "fn": callable}`.

Unknown keys, invalid regexes, contradictory bounds and misspelled semantic names raise `ConfigurationError` with a suggestion (`min_lenght` -> *did you mean 'min_length'?*). A regex that can backtrack exponentially is rejected before it runs: nested quantifiers such as `(a+)+` and repeated ambiguous alternation such as `(a|aa)+` or `(a|a)+` (decided from Python's own parse tree, so escapes and classes do not fool it; `(?:ORD|ORDER)+` and `(?:\.(?:a|aa))*` are accepted because every repetition is anchored by a distinct start or delimiter). This is a conservative filter, not a proof: other ambiguous shapes may exist, and Python's `re` has no timeout. Values over 10,000 characters are not regex-matched.

## Strictness and severity

`strict=True` forbids type coercion (`"42"` is not an `int`) and flags unexpected columns. Permissive mode (default) coerces unambiguous numeric/date text only for the declared `type`. `severity="warning"` keeps a result valid but reports the issue. `fail_fast=True` stops at the first error; `sample_limit` and `max_issues` bound stored issues while counts stay exact.

## Results

`ValidationResult`: `valid`, `explanation`, `summary` (`total_records`, `valid_records`, `invalid_records`, `issue_occurrences`, `failed_rules`, `issues_by_code`, ...), `issues` (code, severity, rule id, column, row (zero-based), expected, actual summary, message, recommendation), `to_dict/to_json/to_html`, `show()`.
Offending values are **redacted by default for collections** (only type and length), included for a single scalar, and exports redact unless `include_values=True`.

## Consistency across inputs

Scalar, record, DataFrame (pandas/Polars/PyArrow) and file inputs run through the same engine and give identical results (cross-adapter tests assert this).
