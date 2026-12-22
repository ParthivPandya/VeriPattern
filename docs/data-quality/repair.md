# Repair suggestions

```python
plan = vp.suggest_repairs(df)                    # DRY RUN: nothing changes
plan.show()
cleaned = plan.apply(approved=["trim_whitespace", "normalize_category_case:country"], by="alice")
plan.audit_log; plan.revert(cleaned); plan.to_json()
```

`apply` returns a **new** dataset of the same kind (pandas DataFrame keeps its index and untouched columns' dtypes; records, dict-of-columns, Polars, Arrow and `Table` supported). The original is never modified.

## Operations

| Operation | Class | Confirmation |
|---|---|---|
| `normalize_unicode` (NFC), `trim_whitespace`, `collapse_whitespace` (single-line text only) | reversible normalization | no |
| `convert_numeric_strings` (plain integers) / floats that round-trip, `convert_boolean_strings` (closed vocabularies: true/false, yes/no, y/n, t/f, on/off), `standardize_dates` (one unambiguous format, to ISO 8601) | reversible normalization | no |
| `convert_numeric_strings` for floats like `1.50` (trailing zeros would be lost), `normalize_category_case`, `normalize_semantic_format` for email | potentially lossy | **yes** |
| `standardize_missing_tokens` (`N/A`, `null`, ...), `convert_units` (only when configured), `quarantine_invalid_records` (needs a contract/rules) | requires explicit business knowledge | **yes** |
| `flag_duplicate_rows` (adds `_vp_duplicate_row`) | reversible | yes |
| `keep_text_identifiers`, `review_date_format`, `review_decimal_separators`, `review_mixed_types`, `review_duplicate_rows` | requires manual review - **cannot be applied** | - |

Every operation reports: description, reason, affected column and record count, before/after examples, estimated impact, potential information loss, reversibility, whether confirmation is required, assumptions, and dependencies (e.g. numeric conversion assumes trimming).

## Safety rules (tested)

* Dry run by default; approvals are explicit by name (`trim_whitespace` = every column) or id (`trim_whitespace:email`); `approved="reversible"` selects only reversible normalizations that need no confirmation; a typo raises with the list of suggestions.
* Never invents values, never removes leading zeros (`00123` stays text and is reported), never treats ambiguous dates as a format (`01/02/2024` is review-only; a format is assumed only when values prove it, or when you configure `RepairConfig(date_formats={"col": "%d/%m/%Y"})`), never silently discards rows (`quarantine_invalid_records` moves rows into `plan.quarantined`), `NA`, `-`, `?` are not default missing tokens.
* Audit log (`sequence`, operation, column, rows changed, reviewer) and recorded original values enable `plan.revert(...)`. `to_json()` / `RepairPlan.from_json(text, data)` make plans reproducible (the plan holds mappings such as category variants, i.e. data values; examples are excluded by default).
* `apply(..., validate_with=contract_or_rules)` stores before/after validation results in `plan.last_validation`.
* Idempotent: suggesting on already-repaired data proposes no automatic repairs.

CLI: `veripattern repair data.csv` (dry run), `veripattern repair data.csv --apply --approve reversible -o clean.csv`.
