# Architecture of the data-quality layer

The data-quality features are an additive layer next to the existing ML-audit packages. Nothing existing was moved or renamed.

```
src/veripattern/
├── core/exceptions.py        shared exception hierarchy (ConfigurationError, ContractError, ...)
├── quality/                  F01: validation engine, F06: Table adapters
│   ├── values.py             missing / empty / present semantics (never truthiness)
│   ├── rules.py              CompiledRule: one implementation of every rule
│   ├── engine.py             validate(), validate_file(), Validator (chunk-capable)
│   ├── results.py            ValidationIssue / ValidationResult / stable IssueCode
│   ├── table.py              Table: lazy columns over lists, records, CSV/JSON/JSONL, pandas, polars, pyarrow
│   └── jsonable.py           NumPy/Decimal/date/NaN-safe JSON conversion
├── patterns/                 F02: SemanticPattern registry + built-ins + entry-point plugins
├── inference/                F03/F05: tokenizer, infer_regex, discover, evaluation framework
├── profiling/                F04: profile() with modes, score, relationships
├── fingerprinting/           F11: Fingerprint (.vpf), privacy levels, save/load
├── monitoring/               F07: stats helpers + drift comparison -> DriftReport
├── contract/                 F12: Contract model, inference, YAML/JSON io, compare, JSON Schema
├── ml/                       F08: check_dataset, compare_splits, sklearn gate
├── llm/                      F09: versioned formats, dataset validation, PII/script/near-dup helpers
├── repair/                   F13: suggest_repairs -> RepairPlan (dry run, approvals, audit, revert)
├── nlrules/                  F14: from_text -> RuleSet (grammar + provider-neutral AI interpreter)
├── reporting/html.py         escaped, self-contained HTML/Markdown fragments
└── cli/quality.py, quality_ext.py   new Typer commands, thin wrappers over the Python API
```

## Principles and how they are enforced

* **One validation implementation.** Scalars, columns, records, nested JSON, DataFrames, contracts, NL rules and repair-before/after all call `quality.engine`/`CompiledRule`. The CLI contains no validation logic.
* **Separation of concerns.** Ingestion (`Table`) -> type/pattern recognition (`patterns`, `inference`) -> rule inference (`contract.infer`) -> execution (`quality`) -> reporting (`reporting`, `to_dict/to_json/to_html`) -> monitoring (`fingerprinting`, `monitoring`) -> repair planning (`repair`).
* **Inferred is not approved.** Discovery results are `PatternCandidate` (status `candidate`); contract inference writes to `Contract.inferred`; NL interpretations are `pending`; repairs are suggestions. Only approved items are enforced/applied.
* **Deterministic and local.** No network access, telemetry, model downloads or timestamps in fingerprints; seeded sampling; sorted outputs. A test blocks sockets while validating.
* **Lazy and optional.** pandas/polars/pyarrow are only touched when the caller passes their objects or asks for Parquet/Excel. YAML *reading* needs PyYAML (extra `yaml`); writing does not. The semantic-pattern registry is built on first use, not at import time.
* **Privacy by default.** Collections' offending values are redacted in results and exports; fingerprints keep no raw records; LLM reports contain row indices and counts only; HTML escapes everything and sets a restrictive Content-Security-Policy.
* **Stable machine-readable results.** Issue codes are constants in `quality.results.IssueCode`; JSON export is strict (`allow_nan=False`, non-finite values become strings).

## Shared abstractions (mapping from the brief)

| Brief name | Implementation |
|---|---|
| ValidationRule | `quality.rules.CompiledRule` (+ dataset `constraints`) |
| PatternDefinition | `patterns.SemanticPattern` (the name `PatternDefinition` already exists for ML patterns in `core.models`) |
| PatternMatch | `patterns.SemanticDetection`, `quality` issue evidence |
| PatternCandidate | `inference.PatternCandidate` |
| ValidationResult / ValidationIssue | `quality.results` |
| DataProfile | `profiling.DataProfile` |
| DataContract | `contract.Contract` |
| DatasetFingerprint | `fingerprinting.Fingerprint` (the existing `trainguard.contracts.DatasetFingerprint` is a hash identity and is untouched) |
| DriftReport | `monitoring.DriftReport` |
| RepairPlan | `repair.RepairPlan` |
| DatasetAdapter | `quality.table.Table` + `register_adapter` |
| ResultExporter | `to_dict/to_json/to_html/to_markdown` on each result + `reporting.html` |

## Counting rules for results

`invalid_records` = distinct rows with an error/critical issue; `issue_occurrences` = every issue instance (including ones not stored because of sampling); `failed_rules` = distinct rule ids that
produced an error. One row failing three rules is 1 invalid record, 3 occurrences, 3 failed rules.

## Known architectural limits

* Python loops, not vectorised kernels: see [../performance.md](../performance.md) for measured throughput.
* `Table` materialises one column at a time as a Python list; uniqueness checks hold one set per unique column (documented memory trade-off, also in chunked validation).
* Importing any sub-package imports `veripattern/__init__`, which eagerly imports the ML-audit stack (D-04).
