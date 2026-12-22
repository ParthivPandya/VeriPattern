# Data-quality API reference

All names below are importable from the top level (`import veripattern as vp`, lazily) unless a module is given. Signatures are authoritative in the docstrings (`help(vp.validate)`); this page is the index.

| Area | API | Module |
|---|---|---|
| Validation | `validate(data, rules=None, *, strict, fail_fast, ...)`, `validate_file(path, rules, *, chunk_size, ...)`, `ValidationResult`, `ValidationIssue`, `Severity`, `Validator` | `veripattern.quality` |
| Adapters | `Table`, `load_table`, `register_adapter` (`veripattern.quality`); `iter_csv_chunks` (`veripattern.quality.table`) | `veripattern.quality` |
| Patterns | `register_pattern`, `get_pattern`, `list_patterns`, `search_patterns`, `SemanticPattern`, `PatternRegistry` | `veripattern.patterns` |
| Inference | `infer_regex(examples, *, negatives, level, dialect, named_groups)`, `InferredRegex`, `discover(data, ...)`, `DiscoveryProfile` | `veripattern.inference` |
| Evaluation | `run_evaluation`, `LabeledDataset` (19 synthetic datasets) | `veripattern.inference.evaluation` |
| Profiling | `profile(data, config=None)`, `ProfileConfig`, `DataProfile`, `mask` | `veripattern.profiling` |
| Fingerprints | `fingerprint(data, **config)`, `learn(data)`, `load_fingerprint(path)`, `Fingerprint.save/compare` | `veripattern.fingerprinting` |
| Drift | `compare(baseline, current, *, config, accept)`, `DriftReport`, `DriftConfig` | `veripattern.monitoring` |
| Contracts | `contract.infer`, `Contract` (`approve`, `reject`, `validate(..., require_approved=)`, `compare`, `save`, `load`, `to_json_schema`), `contract.from_json_schema`, `compare_contracts` | `veripattern.contract` |
| Pattern learning (F15) | `PatternLearner` (`fit`, `partial_fit`, `matches`, `predict`, `score`, `explain`, `segments`, `to_dict`) | `veripattern.inference` |
| Dataset diff (F17) | `diff(a, b, key=, columns=, sample=, patterns=)`, `DatasetDiff`, `ColumnChange` | `veripattern.diffing` |
| Synthetic data (F16) | `DiscoveryProfile.generate(rows, seed=, reference=, avoid_originals=, columns=)`, `SyntheticData`, `SyntheticReport`, `sample_regex` | `veripattern.synthesis` |
| scikit-learn (F18) | `PatternValidator`, `PatternValidationError` | `veripattern.integrations` |
| ML readiness | `ml.check_dataset`, `ml.compare_splits`, `MLConfig`, `MLReadinessReport`, `veripattern.ml.sklearn.DatasetReadinessGate` | `veripattern.ml` |
| LLM datasets | `llm.validate_dataset`, `llm.register_format`, `FormatSpec`, report classes | `veripattern.llm` |
| Repair | `suggest_repairs(data, config=None, ...)`, `RepairPlan` (`apply`, `revert`, `to_json`, `from_json`), `RepairConfig` | `veripattern.repair` |
| Natural language | `from_text(text, columns=, mode=, interpreter=)`, `RuleSet`, `RuleInterpreter` | `veripattern.nlrules` |
| Reports | `combined_report_html(title, profile, validation, drift)` and HTML/Markdown fragments | `veripattern.reporting.html` |
| Errors | `ConfigurationError`, `ContractError`, `UnsupportedInputError`, `PatternRegistryError`, `OptionalDependencyError` | `veripattern.core.exceptions` |

## Result model

`ValidationResult` exposes `valid`, `status` (`invalid`/`valid`/`valid_with_unenforced_constraints`), `fully_enforced`, `unenforced_constraints`, `total_records`, `invalid_records`, `issue_occurrences`, `failed_rules`, `rules_evaluated`, `errors`, `warnings`, `infos`, `issues_by_code`, `issues` (bounded sample; the counts stay exact), `issues_truncated`, `stopped_early`, `summary`, `explanation`, and `to_dict()/to_json()/to_html()/show()/format()`; values are excluded from exports unless `include_values=True`. Each `ValidationIssue` carries `code` (stable `IssueCode`), `severity`, `rule_id`, `column`, `row`, `expected`, `actual`, `recommendation` and `evidence`.

## Stability

Names in the table are the intended public API of the 0.13 line; everything else (underscore-prefixed or not listed) may change. Output JSON formats carry explicit versions (`.vpf` 1.0, `contract_format: 1`, `veripattern.llm` formats `name@version`). The legacy 0.12 API is covered by [API compatibility](../development/API_COMPATIBILITY.md).
