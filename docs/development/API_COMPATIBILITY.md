# API compatibility

Obligations (all verified by the existing 173 baseline tests still passing plus `tests/test_cli_quality.py::test_legacy_*`):

1. Every name in `veripattern.__all__` at the baseline is still exported (new names were only added). Lazy PEP 562 exports keep working.
2. Legacy CLI commands keep their names, arguments and behaviour: `analyze`, `audit`, `discover`, `search`, `inspect`, `validate`, `applicability`, `compare`, `export`, `install`, `publish`, `uninstall`, `update`,
   `ui`, `benchmark`, `serve`, `mcp`, `gate`, `dataset-readiness`, `model-compare`, `audit-diff`, `text-overlap`, `image-overlap`, `llm-config-check`, `profile`, `automl`, `evidence-card`, `pattern-transfer`, `validate-suite`, and the `evidence`, `model`, `trading` groups.
3. Console scripts `veripattern` and `upi`; the `pytest11` plugin entry point.
4. `core.models`, `evidence` schemas, pattern-pack format, storage schemas: untouched.

## New public API (all additive)

| Name | Where | Notes |
|---|---|---|
| `vp.validate`, `vp.validate_file`, `ValidationResult`, `ValidationIssue`, `Severity` | `veripattern.quality` | stable issue codes in `IssueCode` |
| `vp.register_pattern`, `get_pattern`, `list_patterns`, `search_patterns`, `SemanticPattern` | `veripattern.patterns` | built-ins cannot be replaced silently |
| `vp.infer_regex`, `vp.discover`, `InferredRegex`, `DiscoveryProfile` | `veripattern.inference` | |
| `vp.profile`, `DataProfile` | `veripattern.profiling` | does not replace `data_profile.profile_dataset` |
| `vp.fingerprint`, `vp.learn`, `vp.load_fingerprint`, `Fingerprint` | `veripattern.fingerprinting` | `.vpf` JSON v1.0 |
| `vp.compare`, `DriftReport` | `veripattern.monitoring` | input drift only |
| `vp.contract`, `vp.ml`, `vp.llm` | lazy sub-packages | `vp.contract.infer/load/Contract`, `vp.ml.check_dataset/compare_splits`, `vp.llm.validate_dataset` |
| `vp.suggest_repairs`, `RepairPlan` | `veripattern.repair` | dry run by default |
| `vp.from_text`, `RuleSet` | `veripattern.nlrules` | |
| CLI: `veripattern dq ...`, `scan`, `regex`, `patterns`, `contract`, `fingerprint`, `ml-check`, `llm-check`, `repair`, `report` | `veripattern.cli` | colliding names only under `dq` (D-03) |

## Names deliberately not taken over

`veripattern validate|discover|profile|compare` (CLI), `veripattern.PatternDefinition` (ML pattern envelope), `veripattern.validation`/`discovery`/`drift` packages.

## Deprecations

None. There are no breaking changes in this work.

## Optional dependency declarations (pyproject)

New extras: `yaml` (PyYAML), `polars`, `arrow` (pyarrow), `excel` (openpyxl), `dq` (everything the data-quality layer can use). Existing extras are unchanged.
