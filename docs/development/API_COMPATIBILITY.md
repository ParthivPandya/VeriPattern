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

None.

## Behaviour changes after 0.13.0 (session 4, unreleased)

No name was removed or renamed, but the following existing behaviours changed. They correct wrong or unsafe results; maintainers should read them before releasing.

| Change | Before | After | Where |
|---|---|---|---|
| Regex execution guard | Contract files passed *pre-compiled* regexes to the engine, which skipped the length limit and the nested-quantifier check entirely; repeated ambiguous alternation `(a\|aa)+` was never rejected | the same checks apply to string and compiled patterns and to contract/NL-rule loading; unsafe patterns raise `ConfigurationError` / `ContractError` (a contract that used one will now fail to load) | `quality/regex_safety.py`, `quality/rules.py`, `contract/io.py`, `nlrules/rules.py` |
| `infer_regex` noise handling | rare formats merged into the dominant one (widening it) | formats under `noise_floor` (2 %) beside a 90 %+ format are set aside: status `partial` instead of `inferred`, new `set_aside_*` fields; `noise_floor=None` restores the old behaviour. `DiscoveryConfig` gained `noise_floor`; fingerprints pass `None` | `inference/regex.py`, `inference/discovery.py`, `fingerprinting/fingerprint.py` |
| `infer_regex` segment dicts | `index, description, regex, optional, examples` | additionally `kind, min_length, max_length, classes, separator, literal` | `inference/regex.py` |
| `InferredRegex.to_dict()` | no `set_aside` key | adds `set_aside` (count, and examples only with `include_examples`) | `inference/regex.py` |
| `ValidationResult` | no enforcement status | new `status`, `fully_enforced`, `unenforced_constraints`; `to_dict()` gains `status`, `summary` gains `unenforced_constraints`; `valid` is unchanged | `quality/results.py` |
| `Contract.validate` | - | new keyword `require_approved` (default False, behaviour unchanged unless set) | `contract/model.py` |
| `veripattern dq validate` / `contract validate` | - | new flag `--require-approved` | `cli/quality_ext.py` |
| Package metadata | description, no keywords | new description, `keywords`, two Trove classifiers | `pyproject.toml` |

New public API in this session (all additive): `vp.PatternLearner` (F15), `vp.diff` / `DatasetDiff` and `veripattern diff` (F17), `DiscoveryProfile.generate` / `SyntheticData` (F16), `veripattern.integrations.PatternValidator` (F18), the composite action `.github/actions/veripattern-data-quality` (F19).

## Optional dependency declarations (pyproject)

New extras: `yaml` (PyYAML), `polars`, `arrow` (pyarrow), `excel` (openpyxl), `dq` (everything the data-quality layer can use). Existing extras are unchanged.
