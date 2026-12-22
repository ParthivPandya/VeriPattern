# Feature matrix

Status vocabulary: **IMPLEMENTED_TESTED** (code and automated tests exist and pass locally on Python 3.14 / Windows) - not "verified complete": none of these features has had external review, multi-version CI, real-world data evaluation or comparison against competitors. **IMPLEMENTED_LOCALLY_TESTED** means the same, for an artefact (the GitHub Action) whose real environment was not available. **NOT_STARTED** means no code exists. Those gaps are listed per row.

| ID | Feature | Status | Main modules | Tests | Docs | Benchmark / evaluation | Known limitations |
|---|---|---|---|---|---|---|---|
| F01 | Pattern validation engine | IMPLEMENTED_TESTED | `quality/engine.py`, `rules.py`, `results.py`, `regex_safety.py` | `test_quality_engine.py`, `test_regex_safety.py` | [validation](../data-quality/validation.md) | throughput measured ([performance](../performance.md)) | pure-Python speed; chunked streaming for CSV only; the regex guard is a parse-tree filter, not a proof (D-16) |
| F02 | Semantic pattern registry | IMPLEMENTED_TESTED | `patterns/registry.py`, `builtins.py` | `test_pattern_registry.py` | [patterns](../data-quality/patterns.md) | none | 39 built-ins; structural checks only |
| F03 | Pattern discovery | IMPLEMENTED_TESTED | `inference/discovery.py` | `test_inference.py` | [discovery](../data-quality/discovery.md) | synthetic ([accuracy](../benchmarks/pattern-inference-accuracy.md)) | slowest feature (see performance); candidates only |
| F04 | Data profiling | IMPLEMENTED_TESTED | `profiling/profile.py`, `reporting/html.py` | `test_profiling_adapters.py` | [profiling](../data-quality/profiling.md) | timing measured | heuristic quality score |
| F05 | Regex inference | IMPLEMENTED_TESTED | `inference/regex.py`, `tokenizer.py`, `evaluation.py` | `test_inference.py` (+ Hypothesis), `test_inference_noise.py` | [discovery](../data-quality/discovery.md) | synthetic, 19 datasets ([accuracy](../benchmarks/pattern-inference-accuracy.md)); fragmented-column scaling measured ([performance](../performance.md)) | noise set aside only from about 400 examples at 5 % junk; decline (50 % / 75 %) and noise (2 % / 90 %) thresholds are heuristics from synthetic data; an extreme value inside the dominant structure still widens a length range; merged alphanumeric class not narrowed; pure-Python, about 4k values/s on fragmented columns |
| F06 | Framework adapters | IMPLEMENTED_TESTED (partial scope) | `quality/table.py` | `test_profiling_adapters.py`, `test_repair.py` | [adapters](../data-quality/adapters.md) | CSV load timing | no DuckDB/SQLAlchemy/Hugging Face/Spark; Pandera/Pydantic interop NOT implemented |
| F07 | Drift detection | IMPLEMENTED_TESTED | `monitoring/drift.py`, `stats.py` | `test_fingerprint_drift.py` | [drift](../data-quality/drift.md) | timing measured | heuristic thresholds; no concept drift |
| F08 | ML dataset readiness | IMPLEMENTED_TESTED | `ml/checks.py`, `ml/sklearn.py` | `test_ml_readiness.py` | [ml](../data-quality/ml.md) | none | leakage findings are heuristics unless confirmed |
| F09 | LLM dataset validation | IMPLEMENTED_TESTED | `llm/formats.py`, `llm/validate.py` | `test_llm_validation.py` | [llm](../data-quality/llm.md) | none | no semantic quality or language identification; estimated tokens by default |
| F10 | CLI | IMPLEMENTED_TESTED | `cli/quality.py`, `quality_ext.py` | `test_cli_quality.py`, `test_cli_pipeline.py`, `test_cli_ai.py`, `test_cli_repair.py` | [cli](../data-quality/cli.md) | startup measured | `dq` namespace needed for four names (D-03) |
| F11 | Dataset fingerprints | IMPLEMENTED_TESTED | `fingerprinting/fingerprint.py` | `test_fingerprint_drift.py` | [drift](../data-quality/drift.md) | timing measured | slow on large inputs; privacy reduces but does not eliminate disclosure |
| F12 | Data contracts | IMPLEMENTED_TESTED | `contract/*` | `test_contracts.py`, `test_review_followups.py`, `test_regex_safety.py` | [contracts](../data-quality/contracts.md) | none | JSON Schema subset only; no ODCS; `valid` stays True with unapproved proposals unless `require_approved` is used (D-15) |
| F13 | Repair suggestions | IMPLEMENTED_TESTED | `repair/plan.py` | `test_repair.py` | [repair](../data-quality/repair.md) | none | small set of safe operations |
| F14 | Natural-language rules | IMPLEMENTED_TESTED | `nlrules/rules.py` | `test_nl_rules.py` | [nl-rules](../data-quality/nl-rules.md) | none | limited grammar; AI mode needs a user-supplied interpreter and was tested only with stubs |
| F15 | Pattern learner (no LLM) | IMPLEMENTED_TESTED | `inference/learner.py` | `test_pattern_learner.py` | [learner](../data-quality/learner.md) | inherits F05's synthetic evaluation; no separate benchmark | not an online algorithm (`partial_fit` re-derives from all distinct values); research items (grammar induction, MDL, probabilistic generalisation) NOT implemented |
| F16 | Synthetic data from patterns | IMPLEMENTED_TESTED | `synthesis/generate.py`, `regex_sampler.py` | `test_synthesis.py` | [synthetic-data](../data-quality/synthetic-data.md) | timing measured | **not a privacy guarantee**; structure-faithful only (no vocabularies, frequencies or correlations); copy check detects exact matches against a supplied reference only |
| F17 | Dataset diff | IMPLEMENTED_TESTED | `diffing/diff.py`, `cli/quality_ext.py` | `test_dataset_diff.py` | [diff](../data-quality/diff.md) | timing measured | type/format detection on a sample; no distribution drift; text is never reinterpreted as numbers |
| F18 | scikit-learn `PatternValidator` | IMPLEMENTED_TESTED | `integrations/sklearn.py` | `test_sklearn_integration.py` | [sklearn](../data-quality/sklearn.md) | none | structural expectations only by default; no model-quality monitoring; pure-Python validation per batch |
| F19 | GitHub Action | IMPLEMENTED_LOCALLY_TESTED | `.github/actions/veripattern-data-quality/action.yml` | `test_github_action.py` | [github-action](../data-quality/github-action.md) | none | **not run on a GitHub-hosted runner**; script verified against stubs only; `require-approved` and the diff step need a release newer than 0.13.0; the separate `veripattern-action` repository does not exist |
| F20 | Browser-local playground | NOT_STARTED (blocked, D-14) | - | - | [design](PLAYGROUND_DESIGN.md) | none | needs a decision between Pyodide (blocked by D-04), a JS port, or a local server; nothing built or verified |

## Cross-cutting

| Item | Status |
|---|---|
| Examples (18 scripts) | executed by `tests/test_examples.py` |
| Benchmarks | `benchmarks/data_quality/run.py`; measured on one machine only |
| Competitor comparison | documentation-based research only; no competitor benchmarked |
| Python 3.11-3.13, Linux/macOS | not run locally |
| mypy / pyright | not run on new modules |
| Security review | self-review only; no external audit |
