# Feature matrix

Status vocabulary: **IMPLEMENTED_TESTED** (code and automated tests exist and pass locally on Python 3.14 / Windows) - not "verified complete": none of these features has had external review, multi-version CI, real-world data evaluation or comparison against competitors. Those gaps are listed per row.

| ID | Feature | Status | Main modules | Tests | Docs | Benchmark / evaluation | Known limitations |
|---|---|---|---|---|---|---|---|
| F01 | Pattern validation engine | IMPLEMENTED_TESTED | `quality/engine.py`, `rules.py`, `results.py` | `test_quality_engine.py` | [validation](../data-quality/validation.md) | throughput measured ([performance](../performance.md)) | pure-Python speed; chunked streaming for CSV only |
| F02 | Semantic pattern registry | IMPLEMENTED_TESTED | `patterns/registry.py`, `builtins.py` | `test_pattern_registry.py` | [patterns](../data-quality/patterns.md) | none | 39 built-ins; structural checks only |
| F03 | Pattern discovery | IMPLEMENTED_TESTED | `inference/discovery.py` | `test_inference.py` | [discovery](../data-quality/discovery.md) | synthetic ([accuracy](../benchmarks/pattern-inference-accuracy.md)) | slowest feature (see performance); candidates only |
| F04 | Data profiling | IMPLEMENTED_TESTED | `profiling/profile.py`, `reporting/html.py` | `test_profiling_adapters.py` | [profiling](../data-quality/profiling.md) | timing measured | heuristic quality score |
| F05 | Regex inference | IMPLEMENTED_TESTED | `inference/regex.py`, `tokenizer.py`, `evaluation.py` | `test_inference.py` (+ Hypothesis) | [discovery](../data-quality/discovery.md) | synthetic, 19 datasets ([accuracy](../benchmarks/pattern-inference-accuracy.md)); fragmented-column scaling measured ([performance](../performance.md)) | noise becomes alternatives; decline thresholds (50 % / 75 %) are heuristics from synthetic data; merged alphanumeric class not narrowed (UUID group is `[a-z0-9]`); pure-Python, about 4k values/s on fragmented columns |
| F06 | Framework adapters | IMPLEMENTED_TESTED (partial scope) | `quality/table.py` | `test_profiling_adapters.py`, `test_repair.py` | [adapters](../data-quality/adapters.md) | CSV load timing | no DuckDB/SQLAlchemy/Hugging Face/Spark; Pandera/Pydantic interop NOT implemented |
| F07 | Drift detection | IMPLEMENTED_TESTED | `monitoring/drift.py`, `stats.py` | `test_fingerprint_drift.py` | [drift](../data-quality/drift.md) | timing measured | heuristic thresholds; no concept drift |
| F08 | ML dataset readiness | IMPLEMENTED_TESTED | `ml/checks.py`, `ml/sklearn.py` | `test_ml_readiness.py` | [ml](../data-quality/ml.md) | none | leakage findings are heuristics unless confirmed |
| F09 | LLM dataset validation | IMPLEMENTED_TESTED | `llm/formats.py`, `llm/validate.py` | `test_llm_validation.py` | [llm](../data-quality/llm.md) | none | no semantic quality or language identification; estimated tokens by default |
| F10 | CLI | IMPLEMENTED_TESTED | `cli/quality.py`, `quality_ext.py` | `test_cli_quality.py`, `test_cli_pipeline.py`, `test_cli_ai.py`, `test_cli_repair.py` | [cli](../data-quality/cli.md) | startup measured | `dq` namespace needed for four names (D-03) |
| F11 | Dataset fingerprints | IMPLEMENTED_TESTED | `fingerprinting/fingerprint.py` | `test_fingerprint_drift.py` | [drift](../data-quality/drift.md) | timing measured | slow on large inputs; privacy reduces but does not eliminate disclosure |
| F12 | Data contracts | IMPLEMENTED_TESTED | `contract/*` | `test_contracts.py` | [contracts](../data-quality/contracts.md) | none | JSON Schema subset only; no ODCS |
| F13 | Repair suggestions | IMPLEMENTED_TESTED | `repair/plan.py` | `test_repair.py` | [repair](../data-quality/repair.md) | none | small set of safe operations |
| F14 | Natural-language rules | IMPLEMENTED_TESTED | `nlrules/rules.py` | `test_nl_rules.py` | [nl-rules](../data-quality/nl-rules.md) | none | limited grammar; AI mode needs a user-supplied interpreter and was tested only with stubs |

## Cross-cutting

| Item | Status |
|---|---|
| Examples (14 scripts) | executed by `tests/test_examples.py` |
| Benchmarks | `benchmarks/data_quality/run.py`; measured on one machine only |
| Competitor comparison | documentation-based research only; no competitor benchmarked |
| Python 3.11-3.13, Linux/macOS | not run locally |
| mypy / pyright | not run on new modules |
| Security review | self-review only; no external audit |
