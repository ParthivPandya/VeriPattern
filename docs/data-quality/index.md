# Data quality with VeriPattern

> *Discover automatically. Validate deterministically. Explain clearly. Monitor continuously.*

VeriPattern's data-quality layer (added in 0.13.0) lets you:

| Need | API | Page |
|---|---|---|
| Validate values, lists, records, nested JSON, DataFrames | `vp.validate(...)` | [Validation](validation.md) |
| Semantic types (email, UUID, postal code, ...) | `vp.register_pattern`, `vp.get_pattern` | [Patterns](patterns.md) |
| Discover formats and infer regexes | `vp.discover`, `vp.infer_regex` | [Discovery & regex](discovery.md) |
| Profile data quality | `vp.profile` | [Profiling & reports](profiling.md) |
| Read data from many sources | `Table`, adapters | [Adapters](adapters.md) |
| Learn a pattern and explain it in plain English | `vp.PatternLearner` | [Pattern learner](learner.md) |
| See what changed between two dataset versions | `vp.diff` | [Dataset diff](diff.md) |
| Generate test data from discovered patterns | `profile.generate(...)` | [Synthetic data](synthetic-data.md) |
| Guard a scikit-learn pipeline | `PatternValidator` | [scikit-learn](sklearn.md) |
| Run it in CI | the composite GitHub Action | [GitHub Action](github-action.md) |
| Detect schema/format/distribution drift | `vp.learn`, `vp.fingerprint`, `.compare` | [Fingerprints & drift](drift.md) |
| Generate and enforce data contracts | `vp.contract` | [Contracts](contracts.md) |
| Check ML datasets and splits | `vp.ml` | [ML readiness](ml.md) |
| Check LLM datasets | `vp.llm` | [LLM datasets](llm.md) |
| Suggest and apply safe repairs | `vp.suggest_repairs` | [Repairs](repair.md) |
| Write rules in plain English | `vp.from_text` | [Natural-language rules](nl-rules.md) |
| Use all of it from the shell and CI | `veripattern dq ...` | [CLI](cli.md) |

Also: [Privacy](privacy.md), [Limitations](limitations.md), [Troubleshooting](troubleshooting.md), [Migration & FAQ](migration-faq.md), [API reference](api-reference.md), [Performance](../performance.md).

## Installation

```text
pip install veripattern                 # core (validation, discovery, profiling, contracts, drift, repair, ML/LLM checks)
pip install "veripattern[cli]"          # the veripattern command (Typer + Rich)
pip install "veripattern[yaml]"         # read YAML contracts (writing YAML needs nothing)
pip install "veripattern[polars]"       # Polars input
pip install "veripattern[arrow]"        # PyArrow tables / Parquet files (alias of [parquet])
pip install "veripattern[excel]"        # Excel files (openpyxl)
pip install "veripattern[dq]"           # all of the above
```

Requires Python 3.11+. The data-quality modules themselves need only the standard library; pandas, Polars and PyArrow are used **only when you pass their objects** (or ask for Parquet/Excel).
Note that the package as a whole still depends on pandas/NumPy/SciPy/scikit-learn for its ML-audit features, and importing `veripattern` is not lightweight (see [Performance](../performance.md)).

## Quick start

```python
import veripattern as vp

print(vp.validate("CUS-000123", pattern=r"^CUS-[0-9]{6}$").valid)              # True

profile = vp.discover("examples/data_quality/data/customers.csv")               # candidate patterns
contract = vp.contract.infer("examples/data_quality/data/customers.csv")        # a *proposal*
contract.approve_all(by="you")                                                  # explicit review step
print(contract.validate("examples/data_quality/data/customers_new.csv").explanation)

baseline = vp.learn("examples/data_quality/data/customers.csv")
baseline.compare("examples/data_quality/data/customers_new.csv").show()         # drift report
```

Runnable examples for every feature are in [`examples/data_quality/`](https://github.com/ParthivPandya/VeriPattern/tree/main/examples/data_quality) and are executed by the test suite.

## Existing API compatibility

Nothing in the existing leakage-audit / AutoML / evidence API changed. New names were added; legacy CLI commands keep their meaning (`veripattern validate PATTERN_ID`, `veripattern profile SOURCE --target ...`); the data-quality versions live under `veripattern dq ...`. Details: [API compatibility](../development/API_COMPATIBILITY.md).

## Core concepts

* **Missing, empty, invalid, unexpected, unsupported are different things.** `None`/NaN/NA are *missing*; `""` and whitespace-only text are *empty*; a wrong value is *invalid*; an undeclared column is *unexpected*; an unusable input type is *unsupported* (raised as an error, not guessed). Truthiness is never used (`0`, `False`, `[]` are values).
* **Proposed vs approved.** Discovered patterns, inferred contract constraints, natural-language interpretations and repair suggestions are proposals. Only approved ones are enforced/applied.
* **Stable results.** Issue codes (`PATTERN_MISMATCH`, `MISSING_VALUE`, ...) never change meaning. Counts do not double count: a row failing three rules is one invalid record and three issue occurrences.
* **Evidence-limited language.** Coverage is not statistical confidence; a drift finding is not model drift; a heuristic ML finding is not proof of leakage.
* **Local and deterministic.** No network access, telemetry, or model downloads; seeded sampling; identical inputs give identical outputs.
