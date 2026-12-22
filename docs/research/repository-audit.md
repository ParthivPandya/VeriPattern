# Repository audit (Phase 0)

Audit date: 2026-12-21. Baseline commit: `38d8f22` ("Release 0.12.0"). Scope: the repository as found, before the data-quality work described in
[../development/IMPLEMENTATION_PLAN.md](../development/IMPLEMENTATION_PLAN.md).

## 1. What the repository actually is

The product brief describes VeriPattern as a pattern-validation / data-quality library. **The repository at the baseline is not that.** It is a
verification-first ML orchestration package (`veripattern` 0.12.0, formerly "UPI"): leakage auditing, AutoML, "Pattern DNA", evidence bundles, drift for
trading research, signed pattern packs, REST/MCP/CLI front-ends. It contains ~29.6k lines of Python in `src/veripattern` (excluding this work) and 176 tests.
The data-quality features requested in the brief were therefore built as an **additive layer** (new sub-packages, ~8k lines) without touching or renaming the
existing ML-audit surface. Whether this positioning change is desired is a maintainer decision ([DECISIONS.md](../development/DECISIONS.md), D-01).

| Item | Finding |
|---|---|
| Version / metadata | `pyproject.toml` 0.12.0, Apache-2.0, `requires-python >=3.11`, classifiers 3.11-3.14 |
| Mandatory dependencies | numpy, scipy, pandas, scikit-learn, networkx, pydantic, jsonschema, cryptography, packaging (heavy for a "lightweight" core) |
| Optional extras (before) | cli, parquet, api, postgres, duckdb, gbdt, ml, lightning, transformers, llm, tensorflow, catboost, optuna, mlflow, wandb, tracking, mcp, s3, docs, dev, all |
| Entry points | `veripattern` and legacy `upi` console scripts; `pytest11` plugin |
| CI | `.github/workflows`: ci, release, benchmarks, security, codeql, docs; composite action `veripattern-gate` |
| Docs | MkDocs (`mkdocs.yml`), ~50 pages in `docs/` incl. earlier competitor/capability audits |
| License / governance files | LICENSE (Apache-2.0), CONTRIBUTING, CODE_OF_CONDUCT, CHANGELOG present; root ROADMAP/SECURITY were missing (docs/ROADMAP.md, docs/SECURITY.md existed) |

## 2. Baseline test run

Command: `python -m pytest -q -W ignore` (Python 3.14.3, Windows, pandas 3.0.5, numpy 2.4.4, scikit-learn 1.8.0).

| Collected | Passed | Failed | Skipped | Notes |
|---|---|---|---|---|
| 176 | 173 | 0 | 3 | skips are optional-service tests (PostgreSQL/S3-style backends); exit code 0. Full run takes ~10+ minutes locally. |

No installation problem was found for the source tree (`pytest` uses `pythonpath = ["src"]`). An older `veripattern 0.11.0` wheel is installed in the site-packages of the
audit machine; tests and benchmarks in this work therefore always put `src` first on `sys.path`.

## 3. Feature inventory for the 14 proposed features

Status values: Existing and complete / Existing but incomplete / Existing but requires improvement / Missing / Not applicable / Requires further investigation.

| ID | Proposed feature | Status at baseline | Existing code that was inspected | Reuse decision |
|---|---|---|---|---|
| F01 | Universal pattern validation engine | **Missing** (no generic value/dataset rule engine). `rules.py` and `firewall/` are trading-rule and pipeline-gate logic | `rules.py`, `firewall/engine.py`, `validation/` (replication evidence) | New `veripattern.quality`; existing names (`validation`, `validate_series`, `validate_pipeline`) untouched |
| F02 | Semantic pattern registry | **Missing**. `privacy/policy.py` has PII regexes only | `privacy/policy.py`, `detectors/registry.py` (ML detector plugins) | New `veripattern.patterns`; `core.models.PatternDefinition` (ML pattern envelope) is unrelated and kept |
| F03 | Automatic pattern discovery | **Missing** as string-format discovery. `discovery/` discovers statistical/temporal/sequential *ML patterns* | `discovery/*`, `matching/*` | New `veripattern.inference`; no overlap to reuse |
| F04 | Data quality profiling | **Existing but incomplete**: `data_profile.profile_dataset` (column roles, target/task, class balance) and CLI `profile` | `data_profile.py`, `analyze.py` | Kept unchanged; new `veripattern.profiling` is a separate, broader profile (mode, score, formats, relationships) |
| F05 | Regex generation | **Missing** | none | New `veripattern.inference.regex` |
| F06 | Multi-platform adapters | **Existing but incomplete**: `ingestion/engine.py` (968 lines, pandas-centred ingestion), `adapters/` (ML frameworks) | `ingestion/*`, `adapters/*`, `storage/*` | New dependency-free `quality.table.Table` (lists, records, CSV/JSON/JSONL; lazy pandas/polars/pyarrow/parquet); existing ingestion untouched |
| F07 | Data/pattern drift | **Existing but requires improvement** for this purpose: `drift/monitor.py` and `drift/segmented.py` implement KS/frequency/outcome drift for ML and trading; no schema, type, null, category or format drift | `drift/*` | New `veripattern.monitoring`; existing drift functions untouched |
| F08 | ML dataset readiness | **Existing but incomplete**: `leakage/auditor.py` (1.6k lines, 10+ leakage checks), `audit/*`, CLI `dataset-readiness`; no split-comparison API, no target/feature-quality checks | `leakage/*`, `audit/*` | New `veripattern.ml` complements (not replaces) the leakage auditor |
| F09 | LLM dataset validation | **Existing but incomplete**: `trainguard/llm.py audit_llm_dataset`, `text_audit.py` (text overlap), CLI `llm-config-check` | `trainguard/llm.py`, `text_audit.py` | New `veripattern.llm` covers formats/duplicates/PII/overlap; existing functions untouched |
| F10 | Professional CLI | **Existing but incomplete**: Typer CLI with ~36 commands (`analyze`, `audit`, `discover`, `validate`, `profile`, `compare`, ...) | `cli/main.py`, `cli/trading.py` | **API compatibility risk**: `validate`, `discover`, `profile`, `compare`, `search`, `inspect` are taken by legacy commands with different semantics. New commands live under `veripattern dq ...`; non-colliding ones are also top-level |
| F11 | Fingerprinting | **Missing** as dataset structural fingerprints. `dna/` fingerprints *patterns*; `trainguard.contracts.DatasetFingerprint` is a hash identity | `dna/*`, `trainguard/contracts.py`, `ingestion` (HMAC keyring) | New `veripattern.fingerprinting` |
| F12 | Data contracts | **Missing**. `trainguard/contracts.py` = Pydantic training/model schema, `evidence/schema.py` = evidence JSON Schemas | those files | New `veripattern.contract` (plain-data JSON/YAML contracts) |
| F13 | Explainable repair | **Missing** | none | New `veripattern.repair` |
| F14 | Natural-language rules | **Missing** | none | New `veripattern.nlrules` |

## 4. Findings

* **Duplicate / overlapping implementations:** several (drift, profiling, LLM overlap, readiness). Decision: the new packages are additive and reuse only shared low-level helpers
  (`privacy` was *not* reused because its PII regexes are not validated, e.g. no Luhn check).
* **Missing abstractions:** no shared validation result type; ML audit results are Pydantic models with different counting semantics.
* **API inconsistencies:** top-level `veripattern` exports ML-audit names lazily via PEP 562; `PatternDefinition` already names an ML object (so the brief's `PatternDefinition` abstraction was named
  `SemanticPattern`); CLI command-name collisions listed above.
* **Packaging problems:** mandatory heavy dependencies; `import veripattern` eagerly imports `veripattern.audit` and `veripattern.leakage` (about 10 s on the audit machine, dominated by scikit-learn,
  measured in [performance.md](../performance.md)). Because importing any sub-package imports the parent first, **no new sub-package can be lighter than the package import**. Making the top-level import lazy is a
  behaviour-sensitive change (the name `audit` is both a sub-package and a function) and is left as a maintainer decision (D-04).
* **Accuracy limitations (pre-existing):** documented in `docs/ARCHITECTURE_GAP_ANALYSIS.md` and `docs/TECHNICAL_DEBT_REGISTER.md`; not re-audited here.
* **Documentation gaps:** no documentation of pattern validation, contracts, fingerprints, repairs or the privacy of reports; added in this work.
* **Performance bottlenecks:** validation/profile loops are pure Python (see [performance.md](../performance.md)); the import time above.
* **Compatibility obligations:** keep every name in `veripattern.__all__`, the `veripattern`/`upi` console scripts, legacy CLI commands, `pytest11` plugin, and the evidence/model schemas ([development/API_COMPATIBILITY.md](../development/API_COMPATIBILITY.md)).
* **Python support:** classifiers say 3.11-3.14; only 3.14.3 was available on the audit machine, so 3.11-3.13 were **not executed** (ruff `target-version = py311` was used to reject newer syntax).

## 5. Reusable components found

`core.serialization` (JSON helpers), `privacy` (concept of redaction), `evidence/*` (bundles, not reused), `cli` Typer scaffolding (reused), `trainguard` (not reused), `benchmarks/` conventions.
