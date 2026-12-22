# Feature comparison

Research date: **2026-12-21**. Sources and version scope for each project are in [competitor-analysis.md](competitor-analysis.md).

## Legend

* **V** - Verified supported: the reviewed source documents the capability in the stated scope.
* **P** - Partially supported: a narrower related capability is documented (see notes).
* **I** - Available through integration: needs a separate implementation, backend or service.
* **C** - Commercial-only: verified as restricted to a commercial offering.
* **N** - Not found in reviewed documentation: *this is not proof of absence*.
* **U** - Unknown or unverified: insufficient evidence.

**Every cell not listed below is U.** The matrix lists only cells where the research found evidence; blank means U, not "no".
"Large" means streaming **or** large-data support. "LLM checks" counts evaluation sets/app evaluation only as P. "Repair" excludes merely
detecting errors. Standards (ODCS, JSON Schema, Arrow) describe formats; tools execute them.

## Classified cells

| Project | Pattern discovery | Regex inference | Semantic types | Schema validation | Profiling | Drift | ML dataset checks | LLM checks | Contracts | Repair | CLI | Large/streaming | Plugins |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Great Expectations | | | | V | | | | | | | | I | V |
| Pandera | | | | V | | | | | | | V | I | |
| Pydantic | | | | V | | | | | | P | | | P |
| Soda Core | | | | V | | I (Soda Cloud) | | | V | | V | I | |
| Frictionless | | | | V | | | | | | P | V | V | V |
| TDDA / Rexpy | V | V | | V | P | | | | | | V | | |
| YData Profiling | | | | | V | P | P | | | | | I | |
| DataProfiler | | | P | | V | P | | | | | | | P |
| whylogs | | | | P | V | V | V | | | | | V | P |
| Evidently | | | | | V | V | V | P | | | | | |
| Pointblank | | | | V | | | | | | | | I | |
| Deequ | | | | P | P | | P | | | | | V | |
| TensorFlow Data Validation | | | | V | V | V | V | | | | | I | P |
| grex | V | V | | | | | | | | | V | | |
| Presidio | | | P | | | | | | | | | I | P |
| Cleanlab | | | | | | | V | | P | P | | | |
| Deepchecks | | | | | | P | V | | | | | | |
| Ragas | | | | | | | | P | | | | | |
| DeepEval | | | | | | | | P | | | V | | |
| Hugging Face Datasets | | | | P | | | | | | | | V | |
| Argilla | | | | | | | P | P | | P | | | |
| Giskard | | | | | | | | P | | | | | |
| Data Contract CLI | P | | | V | P | | | | V | | V | I | |
| Open Data Contract Standard | | | | I | | | | | V | | I | | |
| JSON Schema | | | | I | | | | | P | | I | | P |
| dbt tests/contracts | | | | V | | | | | V | | V | I | P |
| Apache Arrow schemas | | | | P | | | | | | | | P | |
| OpenRefine | P | | | | P | | | | | P | P | | |
| **VeriPattern 0.12 + this work (this repo; synthetic-data tests only)** | V | V | V (format-level) | V | V | V (input drift) | V | V (structural) | V | V (suggest + approved apply) | V | P (chunked CSV validation; no streaming profile) | V (registry entry points, adapters) |

The VeriPattern row means *implemented, documented and covered by this repository's automated tests*; it does **not** claim parity in depth, accuracy at
scale, or speed with any project above (no cross-tool benchmark has been run).

## Interpretation notes

* **Soda:** the drift cell refers to Soda Cloud; its commercial terms are unverified. Local Core verifies contracts.
* **TDDA:** constraint discovery and Rexpy are documented; profiling here is limited to discovered constraint summaries.
* **YData/DataProfiler:** comparison or profile differences can expose changes; that does not establish a production drift-monitoring service.
* **Pydantic/Frictionless/OpenRefine:** coercion or configured transformations are narrower than autonomous repair.
* **Cleanlab:** documented filtering is a training workflow, not a general data-contract feature.
* **Presidio:** detection is limited to sensitive entities; anonymisation is not classified as correction of invalid data.
* **Argilla:** human annotation/curation is narrower than automatic checks or repair.
* **JSON Schema/ODCS:** a specification can express constraints but needs an implementation to execute validation.
* **Arrow/Hugging Face Datasets:** typed representations are narrower than comprehensive semantic or business-rule validation.
* **dbt:** contracts and tests differ; platform enforcement varies.
* **Giskard v3:** do not infer the older v2 tabular feature set from the current package.
