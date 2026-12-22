# Competitor analysis

**Research date:** 2026-12-21 (live web research through official documentation, official repositories and PyPI JSON metadata).
**How to read this:** every material claim has a source URL. PyPI dates are the earliest upload timestamp of the cited version (UTC), not
announcement dates. Dependencies are selected direct requirements, **not measured install sizes**. Capability labels are defined in
[feature-comparison.md](feature-comparison.md); *Not found in reviewed documentation* never means "does not support". Items that could not be
verified are labelled **Unknown or unverified**. Existing in-repo analyses ([COMPETITOR_ANALYSIS.md](../COMPETITOR_ANALYSIS.md),
[COMPETITIVE_BENCHMARK_REPORT.md](../COMPETITIVE_BENCHMARK_REPORT.md)) were written earlier for the ML-leakage side of the project and are not replaced by this file.

## Data validation and profiling

| Project | Primary use / audience | License; latest release (PyPI unless noted) | Footprint (selected requirements) | Sources |
|---|---|---|---|---|
| Great Expectations | Declarative expectations and validation workflows; data engineers, platform teams | Apache-2.0; 1.25.0 (2026-11-12) | pandas, NumPy, SciPy, Pydantic, JSON Schema | [overview](https://docs.greatexpectations.io/docs/core/introduction/gx_overview/), [custom expectations](https://docs.greatexpectations.io/docs/core/customize_expectations/), [PyPI](https://pypi.org/pypi/great-expectations/json) |
| Pandera | DataFrame schema inference and validation; data scientists/engineers | MIT; 0.37.1 (2026-12-17) | Pydantic, typeguard; backends/CLI are extras | [CLI and backends](https://pandera.readthedocs.io/en/stable/cli.html), [PyPI](https://pypi.org/pypi/pandera/json) |
| Pydantic | Typed object validation/serialisation; application and API developers | MIT; 2.14.4 (2026-11-19) | pydantic-core (native), annotated-types | [docs](https://pydantic.dev/docs/validation/latest/get-started/), [PyPI](https://pypi.org/pypi/pydantic/json) |
| Soda Core | YAML data-contract and quality checks; data engineers | Repository license is Elastic License 2.0 while PyPI metadata says "Proprietary" — **determine the terms of the exact artifact before use**; 4.35.0 (2026-12-15) | Pydantic, YAML, requests, OpenTelemetry | [README](https://raw.githubusercontent.com/sodadata/soda-core/main/README.md), [LICENSE v4.35.0](https://raw.githubusercontent.com/sodadata/soda-core/v4.35.0/LICENSE), [PyPI](https://pypi.org/pypi/soda-core/json) |
| Frictionless | Describe/validate/transform tabular data; publishers, analysts | MIT; 5.21.0 (2026-10-15) | Pydantic, JSON Schema, petl, YAML, Typer | [docs](https://framework.frictionlessdata.io/), [PyPI](https://pypi.org/pypi/frictionless/json) |
| TDDA (incl. Rexpy) | Discover and verify constraints; regex inference from examples | MIT; 3.3.6 (2026-12-18) | pandas, NumPy, PyArrow, Polars | [CLI](https://tdda.readthedocs.io/en/stable/cli.html), [Rexpy API](https://tdda.readthedocs.io/en/v3.0.01/rexpy-api.html), [PyPI](https://pypi.org/pypi/tdda/json) |
| YData Profiling | Exploratory profiling reports | MIT; 4.18.4 (2026-04-22) | pandas, NumPy, SciPy, matplotlib, visions | [docs](https://docs.profiling.ydata.ai/latest/), [comparison](https://docs.profiling.ydata.ai/latest/features/comparing_datasets/), [PyPI](https://pypi.org/pypi/ydata-profiling/json) |
| Capital One DataProfiler | Dataset statistics, schema, sensitive-entity profiling | Apache-2.0; 0.14.0 (2026-09-10) | pandas, NumPy, PyArrow, SciPy (+ML extras) | [README](https://raw.githubusercontent.com/capitalone/DataProfiler/main/README.md), [PyPI](https://pypi.org/pypi/dataprofiler/json) |
| whylogs | Mergeable data profiles, constraints, monitoring | Apache-2.0; 1.6.4 (2024-12-03) | protobuf, whylogs-sketching, requests | [docs](https://whylabs.github.io/whylogs/index.html), [PyPI](https://pypi.org/pypi/whylogs/json) |
| Evidently | Data/ML/LLM evaluation and monitoring | Apache-2.0; 0.7.23 (2026-09-11) | pandas, NumPy, SciPy, scikit-learn, Plotly, Pydantic | [overview](https://docs.evidentlyai.com/introduction), [ML checks](https://docs.evidentlyai.com/quickstart_ml), [PyPI](https://pypi.org/pypi/evidently/json) |
| Pointblank | Readable table-validation plans and reports | MIT; 1.5.0 (2026-12-18) | Narwhals, great-tables, Click | [docs](https://posit-dev.github.io/pointblank/), [PyPI](https://pypi.org/pypi/pointblank/json) |
| Deequ | Distributed data-quality tests on Spark | Apache-2.0; GitHub 2.1.0 (2026-09-16); PyDeequ 1.7.0 (2026-09-14) | JVM (Java 11 for 2.1+), Spark | [README](https://raw.githubusercontent.com/awslabs/deequ/master/README.md), [release](https://github.com/awslabs/deequ/releases/tag/2.1.0), [PyDeequ](https://pypi.org/pypi/pydeequ/json) |
| TensorFlow Data Validation | Statistics, inferred schemas, anomalies, skew for ML pipelines | Apache-2.0; 1.22.0 (2026-12-19) | TensorFlow, Apache Beam, pandas, PyArrow | [guide](https://www.tensorflow.org/tfx/data_validation/get_started), [PyPI](https://pypi.org/pypi/tensorflow-data-validation/json) |

## Pattern discovery and regex inference

| Project | Use / audience | License; latest release | Footprint | Sources |
|---|---|---|---|---|
| grex | Generate regexes from examples | Apache-2.0; 1.4.6 (2025-11-14); Python binding 1.0.2 (2025-11-14) | Rust library/CLI; Python binding requires Python 3.12+ per its metadata | [repo](https://github.com/pemistahl/grex), [release](https://github.com/pemistahl/grex/releases/tag/v1.4.6), [PyPI](https://pypi.org/pypi/grex/json) |
| Presidio | Detect/de-identify PII | MIT; presidio-analyzer 2.2.366 (2026-10-27); moved from Microsoft to community ownership | spaCy, NumPy, Pydantic, phone-number libraries | [docs](https://presidio.dataprivacystack.org/), [PyPI](https://pypi.org/pypi/presidio-analyzer/json) |

## ML and AI data quality

| Project | Use / audience | License; latest release | Footprint | Sources |
|---|---|---|---|---|
| Cleanlab | Find label and other dataset issues | Apache-2.0; 2.9.0 (2026-01-13) | NumPy, pandas, scikit-learn, tqdm | [docs](https://docs.cleanlab.ai/stable/), [license](https://github.com/cleanlab/cleanlab/blob/master/LICENSE), [PyPI](https://pypi.org/pypi/cleanlab/json) |
| Deepchecks | ML data, split and model validation | PyPI reports **AGPL-3.0-or-later**; 0.19.1 (2024-12-15) — verify terms and current scope before integrating | pandas, scikit-learn, SciPy, plotting | [docs](https://docs.deepchecks.com/stable/getting-started/welcome.html), [PyPI](https://pypi.org/pypi/deepchecks/json) |
| Ragas | Evaluation datasets/experiments for RAG | Apache-2.0; 0.4.4 (2026-11-14) | datasets, Pydantic, OpenAI, LangChain | [datasets](https://docs.ragas.io/en/stable/concepts/datasets/), [license](https://github.com/vibrantlabsai/ragas/blob/main/LICENSE), [PyPI](https://pypi.org/pypi/ragas/json) |
| DeepEval | Test cases/metrics for LLM applications | Apache-2.0; 4.3.7 (2026-12-01) | pytest, Pydantic, OpenAI, OpenTelemetry | [quickstart](https://deepeval.com/docs/getting-started), [PyPI](https://pypi.org/pypi/deepeval/json) |
| Hugging Face Datasets | Load, process, stream and share AI datasets | Apache-2.0; `datasets` 5.2.0 (2026-11-09) | PyArrow, pandas, fsspec, Hub | [overview](https://huggingface.co/docs/datasets/index), [streaming](https://huggingface.co/docs/datasets/stream), [PyPI](https://pypi.org/pypi/datasets/json) |
| Argilla | Human feedback/annotation for NLP/LLM data | Apache-2.0; SDK 2.8.0 (2025-03-10) | HF Datasets, HTTPX, Pydantic; server for collaboration | [docs](https://docs.argilla.io/latest/), [license](https://github.com/argilla-io/argilla/blob/main/LICENSE), [PyPI](https://pypi.org/pypi/argilla/json) |
| Giskard | Behavioural testing/evaluation of LLM apps | Apache-2.0; 3.0.1 (2026-10-02); Python 3.12+ | `giskard-checks`; extras vary. v3 docs state no equivalent of v2 tabular models | [docs](https://docs.giskard.ai/oss), [PyPI](https://pypi.org/pypi/giskard/json) |

## Data contracts and schemas

| Project | Use / audience | License; latest release | Notes | Sources |
|---|---|---|---|---|
| Data Contract CLI | Import, lint, test, export contracts | MIT; 1.3.0 (2026-12-18) | Pydantic, YAML, JSON Schema, boto3; connectors via extras | [overview](https://cli.datacontract.com/index.md), [local files](https://cli.datacontract.com/testing/local), [PyPI](https://pypi.org/pypi/datacontract-cli/json) |
| Open Data Contract Standard | Platform-agnostic contract specification | Apache-2.0 (repo); 3.2.0 (2026-09-08) | A specification: validators/implementations carry their own dependencies | [standard](https://bitol-io.github.io/open-data-contract-standard/latest/), [release](https://github.com/bitol-io/open-data-contract-standard/releases/tag/v3.2.0) |
| JSON Schema | Structure/constraint language | Spec 2020-12 (publication day **Unknown or unverified**); Python `jsonschema` 4.26.0 (2026-01-07, MIT) | Spec repo contains BSD and AFL text; applicability per artifact unverified | [spec](https://json-schema.org/specification), [overview](https://json-schema.org/overview/what-is-jsonschema), [jsonschema](https://pypi.org/pypi/jsonschema/json) |
| dbt tests and contracts | SQL data tests and model-shape contracts | dbt-core Apache-2.0; 1.12.8 (2026-12-02) | Needs a warehouse adapter; enforcement depends on platform | [tests](https://docs.getdbt.com/docs/build/data-tests), [contracts](https://docs.getdbt.com/docs/mesh/govern/model-contracts), [PyPI](https://pypi.org/pypi/dbt-core/json) |
| Apache Arrow schemas | Typed columnar data and schemas | Apache-2.0; pyarrow 26.0.1 (2026-11-03) | A schema is not a business-rule framework | [data model](https://arrow.apache.org/docs/python/data.html), [PyPI](https://pypi.org/pypi/pyarrow/json) |

## Data cleaning

| Project | Use / audience | License; latest release | Notes | Sources |
|---|---|---|---|---|
| OpenRefine | Interactive local data exploration, cleaning, reconciliation | BSD-3-Clause; 3.10.1 (2026-03-04) | Java application (not the unrelated `openrefine-client` package) | [site](https://openrefine.org/), [cell editing](https://openrefine.org/docs/manual/cellediting), [release](https://github.com/OpenRefine/OpenRefine/releases/tag/3.10.1) |

## Limitations of this research

* Capability cells outside those listed in [feature-comparison.md](feature-comparison.md) are **Unknown or unverified**; the exercise did not read every documentation page of every project.
* Licenses were read from PyPI metadata or repository files at the research date; some are ambiguous (Soda Core, JSON Schema). Re-verify before depending on a project.
* No performance comparison against any competitor has been run (see [../performance.md](../performance.md)).
* VeriPattern's own implementation status is described in [../development/FEATURE_MATRIX.md](../development/FEATURE_MATRIX.md), not here.
