# Market positioning

**Research date:** 2026-12-21. Positioning below is a *hypothesis* derived from the sources in [competitor-analysis.md](competitor-analysis.md); it is not evidence of a market gap.

## Audiences already served

* **Python data practitioners:** Pandera and Pydantic focus on typed validation; TDDA adds constraint and regex discovery ([Pandera](https://pandera.readthedocs.io/en/stable/cli.html), [Pydantic](https://pydantic.dev/docs/validation/latest/get-started/), [TDDA](https://tdda.readthedocs.io/en/stable/cli.html)).
* **Data-platform and governance teams:** Great Expectations, Soda, dbt and Data Contract CLI emphasise checks, contracts and pipeline integration ([GX](https://docs.greatexpectations.io/docs/core/introduction/gx_overview/), [Soda](https://raw.githubusercontent.com/sodadata/soda-core/main/README.md), [dbt](https://docs.getdbt.com/docs/mesh/govern/model-contracts), [Data Contract CLI](https://cli.datacontract.com/index.md)).
* **ML practitioners:** TFDV, whylogs, Evidently, Cleanlab and Deepchecks cover different parts of profiling, drift and ML data quality ([TFDV](https://www.tensorflow.org/tfx/data_validation/get_started), [whylogs](https://whylabs.github.io/whylogs/index.html), [Evidently](https://docs.evidentlyai.com/quickstart_ml), [Cleanlab](https://docs.cleanlab.ai/stable/), [Deepchecks](https://docs.deepchecks.com/stable/getting-started/welcome.html)).
* **LLM and annotation teams:** Ragas, DeepEval, Giskard and Argilla address evaluation or human curation, which is not the same problem as structural dataset validation ([Ragas](https://docs.ragas.io/en/stable/concepts/datasets/), [DeepEval](https://deepeval.com/docs/getting-started), [Giskard](https://docs.giskard.ai/oss), [Argilla](https://docs.argilla.io/latest/)).
* **Analysts and curators:** OpenRefine emphasises interactive local cleaning; Frictionless emphasises portable tabular descriptions ([OpenRefine](https://openrefine.org/), [Frictionless](https://framework.frictionlessdata.io/)).

## Candidate opportunity (to validate, not assume)

A **lightweight, local-first, verification-first Python workflow** that joins: discover candidate formats -> a *human-approved* contract -> deterministic validation
-> fingerprint-based drift -> ML/LLM dataset gates, with every automated decision explained. TDDA already connects discovery and verification and several tools
run locally, so this is a positioning hypothesis; user demand and real-world accuracy remain **Unknown or unverified**.

## Integrate rather than rebuild

1. **Contracts/schemas:** JSON Schema import/export is implemented for the subset that preserves semantics, with an explicit report of lossy translations. Pandera, Pydantic and ODCS mappings were *not* implemented (their semantics were not verified closely enough to translate faithfully); use Data Contract CLI or dbt for their execution environments.
2. **Scale:** accept Arrow-compatible data and DataFrames rather than building a distributed engine; Spark-scale workloads belong to [Deequ](https://raw.githubusercontent.com/awslabs/deequ/master/README.md) or similar.
3. **PII:** the LLM-dataset module uses a small regex-based indicator set and states it is incomplete. An optional Presidio adapter would be preferable to growing it ([Presidio](https://presidio.dataprivacystack.org/)) — not yet built.
4. **Specialised ML/LLM analysis:** Cleanlab (label issues), Evidently (monitoring), Ragas/DeepEval (LLM evaluation) are deeper in their niches; VeriPattern keeps deterministic data checks separate from model-based evaluation.
5. **Regex discovery:** TDDA Rexpy and grex exist; the in-repo inferencer was built for determinism and explanation and has only been evaluated on synthetic labeled data. An independent head-to-head against Rexpy/grex is a pending task (see `docs/development/PROGRESS.md`).

Integration feasibility, license compatibility, maintenance effort and demand remain **Unknown or unverified**.
