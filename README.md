<div align="center">

# VeriPattern

**Learn the structure of your data, generate validation rules automatically, and detect unexpected changes before they break your AI and data pipelines.**

[![PyPI version](https://img.shields.io/pypi/v/veripattern.svg)](https://pypi.org/project/veripattern/)
[![Docs](https://img.shields.io/badge/docs-mkdocs_pages-teal.svg)](https://parthivpandya.github.io/VeriPattern/)
[![CI](https://github.com/ParthivPandya/VeriPattern/actions/workflows/ci.yml/badge.svg)](https://github.com/ParthivPandya/VeriPattern/actions/workflows/ci.yml)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%20%7C%203.12%20%7C%203.13%20%7C%203.14-blue.svg)](https://www.python.org/downloads/)
[![License: Apache-2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![Security: Bandit](https://img.shields.io/badge/security-bandit_0_issues-brightgreen.svg)](docs/SECURITY.md)
[![Code Style: Ruff](https://img.shields.io/badge/code%20style-ruff-261230.svg)](pyproject.toml)

*Point VeriPattern at a table, a file or a stream of records. It learns the formats, types and ranges that your data follows, turns them into rules a person can review and approve, and then tells you when new data stops looking like the old data. It runs locally (no network calls, no telemetry), never enforces a rule it inferred until you approve it, and is just as explicit about what it could not determine. The same verification-first approach also powers its ML-leakage auditing and verified AutoML ([part 2](#part-2--ml-leakage-audit--verified-automl)).*

[How it works](#how-it-works) · [60-second tour](#60-second-tour) · [Features F01–F20](#features-f01f20) · [CLI](#command-line) · [Install](#1-installation) · [Known limits](#known-limits) · [ML leakage audit & AutoML](#part-2--ml-leakage-audit--verified-automl) · [Docs](#-documentation-index)

</div>

---

> **Status: Beta (0.13.0 released; F15–F19 below are unreleased work on `main`).** The data-quality layer (F01–F19) has been exercised on **one OS and one Python version (Windows, 3.14)** and on **synthetic data**; the CI matrix for Python 3.11–3.14 on Linux, macOS and Windows is configured but its results for this layer are not recorded here. An [independent review](docs/reviews/INDEPENDENT_REVIEW.md) found and fixed a dozen defects and lists the open ones; it does **not** consider the layer production-ready. F20 (browser playground) is **not built**. Read [Known limits](#known-limits) before relying on it.

## How it works

```text
 LEARN                     GENERATE                    DETECT                      ACT
 discover formats, types   turn what was learned       validate new data,          repair suggestions,
 and ranges; infer regexes into reviewable rules       compare against a           ML and LLM dataset
 from examples             (contracts, plain-English)  fingerprint, flag drift     checks, CI exit codes
        \________ nothing inferred is enforced until a person approves it ________/
```

* **Learn.** [`discover`](docs/data-quality/discovery.md), [`infer_regex`](docs/data-quality/discovery.md), [`profile`](docs/data-quality/profiling.md) and a [semantic pattern registry](docs/data-quality/patterns.md) describe what a column looks like (an email, a `CUS-000123` identifier, an ISO date) and how confident that description is.
* **Generate.** [Contracts](docs/data-quality/contracts.md) and [natural-language rules](docs/data-quality/nl-rules.md) turn those observations into explicit constraints. Inferred constraints sit in a *proposal* until `approve()` is called; every approval records who and why.
* **Detect.** [`validate`](docs/data-quality/validation.md) checks records against approved rules with stable issue codes. [Fingerprints](docs/data-quality/drift.md) are privacy-preserving summaries (no raw records) that you compare against new data to catch schema, format, null-rate and distribution changes, with the evidence for each finding.
* **Act.** [Repair plans](docs/data-quality/repair.md) are dry-run suggestions with before/after examples. [ML-readiness](docs/data-quality/ml.md) and [LLM-dataset](docs/data-quality/llm.md) checks catch problems before training. A [CLI](docs/data-quality/cli.md) with documented exit codes plugs all of it into CI.

## 60-second tour

```python
import random

import veripattern as vp

rng = random.Random(0)


def customers(n, prefix="CUS-", top=100):
    return [
        {"customer_id": f"{prefix}{i:06d}", "email": f"user{i}@example.com", "age": 20 + i % 50,
         "plan": rng.choice(["free", "pro"]), "amount": round(rng.uniform(5, top), 2)}
        for i in range(n)
    ]


train = customers(300)
today = customers(300, prefix="CUSTOMER-", top=400)  # the id format and the amounts changed upstream
today[0]["email"] = "not-an-email"

# 1. LEARN the structure (a suggestion, never an enforced rule)
print(vp.infer_regex([r["customer_id"] for r in train]).regex)  # ^CUS-[0-9]{6}$

# 2. GENERATE rules: a proposal that a person reviews and approves
contract = vp.contract.infer(train, dataset="customers")
contract.approve_all(by="data-owner")

# 3. DETECT: validate against the approved rules ...
print(contract.validate(train).valid, contract.validate(today).valid)  # True False

# ... and compare against a baseline fingerprint (no raw records stored)
report = vp.fingerprint(train).compare(today)
print(report.drifted, report.max_severity.value)  # True critical
```

The same API covers the rest of the toolkit:

```python
import veripattern as vp

# Plain-English rules are interpreted, shown to you, and enforced only after approval
rules = vp.from_text("Age must be between 18 and 100.", columns=["age"])
rules.approve_all(by="reviewer")
print(rules.validate([{"age": 34}, {"age": 17}]).invalid_records)  # 1

# Repairs are a dry run: nothing changes until you approve named operations
plan = vp.suggest_repairs([{"name": " Ana ", "n": "1"}, {"name": "Li", "n": "2"}, {"name": "Bo ", "n": "3"}])
print([op.operation for op in plan.operations])  # ['trim_whitespace', 'convert_numeric_strings']

# Dataset checks before training
print(vp.ml.check_dataset([{"x": i, "y": i % 2} for i in range(60)], target="y", task="classification").ready)

chat = [{"messages": [{"role": "user", "content": f"hi {i}"}, {"role": "assistant", "content": f"hello {i}"}]} for i in range(5)]
print(vp.llm.validate_dataset(chat, format="chat").valid)
```

Learn a pattern in plain English, diff two dataset versions, and generate test data (**F15–F17, unreleased since 0.13.0**):

```python
import veripattern as vp

# F15 - learn a pattern and have it explained in plain English
learner = vp.PatternLearner().fit(["AB-2024-001", "CD-2025-002", "EF-2026-003"])
print(learner.explain().splitlines()[2:4])  # ['Segment 1:', 'Two uppercase alphabetic characters']

# F17 - what changed between two versions of a dataset?
old = [{"id": f"C-{i:04d}", "plan": "free"} for i in range(100)]
new = [{"id": f"C-{i:04d}", "plan": "pro" if i % 20 == 0 else "free"} for i in range(10, 110)]
diff = vp.diff(old, new, key="id")
print(diff.rows_added, diff.rows_removed, diff.rows_modified, diff.has_breaking)  # 10 10 4 False

# F16 - synthetic test data from discovered formats (a copy check against the original is available; not a privacy guarantee)
synthetic = vp.discover(old).generate(rows=5, seed=1, reference=old)
print(len(synthetic), synthetic.report.row_copies)  # 5 0
```

## Features F01–F20

Everything below is local and deterministic, importable from `veripattern`, and **Beta**. Values are redacted in exports by default. F01–F14 shipped in 0.13.0; **F15–F19 are on `main` but not released**; F20 is not built.

| ID | Capability | What it gives you | Python | CLI |
|---|---|---|---|---|
| **F01** | [Universal validation](docs/data-quality/validation.md) | Rule engine for scalars, columns, records, nested JSON and DataFrames; types, ranges, patterns, uniqueness, allowed values, cross-field rules; stable issue codes, exact counts, redacted exports, chunked CSV | `validate`, `validate_file` | `dq validate` |
| **F02** | [Semantic pattern registry](docs/data-quality/patterns.md) | 39 built-in semantic types (email, UUID, ISO dates, IBAN, country codes, ...) with examples and limitations; register your own; plugin entry points | `list_patterns`, `get_pattern`, `register_pattern` | `patterns list`, `patterns describe` |
| **F03** | [Automatic pattern discovery](docs/data-quality/discovery.md) | Per-column candidate formats with support and coverage, semantic-type candidates, ambiguity and limitation notes; candidates are never enforced | `discover` | `dq discover` |
| **F04** | [Data-quality profiling](docs/data-quality/profiling.md) | Missing values, types, formats (as masks, not values), duplicates, outliers, relationships, a heuristic quality score; text, JSON, HTML, Markdown | `profile` | `scan`, `dq profile` |
| **F05** | [Regex inference](docs/data-quality/discovery.md) | Readable full-match regexes from examples, with explanations, negative examples, three generalisation levels, Python/PCRE/JavaScript/Rust dialects; declines when values have no shared format | `infer_regex` | `regex` |
| **F06** | [Data adapters](docs/data-quality/adapters.md) | One engine over lists of records, dicts of columns, pandas, Polars, PyArrow, CSV/TSV/JSON/JSONL/Parquet/Excel; custom adapters | `load_table`, `register_adapter` | every command takes a file |
| **F07** | [Drift detection](docs/data-quality/drift.md) | Schema, type, null-rate, category, numeric-distribution, length and format drift with severity, effect size, evidence and recommended actions; accept known changes | `compare` | `dq compare` |
| **F08** | [ML dataset readiness](docs/data-quality/ml.md) | Target, feature, duplicate, leakage-indicator, time-series and train/test split checks, each labelled *confirmed* or *heuristic*; scikit-learn gate | `ml.check_dataset`, `ml.compare_splits` | `ml-check` |
| **F09** | [LLM dataset validation](docs/data-quality/llm.md) | 9 dataset formats (chat, instruction, preference, RAG, tool-call, ...), structure, duplicates and near-duplicates, split overlap, PII indicators; reports never contain record text | `llm.validate_dataset` | `llm-check` |
| **F10** | [Command-line interface](docs/data-quality/cli.md) | Machine-readable stdout, diagnostics on stderr, config files, documented exit codes (0 ok, 1 findings, 2 usage, 3 input, 4 internal) | - | `scan`, `dq ...`, ... |
| **F11** | [Dataset fingerprints](docs/data-quality/drift.md) | Versioned `.vpf` JSON summary: structure, formats, rates, distributions; no raw records, no timestamps, rare values suppressed, three privacy levels | `fingerprint`, `learn`, `load_fingerprint` | `fingerprint` |
| **F12** | [Data contracts](docs/data-quality/contracts.md) | Infer a *proposal*, approve per constraint with reviewer and reason, YAML/JSON files, breaking-change diff between versions, JSON Schema export/import with a loss report | `contract.infer`, `Contract` | `contract infer\|approve\|validate\|diff\|json-schema` |
| **F13** | [Explainable repair](docs/data-quality/repair.md) | Dry-run repair plans with reason, affected count, before/after examples, loss and reversibility; audit log and revert; never invents values, strips leading zeros or guesses ambiguous dates | `suggest_repairs` | `repair` |
| **F14** | [Natural-language rules](docs/data-quality/nl-rules.md) | A documented grammar turns sentences into structured rules you can edit and approve; contradictions and ambiguity are reported; optional AI interpretation only through an interpreter you supply | `from_text` | - |
| **F15** | [Pattern learner](docs/data-quality/learner.md) *(unreleased)* | An interpretable, LLM-free estimator: `fit`, `partial_fit`, `matches`, and `explain()` that describes each segment and separator in plain English. Not an online algorithm; evaluated on synthetic data only | `PatternLearner` | - |
| **F16** | [Synthetic data from patterns](docs/data-quality/synthetic-data.md) *(unreleased)* | Deterministic test data from discovered formats, with an optional copy check against the original. Structure-faithful only, and **not a privacy guarantee** | `DiscoveryProfile.generate` | - |
| **F17** | [Dataset diff](docs/data-quality/diff.md) *(unreleased)* | Rows added/removed/modified by key, columns, type and format changes, and a breaking-change classification; output is redacted by default | `diff` | `diff` |
| **F18** | [scikit-learn step](docs/data-quality/sklearn.md) *(unreleased)* | `PatternValidator` validates each batch against approved structural expectations (supplied or learned with a named approver); ranges and allowed sets are opt-in | `veripattern.integrations.PatternValidator` | - |
| **F19** | [GitHub Action](docs/data-quality/github-action.md) *(unreleased)* | A composite action that validates a dataset against a contract (optional diff). Tested against stubs; **not run on a GitHub runner** | - | - |
| **F20** | [Browser playground](docs/development/PLAYGROUND_DESIGN.md) | **Not built.** Running the engine in the browser needs a decision between Pyodide, a JavaScript port and a local server, and depends on the import-weight issue (D-04) | - | - |

## Command line

```bash
veripattern scan data.csv                                   # profile + candidate patterns in one pass
veripattern regex ids.txt                                   # infer a regex from example lines
veripattern contract infer data.csv -o proposal.yaml        # a proposal; approve before enforcing
veripattern contract approve proposal.yaml --by alice -o customers.yaml
veripattern dq validate data.csv --contract customers.yaml --fail-on error
veripattern fingerprint train.csv -o base.vpf
veripattern dq compare base.vpf new.csv --fail-on high      # exit 1 when drift reaches "high"
veripattern diff v1.csv v2.csv --key customer_id            # rows/columns/format changes (unreleased)
veripattern repair messy.csv                                # dry run; --apply --approve reversible -o clean.csv
veripattern ml-check train.csv --target label --test test.csv
veripattern llm-check train.jsonl --format chat --max-tokens 4096
```

`validate`, `discover`, `profile` and `compare` already existed as legacy commands with other arguments, so their data-quality versions live under `veripattern dq`. See the [CLI reference](docs/data-quality/cli.md).

## Where it fits

| If you need | Consider |
|---|---|
| Fast, high-volume, simple pass/fail checks on DataFrames | native pandas / PyArrow / SQL checks. In VeriPattern's own measurements a single-regex check is roughly 10–50x slower than native ([performance](docs/performance.md)) |
| A mature expectation suite with stores, orchestration integrations and Spark/SQL execution | Great Expectations, Pandera, Soda, Deequ. VeriPattern does not replace them and has not been benchmarked against them ([comparison](docs/research/feature-comparison.md), based on public documentation) |
| Learned formats, reviewable inferred rules, privacy-preserving fingerprints and drift evidence in one local package, plus ML-leakage auditing | VeriPattern |

## Known limits

Read these before relying on the data-quality layer; the [limitations page](docs/data-quality/limitations.md) and the [independent review](docs/reviews/INDEPENDENT_REVIEW.md) have the full list.

* **Verification scope.** Tested on Windows with Python 3.14 only. Accuracy figures (100 % recall/precision on [19 synthetic datasets](docs/benchmarks/pattern-inference-accuracy.md)) show the algorithm works on formats it was designed for and say nothing about real-world accuracy. No real-data corpus and no competitor benchmark exist yet.
* **Inference is a suggestion.** Rare formats (under 2 % beside a 90 %+ format) are set aside as likely noise and reported, which helps from about a few hundred examples at 5 % junk; one extreme value inside the dominant structure can still widen a length range. Observed minimums/maximums are not business limits, and a semantic match checks format, not existence. A contract that still has unapproved proposals validates as `valid=True` but reports `status="valid_with_unenforced_constraints"` and a `RULES_NOT_APPROVED` warning; use `require_approved=True` / `--require-approved` for a hard gate.
* **Untrusted inputs.** Contract and rule files are data and are never executed, but their regexes run in Python's `re`. Regexes are now checked at load time and for compiled patterns too (nested quantifiers and repeated ambiguous alternation such as `(a|aa)+` are rejected, decided from Python's parse tree), but this is a conservative filter, **not a proof**: other exponential shapes may exist and `re` has no timeout. **Do not load contract files from untrusted sources.**
* **Performance.** Pure-Python loops: roughly 8–12k rows/s for validation and 1–2k rows/s for discovery and fingerprints on the reference machine, from a single run. `import veripattern` takes several seconds because the package imports the audit stack eagerly and has nine mandatory dependencies.
* **Not provided.** Pandera / Pydantic / Open Data Contract Standard conversion; DuckDB, SQLAlchemy, Hugging Face and Spark adapters; concept-drift or model-quality monitoring; factual or semantic checks of LLM data; the F20 browser playground; statistical fidelity or privacy guarantees for synthetic data.

---

# Part 2 — ML leakage audit & verified AutoML

VeriPattern started as a verification-first layer for machine learning, and that capability is unchanged.

**The verification-first orchestration layer for machine learning: give it data, get the most defensible model the evidence supports.**

*Profile your data, build and compare candidate models with leakage-aware validation, and ship a verified model package. VeriPattern asks you only what the data cannot answer, and refuses to hand over a model it cannot defend. Under the hood: check whether data is ready, whether a candidate model is better on the same holdout, and whether a discovered pattern helps on new data. Audit evaluation leakage along the way without replacing your training stack or uploading your data.*

[Quickstart (`veripattern.audit`)](#-quickstart) · [L1–L8 Leakage Taxonomy](#-l1l8-leakage-taxonomy) · [Pipeline & Permutation Audit](#2-audit-datasets--real-sklearn-pipelines-veripatternaudit) · [TrainGuard](#5-veripattern-trainguard-trainingsession--veripatterntrain) · [Reproducible Benchmarks](#-reproducible-benchmarks-veripattern-v090-seed42) · [CLI & Integrations](#-cli-pytest-sarif--framework-integrations)

---

**Honest by design:** missing evidence is reported as `NOT_EVALUATED`, distribution shift is kept separate from contamination leakage, and known detection misses are published beside the benchmarks. Each claim is tied to a test in [Trust and evidence](docs/TRUST_AND_EVIDENCE.md#honest-by-design).

## Orchestration flow

<p align="center">
  <img src="docs/assets/veripattern-overview.jpg" alt="VeriPattern flow: Data, Profile, Split Strategy, Candidates, Leakage Audit, Holdout Verdict, Model Package" width="900">
</p>

```text
data -> profile -> task + split strategy -> pipeline + candidates -> leakage audit
     -> holdout verdict -> model package (model, API, card, evidence, repro)
```

Each stage is a verified step, not a guess. See [the orchestration architecture](docs/ORCHESTRATION.md) and [AutoML](docs/AUTOML.md). Today this covers tabular classification and regression; other tasks and modalities are on the [roadmap](docs/ROADMAP.md) and are not claimed.

## ⚡ Why VeriPattern?

An evaluation can be free of known leakage and still be unfit for release: an
input field can disappear, overall accuracy can hide a regression in a segment,
or a pattern that worked on one dataset can fail on the next. VeriPattern gives
teams separate evidence for these decisions.

| Workflow | Decision |
|---|---|
| [Dataset readiness](docs/CI_QUALITY_GATES.md#validate-a-data-or-model-release) | Did the new snapshot drop fields, change types, or add too many missing values? |
| [Evaluation integrity](docs/CI_QUALITY_GATES.md) | Are the supplied splits, feature availability, and label windows consistent with the evaluation? |
| [Model comparison](docs/CI_QUALITY_GATES.md#validate-a-data-or-model-release) | Does the candidate regress overall or in an important segment on the same labeled holdout? |
| [Pattern reuse](docs/API_REFERENCE.md#evaluate-pattern-reuse-from-the-cli) | Does a registered pattern improve results on separate data versus a model trained without it? |

**VeriPattern** (formerly **Universal Pattern Intelligence / UPI**) combines the release workflows above with three existing capabilities:

1. **Product 1 — VeriPattern Audit (`veripattern.audit`):**
   - **Dataset & Pipeline Auditing:** Screens for linear and non-linear single-feature proxies, full-data target encoding (`L5`), globally standardized pre-scaled matrices, near-duplicates (`L6`), inferred entity/timestamp overlap (`L7`), and multi-step `horizon_contamination` (`L2`). See measured runtimes by profile in [the benchmarks](docs/BENCHMARKS.md).
   - **Structure-Preserving Label-Permutation Backstop:** Runs parallel CV permutation audits defaulting to **`n_permutations=19`** ($p_{\min} = 0.05$ statistical resolution; `profile="permutation"` or `"strict"`), automatically selecting `unrestricted`, `within_group`, `cluster_shuffle`, `circular_shift` / `block_permutation`, or `panel_block_permutation`, with zero chance-value substitution on failed runs.
   - **Distribution Shift Separated from Contamination Leakage:** `L8 adversarial_drift` populates a 5-part `drift_assessment` (`contamination_leakage_risk`, `distribution_shift`, `model_performance_degradation_risk`, `applicability_risk`, `statistical_uncertainty`) without falsely labeling legitimate year-over-year population shifts as training contamination.
   - **Honest 4-State Semantics & Governed Suppressions:** Never turns omitted inputs (`test_data`, `groups`, `timestamps`) into green `PASS`, and requires fail-closed ISO expiry + governance metadata (`owner`, `issue_ref`, `approved_by`) for suppressions (never indistinguishable from clean `PASS`).
2. **Product 2 — VeriPattern Validate (`veripattern.analyze`):**
   - **Scientific Execution Attestation (`ScientificExecutionAttestation`):** Never falsely reports `fold_local_discovery_enforced=True` unless `nested_execution_status == "SUCCEEDED"`; tracks attempted, succeeded, skipped, failed folds, discovered fold pattern IDs, incomplete reasons, and returns `NO_COMPATIBLE_PATTERN` when zero compatible patterns exist.
   - **Purged Walk-Forward & Panel Splitters:** Exposes `validation="purged_walk_forward"` / `"panel_walk_forward"`, `purge_samples`, `embargo_samples`, `label_end_times`, `sort_timestamps`, `strict_task`, `PurgedEmbargoedSplit`, and `PanelTimeSeriesSplit`.
3. **Product 3 — VeriPattern Registry (`ExperimentRegistry`, `veripattern.evidence`):**
   - **Append-Only Immutable Provenance:** `ExperimentRecord` defaults to `leakage_status="NOT_EVALUATED"` (`leakage_passed=None`), captures `git_commit`, `dirty_working_tree`, `source_tree_hash`, `wheel_sha256`, `dependency_lock_hash`, `split_manifest`, and full `config_payload`. Enforces `INSERT`-only immutability, separates `replay(...)` (strict data match), `re_evaluate(...)`, and signed `veripattern-evidence/` portability (`require_pinned_auditor=True`).
   - **CI, Pytest, Text/Image & Framework Integrations:** `.github/actions/veripattern-gate/action.yml`, `veripattern audit`, `veripattern gate --format sarif`, `pytest11`, `.pre-commit-hooks.yaml`, `audit_text_splits`, `audit_image_splits` (marking non-decoded image paths `NOT_EVALUATED` if Pillow is absent), PyTorch Lightning / Hugging Face callbacks, MLflow/W&B, Polars, and Jupyter `_repr_html_()`.

---

## 🎯 L1–L8 Leakage Taxonomy

| Taxonomy ID | Category | Implemented Checks (`veripattern.audit`) |
|---|---|---|
| **L1** | Target & Proxy Column Leakage | `target_leakage` (names, Pearson/Spearman, single-feature AUC, CV depth-2 tree, categorical OOF acc) |
| **L2** | Temporal & Future Leakage | `future_leakage`, `horizon_contamination` (future names, timestamp monotonicity, group-wise horizon alignment) |
| **L3** | Pre-Split Preprocessing Leakage | `global_preprocessing_leakage` (nested `Pipeline`/`ColumnTransformer` state + pre-scaled input heuristics) |
| **L4** | Pre-Split Feature Selection Leakage | `feature_selection_leakage` (fitted `SelectKBest` / selectors outside folds) |
| **L5** | Target Encoding & Aggregate Leakage | `target_encoding_leakage` (full-data group-to-target rate determinism & fitted `TargetEncoder`s) |
| **L6** | Duplicates, Near-Duplicates & SMOTE | `train_test_overlap`, `duplicate_rows`, `oversampling_leakage` (exact hashes, RMS standardized distance, SMOTE spacing) |
| **L7** | Group Overlap & Sliding Windows | `group_overlap`, `rolling_window_leakage` (explicit groups, inferred ID overlap, unpurged shifted rows) |
| **L8** | Holdout Adaptation & Covariate Shift | `adversarial_drift` (train-vs-test CV AUC), `holdout_reuse_leakage` (`ExperimentRegistry`), permutation gap |

---

## 🚀 Quickstart

**Start with the decision you need to make.** Check [a data or model release](docs/CI_QUALITY_GATES.md#validate-a-data-or-model-release)
or [measure whether a pattern transfers](docs/API_REFERENCE.md#evaluate-pattern-reuse-from-the-cli)
from the current checkout. To try the evaluation integrity check, reproduce
a clean split, a planted leak, and an incomplete audit.
From a checkout, run:

```bash
pip install -e ".[cli,parquet]"
python examples/audit_quickstart.py --parquet --output audit-demo
```

See the [grouped tabular and forecasting case studies](docs/CASE_STUDIES.md#when-fixing-the-evaluation-lowers-the-score)
for reproducible examples where fixing leakage lowers the validation score.
To introduce the check without blocking builds, start with the
[report-only CI guide](docs/CI_QUALITY_GATES.md).

The demo writes JSON reports. The clean fixture exits `0` with `WARN` for
unavailable evidence; the known leak and the strict incomplete case exit `1`.
Report-only mode keeps `BLOCK` in the report but exits `0`; invalid arguments still exit nonzero.
Remove `future_target` and rebuild the dataset from features available at prediction time to resolve the planted leak.
See the [CI gate guide](docs/CI_QUALITY_GATES.md) to start in report-only mode and enable blocking when ready.

### 1. Installation

> **Status:** Beta. Current release: `0.13.0`. It adds the **data-quality layer** (F01–F14, see [above](#features-f01f20) and its [known limits](#known-limits); F15–F19 are on `main` and unreleased) on top of the 0.12.0 trading-validation tools (`TradingDaySplit`, `cost_aware_placebo`, rule evidence bar and hypothesis registry, segmented drift, cross-index expectancy, report bundles) and the ML tools `automl`, `profile`, `dataset-readiness`, `model-compare`, `pattern-transfer`, `text-overlap`, `llm-config-check` and `evidence-card`. `automl` builds and verifies tabular classification and regression models today; see [Verified AutoML](docs/AUTOML.md) for what it does not cover.

```bash
# Minimal local-first core (`veripattern.audit` + tabular/time-series engine)
pip install veripattern

# Data-quality layer (F01-F19): the core install is enough for records, dicts, pandas and CSV/JSON/JSONL
pip install "veripattern[dq]"        # + YAML contracts, PyArrow/Parquet, Polars, Excel, CLI
pip install "veripattern[yaml]"      # or individually: yaml, arrow, polars, excel

# Modular optional extras
pip install "veripattern[cli]"       # Typer + Rich CLI (`veripattern audit`, `gate`, `analyze`, ...)
pip install "veripattern[cli,parquet]" # CLI plus Parquet input support
pip install "veripattern[api]"       # FastAPI + Uvicorn REST server & HTTP client
pip install "veripattern[gbdt]"      # XGBoost & LightGBM adapters (macOS: `brew install libomp`)
pip install "veripattern[ml]"        # PyTorch MLP adapter
pip install "veripattern[postgres]"  # PostgreSQL + pgvector backend
pip install "veripattern[duckdb]"    # DuckDB analytics backend
pip install "veripattern[mcp]"       # FastMCP server for AI agents
pip install "veripattern[s3]"        # S3-compatible artifact storage (boto3)
pip install "veripattern[all]"       # All core runtime extras (cli, api, gbdt, ml, postgres, duckdb, mcp, s3)

# Dedicated TrainGuard & tracking extras
pip install "veripattern[lightning]"    # PyTorch Lightning callback & lifecycle
pip install "veripattern[transformers]" # Hugging Face Transformers integration
pip install "veripattern[llm]"          # Transformers + PEFT (LoRA/QLoRA) + TRL + Accelerate
pip install "veripattern[catboost]"     # CatBoost adapter
pip install "veripattern[tensorflow]"   # TensorFlow / Keras callback & adapter
pip install "veripattern[optuna]"       # Optuna hyperparameter optimization inside CV
pip install "veripattern[tracking]"     # MLflow + Weights & Biases tracking
```

> **Migrating from `upi-engine` (`UPI`)?** Read [`docs/MIGRATION_GUIDE.md`](docs/MIGRATION_GUIDE.md).

### 2. Audit Datasets & Real `sklearn` Pipelines (`veripattern.audit`)

```python
import numpy as np
import pandas as pd
from sklearn.datasets import load_breast_cancer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
import veripattern

# 1) Audit a real clinical dataset split (no planted fake traps)
bc = load_breast_cancer(as_frame=True)
df_train, df_test = train_test_split(bc.frame, test_size=0.25, stratify=bc.target, random_state=42)

clean_audit = veripattern.audit(
    df_train,
    target="target",
    test_data=df_test,
    non_temporal=True,
    independent_entities=True,
)
print(clean_audit.summary)
assert not clean_audit.has_failures  # Strong clinical features (AUC~0.975) emit WARN, zero false FAIL

# 2) Catch a non-linear proxy threshold (`failure = signal > 0.5`) AND full-data target encoding
rng = np.random.default_rng(42)
sig = rng.normal(size=200)
leaked_df = pd.DataFrame({
    "signal": sig,
    "dept": rng.choice(["icu", "cardio", "er", "neuro"], size=200),
    "failure": (sig > 0.5).astype(int),
})
leaked_df["dept_rate_enc"] = leaked_df.groupby("dept")["failure"].transform("mean")
bad_audit = veripattern.audit(leaked_df, target="failure", non_temporal=True, independent_entities=True)
assert bad_audit.has_failures
failed_checks = {c.check_id for c in bad_audit.leakage_report.checks if c.status == "fail"}
assert {"target_leakage", "target_encoding_leakage"}.issubset(failed_checks)

# 3) Audit an actual sklearn Pipeline + empirical label-permutation sanity check (default p_min=0.05 at 19 perms)
pipe = Pipeline([("scaler", StandardScaler()), ("clf", LogisticRegression(max_iter=500))])
pipe_audit = veripattern.audit(
    pipe,
    bc.data,
    bc.target,
    cv=5,
    profile="permutation",
    n_permutations=19,
    non_temporal=True,
    independent_entities=True,
)
assert pipe_audit.permutation_report is not None
assert pipe_audit.permutation_report.observed_cv_score > 0.98
assert pipe_audit.permutation_report.permuted_cv_mean < 0.60
assert abs(pipe_audit.permutation_report.attainable_min_p_value - 0.05) < 1e-9
assert pipe_audit.permutation_report.contamination_suspected is False
assert pipe_audit.permutation_report.signal_beyond_null is True
assert pipe_audit.permutation_report.evidence_tier == "screening"  # Use profile="confirmatory" (>= 199 perms) for confirmatory evidence
```

### 3. Chronological Walk-Forward Analysis, Nested CV & Holdout Report (`veripattern.analyze`)

```python
import numpy as np
import pandas as pd
import veripattern

rng = np.random.default_rng(42)
t_idx = pd.date_range("2026-01-01", periods=110, freq="5min")
temp = np.sin(np.linspace(0, 8 * np.pi, 110)) + rng.normal(0, 0.35, 110)
vib = 0.6 * temp + rng.normal(0, 0.6, 110)
# Multi-factor noisy target so no single sensor acts as a deterministic post-event proxy
failure = (0.7 * temp + 0.8 * vib + rng.normal(0, 0.4, 110) > 0.5).astype(int)

df_all = pd.DataFrame({
    "timestamp": t_idx,
    "temperature": 50.0 + temp * 5.0,
    "vibration": vib,
    "failure": failure,
})

report = veripattern.analyze(
    df_all.iloc[:80].copy(),
    target="failure",
    task="classification",
    timestamp="timestamp",
    test_data=df_all.iloc[80:].copy(),
    validation="purged_walk_forward",
    forecast_horizon=1,
    purge_samples=1,
    independent_entities=True,
    domain="plant_maintenance",
    discover=False,  # Opt-in nested discovery with discover=True when pattern mining is desired
)
print(report.summary)
assert not report.leakage_report.has_failures
assert report.nested_execution_status == "NOT_REQUESTED"
assert report.fold_local_discovery_enforced is False
assert report.test_report is not None
```

### 4. Purged Label-Span Validation, Placebos & External Auditor Trust

```python
import numpy as np
import pandas as pd
from veripattern import (
    ReplicationEvidence,
    validate_series,
    sign_replication_manifest,
    verify_replication_manifest,
)
from veripattern.packs import TrustedKeyStore, generate_ed25519_keypair

rng = np.random.default_rng(42)
ts = pd.date_range("2026-01-01", periods=120, freq="1h")
f0, f1 = rng.normal(size=120), rng.normal(size=120)
df_ts = pd.DataFrame({
    "ts": ts,
    "label_end": ts + pd.Timedelta(hours=6),
    "f0": f0,
    "f1": f1,
    "y": (0.8 * f0 + 0.7 * f1 > 0.0).astype(int),
})
verdict = validate_series(
    df_ts, target="y", timestamp="ts", label_end_times="label_end",
    forecast_horizon=1, n_splits=4, n_trials=2, n_placebo=10,
)
assert verdict.verdict == "PASS"

priv_aud, pub_aud = generate_ed25519_keypair()
store = TrustedKeyStore()
store.register_auditor("auditor.external", pub_aud, credential_ref="ext-audit-1")
signed = sign_replication_manifest(
    ReplicationEvidence(
        dataset_id="val-cohort-b", dataset_hash="sha256:val",
        source_id="site-b", cohort_id="cohort-b",
        independence_method="external_audit", is_independent_replication=True,
    ),
    private_pem=priv_aud, issuer_id="site-b", auditor_id="auditor.external",
    audit_report_hash="sha256:rep", methodology="purged_walk_forward", split_protocol="site_b",
)
ok, tier, _ = verify_replication_manifest(signed, trusted_keys=store)
assert ok and tier.value == "INDEPENDENTLY_AUDITED"
```

### 5. VeriPattern TrainGuard (`TrainingSession` & `veripattern.train`)

```python
import tempfile
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
import veripattern

rng = np.random.default_rng(7)
X_tr = rng.normal(size=(120, 4))
y_tr = ((1.2 * X_tr[:, 0] - 0.8 * X_tr[:, 1] + rng.normal(0, 0.3, 120)) > 0).astype(int)
X_te = rng.normal(size=(40, 4))
y_te = ((1.2 * X_te[:, 0] - 0.8 * X_te[:, 1] + rng.normal(0, 0.3, 40)) > 0).astype(int)

session = veripattern.TrainingSession(
    task="binary_classification",
    target="fraud",
    validation="stratified",
    policy="strict",
    seed=7,
)
session.prepare(pd.DataFrame(X_tr, columns=["a", "b", "c", "d"]), y_tr, X_test=pd.DataFrame(X_te, columns=["a", "b", "c", "d"]), y_test=y_te)
session.fit(LogisticRegression(max_iter=300, random_state=7))
report = session.verify()
assert report.overall_verdict in ("PASS", "WARN")
assert len(report.verification.checks) == 10

with tempfile.TemporaryDirectory() as tmp:
    bundle_dir = session.export(Path(tmp) / "model-evidence")
    assert veripattern.verify_model_evidence(bundle_dir).integrity_verified
    assert veripattern.evaluate_model_gate(bundle_dir).allowed
```

---

## 📊 Reproducible Benchmarks (`veripattern v0.9.0`, `seed=42`)

Reproduce every metric locally into [`benchmarks/results/latest_seed42.json`](benchmarks/results/latest_seed42.json):

```bash
veripattern benchmark
python scripts/run_reproducible_benchmarks.py --seed 42 --output benchmarks/results/latest_seed42.json
# Add --openml when online to include live OpenML-CC18 clean validation probes
```

| Suite / Benchmark | Observed Results (`veripattern v0.9.0`, `seed=42`) — Including Limitations & Misses |
|---|---|
| **210-Scenario Public Leakage Challenge Suite** | `14` families × `15` scenarios (`150` positive leaky, `60` clean/hard-benign): **TP=130, FN=20, FP=0, TN=60** · **Precision = `1.0`** · **Specificity = `1.0` (`95% CI [0.9398, 1.0]`)** · **FDR = `0.0`** · **Detectable Non-XOR Recall = `0.9630` (`95% CI [0.9162, 0.9841]`)** · Overall Recall = `0.8667` (`F1 = 0.9286`). **Published Known Miss Categories:** `xor_higher_order_interactions` (`0/15`), `nonlinear_target_leakage` (`10/15`, missed oscillating `sin(2u)>0` at `< 0.99` tree gate). Legitimate `+3.2 sigma` population shift (`15/15` specificity) reports `distribution_shift` without contamination `FAIL`. |
| **Real Clean Datasets (`audit`)** | **`0` false failures** across `breast_cancer` (`569x30`, `warn: target_leakage` on strong feature AUC `0.9755`), `wine` (`178x13`, clean), `diabetes` (`442x10`, clean), `digits` (`1797x64`, clean), plus live OpenML IDs `31` (`credit-g`, `1000` rows, `1505.9 ms`) & `37` (`pima`, `768` rows, `575.82 ms`). |
| **External L1–L8 Leakage Battery** | Caught **`12/12`** detectable literature leaks + **`1` transparent known miss** (`MISS_pure_bivariate_xor_interaction`, overall recall `0.9231`). |
| **Runtime Comparison (`breast_cancer 569x30`)** | Plain 5-fold `sklearn` CV: `125.81 ms` · **`veripattern.audit`**: `426.05 ms` · `analyze(discover=False)`: `379.10 ms` · `audit(pipe, ..., n_permutations=10)`: `2,693.35 ms`. |
| **Competitive Baselines (`UCI Wine`, 5-Fold CV)** | `LogisticRegression`: `0.9833` acc (`135.52 ms`) · `VeriPattern + LogReg`: `0.9833` acc / `0.9834` F1 (`6,537.04 ms`) · `RandomForest`: `0.9775` · `PyTorch MLP`: `0.9721` · `LightGBM`: `0.9606` · `XGBoost`: `0.9549` *(kept public honestly to show when lightweight Audit suffices vs full Validate discovery)*. |
| **Synthetic Walk-Forward Transfer (`Plant A→C`)** | Motif transfer lifted accuracy **`0.6957 → 0.9739`** (`+0.2783`, `p=0.025021`, `Brier 0.1917 → 0.0301`) vs noise ablation **`0.6696`** *(synthetic signal, wide CI `[+0.0572, +0.4993]`)* |
| **Streaming Scale & Null FDR** | `100,000` streaming rows: `< 3 MB` peak heap; `552` Pearson+Spearman null tests: `Precision=1.0`, `Recall=1.0`, `FDR=0.0`. |

---

## 💻 CLI, `pytest`, SARIF & Framework Integrations

```bash
# Fast standalone leakage audit (JSON, HTML, SARIF v2.1.0, Markdown Model Info Sheet)
veripattern audit data.csv --target y --test-data holdout.csv --permutation-test --sarif audit.sarif --info-sheet model_card.md --strict

# CI/CD Policy Gate (supports veripattern.toml thresholds/suppressions + SARIF output for GitHub Code Scanning)
veripattern gate data.csv --target y --test-data holdout.csv --format sarif --output veripattern.sarif

# Full nested validation + evidence bundle export & offline purged validation suite
veripattern analyze data.csv --target y --audit-only --html report.html
veripattern analyze data.csv --target y --timestamp ts --test-data holdout.csv --validation walk_forward --horizon 1 --evidence-dir ./veripattern-evidence
veripattern validate-suite data.csv --target y --timestamp ts --label-end-col label_end --horizon 1
veripattern evidence verify ./veripattern-evidence

# TrainGuard model-evidence integrity & deployment quality gate
veripattern model verify ./model-evidence
veripattern model gate ./model-evidence --config veripattern.toml
```

- **`veripattern.toml`:** Configure `[thresholds]` and audited `[suppressions]` (every suppressed check retains its rationale in `suppressed_checks`).
- **Pytest Plugin (`pytest11`):** Use the `veripattern_audit` fixture cleanly in unit tests or pass `--veripattern-fail-on-warn`.
- **Pre-Commit Hook:** Reference `veripattern-gate` via [`.pre-commit-hooks.yaml`](.pre-commit-hooks.yaml).
- **Text, Image & Deep Learning Hooks:** `audit_text_splits(...)`, `audit_image_splits(...)`, `PyTorchLightningLeakageCallback`, `HFTrainerLeakageCallback`, `log_audit_to_mlflow(...)`, `log_audit_to_wandb(...)`, and native Jupyter `_repr_html_()` rendering + Polars `.to_pandas()` conversion.

---

## 📁 Repository Structure

```text
VeriPattern/
├── .github/workflows/          # CI (Python 3.11-3.14, Ubuntu/Win/macOS, TS SDK, Postgres/S3), Benchmarks, CodeQL & OIDC PyPI
├── .pre-commit-hooks.yaml      # Ready-to-use `veripattern-gate` pre-commit hook
├── benchmarks/                 # manifest.json & archived reproducible JSON results
├── conda/meta.yaml             # Conda recipe synchronized with live PyPI SHA-256
├── docs/                       # Trust Center, Benchmarks, Audits, Case Studies, Paper & Migration Guide
├── sdk/typescript/             # @veripattern/sdk
└── src/
    ├── veripattern/
    │   ├── audit/              # Lean standalone audit engine (datasets, Pipelines, SARIF, text/image splits)
    │   ├── leakage/            # 12-check LeakageAuditor + L1-L8 taxonomy mapping
    │   ├── adapters/           # sklearn, categoricals, XGBoost, LightGBM, PyTorch, PL/HF callbacks, MLflow/W&B
    │   ├── firewall/           # ValidationFirewall, CI Gate & Model Info Sheet exporter
    │   ├── validation/         # Purged walk-forward placebos, cross-index transfer, BH/Holm/WRC, Ed25519 trust
    │   ├── registry/           # SQLite ExperimentRegistry with holdout_reuse_leakage tracking & replay
    │   ├── quality/, patterns/, inference/, profiling/   # data quality: F01 validation + F06 adapters, F02 registry, F03/F05/F15 discovery, regex & learner, F04 profiling
    │   ├── fingerprinting/, monitoring/, contract/       # F11 fingerprints, F07 drift, F12 contracts
    │   ├── ml/, llm/, repair/, nlrules/, reporting/      # F08, F09, F13, F14 and HTML/Markdown reports
    │   ├── diffing/, synthesis/, integrations/           # F17 dataset diff, F16 synthetic data, F18 scikit-learn step (unreleased)
    │   └── analyze.py, sdk/, discovery/, dna/, packs/, storage/, api/, cli/ (quality.py, quality_ext.py = F10), mcp/
    └── upi/                    # Backward-compatible deprecation shim
```

---

## 📚 Documentation Index

- **Data quality (F01–F20):** [Overview](docs/data-quality/index.md) · [Validation](docs/data-quality/validation.md) · [Patterns](docs/data-quality/patterns.md) · [Discovery & regex](docs/data-quality/discovery.md) · [Pattern learner](docs/data-quality/learner.md) · [Profiling](docs/data-quality/profiling.md) · [Adapters](docs/data-quality/adapters.md) · [Drift & fingerprints](docs/data-quality/drift.md) · [Dataset diff](docs/data-quality/diff.md) · [Contracts](docs/data-quality/contracts.md) · [Synthetic data](docs/data-quality/synthetic-data.md) · [scikit-learn](docs/data-quality/sklearn.md) · [GitHub Action](docs/data-quality/github-action.md) · [ML readiness](docs/data-quality/ml.md) · [LLM datasets](docs/data-quality/llm.md) · [Repair](docs/data-quality/repair.md) · [Natural-language rules](docs/data-quality/nl-rules.md) · [CLI](docs/data-quality/cli.md) · [Privacy](docs/data-quality/privacy.md) · [Limitations](docs/data-quality/limitations.md) · [Troubleshooting](docs/data-quality/troubleshooting.md) · [Examples](examples/data_quality/) · [Playground design (F20)](docs/development/PLAYGROUND_DESIGN.md)
- **Data-quality evidence:** [Independent review](docs/reviews/INDEPENDENT_REVIEW.md) · [Performance](docs/performance.md) · [Inference accuracy](docs/benchmarks/pattern-inference-accuracy.md) · [Feature matrix](docs/development/FEATURE_MATRIX.md) · [Decisions](docs/development/DECISIONS.md) · [Competitor research](docs/research/competitor-analysis.md)
- **Getting Started & Trust:** [Trust & Evidence Center](docs/TRUST_AND_EVIDENCE.md) · [Replication Programme](docs/REPLICATION_PROGRAMME.md) · [API Reference](docs/API_REFERENCE.md) · [Documentation Portal](https://parthivpandya.github.io/VeriPattern/) · [Migration Guide](docs/MIGRATION_GUIDE.md)
- **Benchmarks & Audits:** [Benchmarks](docs/BENCHMARKS.md) · [Competitive Report](docs/COMPETITIVE_BENCHMARK_REPORT.md) · [Feature Matrix](docs/FEATURE_SUPPORT_MATRIX.md) · [Architecture Gap Analysis](docs/ARCHITECTURE_GAP_ANALYSIS.md) · [Changelog](CHANGELOG.md)
- **Security & Governance:** [Security Policy](docs/SECURITY.md) · [Governance](docs/GOVERNANCE.md) · [Maintainers](docs/MAINTAINERS.md) · [License Policy](docs/LICENSE_POLICY.md)

## 📄 License

Distributed under the **Apache License 2.0** — see [LICENSE](LICENSE).
