# VeriPattern Roadmap

- **Phase 1 — Core Pattern Infrastructure (Implemented):** Universal Pattern Envelope, Pattern DNA (8 signatures), SQLite WAL Registry, Pluggable Ingestion & Discovery Engine, Python SDK, Automated Tests.
- **Phase 2 — Scientific Validation & Security (Implemented):** Validation Engine (block bootstrap/permutation, BH FDR across full hypothesis family, causal claim gates), 10-Check `LeakageAuditor`, 4-Tier Cryptographic Replication Attestation, Contradiction & Composition Grammar, Transferability & Negative-Transfer Evaluation, Signed `.vpack.json` Pattern Packs.
- **Phase 3 — Lean Standalone Audit, Ecosystem Integrations & Cross-OS Distribution (`v0.6.x–v0.8.0` Implemented):**
  - Rebrand to **VeriPattern** (`veripattern`) with tested `upi` deprecation shim and `@veripattern/sdk` TypeScript client.
  - Standalone lean `veripattern.audit` package (`L1–L8` taxonomy, non-linear ROC-AUC/tree proxies, Target Encoding & adversarial drift checks, candidate inference, `sklearn.Pipeline` permutation backstop, SARIF v2.1.0, `veripattern.toml`, `pytest11` plugin, `.pre-commit-hooks.yaml`, text/image split audits, PL/HF callbacks), SQLite `ExperimentRegistry` holdout-reuse tracking, and opt-in fold-local discovery.
  - Cross-OS CI matrix (`ubuntu-latest`, `windows-latest`, `macos-latest`) + MkDocs Material documentation site.
- **Phase 4 — Evidence Correctness, Purged Nested Validation, Immutable Provenance & 210-Scenario Challenge (`v0.9.0` Implemented):**
  - `ScientificExecutionAttestation` (`NOT_REQUESTED`..`FAILED`), `purge_samples` / `embargo_samples` / `label_end_times` exposed on `analyze()`, `PanelTimeSeriesSplit`, `sort_timestamps`, `strict_task`, and `NO_COMPATIBLE_PATTERN`.
  - Structure-preserving label permutations (`unrestricted`, `within_group`, `cluster_shuffle`, `circular_shift`, `block_permutation`, `panel_block_permutation`, `n_permutations=19` default), separated `drift_assessment`, fail-closed ISO expiry suppressions, non-PIL `NOT_EVALUATED` image split handling.
  - Append-only immutable `ExperimentRegistry` (`leakage_status="NOT_EVALUATED"` default, `vp_experiment_events`, full code/git/lock provenance, `replay` vs `re_evaluate`), pinned-auditor bundle verification, `.github/actions/veripattern-gate/action.yml`, and the 210-scenario Leakage Challenge Suite.
- **v0.9.1 — Scientific & Release Correctness (Superseded by 0.10.0; the `v0.9.1` tag never produced a release):**
  - Standardized permutation-report schema semantics (`evidence_tier`, `is_confirmatory`, `contamination_suspected` vs `signal_beyond_null`, `profile="confirmatory"` with `n_permutations >= 199` and no adaptive early stopping, explicit flags on all-failed runs, aligned `docs/index.md`).
  - Validated panel and purged split invariants in `veripattern.audit` (`PanelTimeSeriesSplit` in `cv="auto"` for grouped time series, `grouped_walk_forward` group isolation + chronology, `purge_samples` / `embargo_samples` / `label_end_times`, `strict_timestamps`, `timestamp_manifest`).
  - Fixed README anchors/assertions, added automated TrainGuard README execution (`test_readme_examples.py`), synced `pyproject.toml`, `_version.py`, `sdk/typescript/package.json`, `benchmarks/manifest.json`, `conda/meta.yaml` (sdist `sha256` updates post-PyPI upload), `CHANGELOG.md`, `mkdocs.yml`, `README.md`, and aligned GitHub Actions `checkout@v7` / `setup-python@v7`.
- **v0.10.0 — Leakage Assurance Release (Published on GitHub & PyPI):**
  - Enforced training group/chronological validation boundaries and label-window checks, opt-in point-in-time feature contracts, IID pairwise proxy screening, payload-validated model gates, `audit-diff`, baseline-aware blocking, Parquet onboarding, real local MLflow integration tests, and verified Deepchecks overlap comparison.
  - Full CI matrix (`3.11–3.14`), cross-platform bare-wheel + `[all]` checks, live backend integration, release build, OIDC PyPI publish, and byte-for-byte `published-wheel-smoke` all passed (`https://pypi.org/project/veripattern/`).
  - *Next adoption milestone:* run the [replication programme](REPLICATION_PROGRAMME.md) with external contributors before claiming independent third-party evidence.
- **v0.10–v0.11 — TrainGuard & Deep-Learning Verification (Implemented on `main`, [RFC-0001](rfcs/0001-trainguard-training-lifecycle.md)):**
  - Common `TrainerAdapter` contract + `validate_trainer_adapter()`, pickle-free weight/tree SHA-256 artifact identity (`_safe_model_fingerprint`), `TrainingSession` (`prepare -> fit -> verify -> export`), `veripattern.train()`, Sklearn/XGBoost/LightGBM/CatBoost/PyTorch/Lightning/HF/Keras adapters & callbacks.
  - `TrainingMonitor` (loss divergence, overfitting, plateau/underfitting, NaN/Inf, exploding gradients, early-stopping advice), 10-check non-aggregated `ModelLearningVerifier`, `compute_calibration_report()`, `suggest_temperature_scale()`, `auto_train()`, `fine_tune_llm()`, and multi-paradigm validators.
- **v0.12 — Reproducibility, Model Evidence Registry & Multi-CI Quality Gates (Implemented in code; live cloud MLflow/W&B credentials require user env):**
  - Versioned Universal Evidence Schema (`evidence/schema.py`, `schemas/*.schema.json`), append-only SQLite `ModelEvidenceRegistry` (`registry/model_registry.py`) with gate-enforced staging/production promotion, `log_training_report_to_mlflow()` / `log_training_report_to_wandb()`, `veripattern model verify|gate` CLI, `[model_gate]` config, GitHub Actions (`action.yml`), GitLab CI (`templates/ci/gitlab-ci-veripattern.yml`), and Azure DevOps (`templates/ci/azure-pipelines-veripattern.yml`).
- **v0.13 — Independent Research & Scale (Harnesses & validators implemented; remote PRs/downloads external):**
  - Curated OpenML-CC18 / UCR-UEA benchmark programme runner (`benchmarks/research_programme.py`, explicit offline fallback provenance), bounded-memory `1M`/`10M`-row chunked streaming scale harness, `validate_challenge_submission()`, `validate_replication_submission()`, and templates under `benchmarks/external_challenges/` & `benchmarks/replications/`.
- **v1.0 Target — Stable Ecosystem (Technical readiness implemented; external human milestones open):**
  - Stable exported JSON Schemas (`schemas/`), `migrate_evidence_envelope()` + `check_schema_compatibility()`, `docs/COMPATIBILITY_POLICY.md`, `docs/EXTERNAL_REVIEW_PACKAGE.md`, and maintainer onboarding ladder (`docs/MAINTAINERS.md`).
  - *Externally gated before tagging `1.0.0`:* independent external scientific & security reviewer sign-off, onboarding additional active maintainers, external challenge/replication submissions, and PyPI Trusted Publishing.

## Data-quality layer (0.13.0 released as Beta; later work unreleased)

Released in 0.13.0 and implemented since, all locally tested and none verified beyond Windows / Python 3.14: pattern/rule validation, semantic pattern registry (39 built-ins), regex inference and discovery, profiling, dataset fingerprints and drift, data contracts (inferred vs approved), ML-readiness and LLM-dataset checks, repair suggestions, natural-language rules and the matching CLI. Unreleased since 0.13.0: pattern learner (F15), dataset diff (F17), synthetic data (F16), scikit-learn step (F18), a GitHub Action (F19, not run on a runner), a regex execution guard, a contract enforcement status and noise handling in inference. Status per feature: [FEATURE_MATRIX](development/FEATURE_MATRIX.md).

Planned, not shipped:

- **F20 browser-local playground**: blocked on a maintainer decision (Pyodide vs a JavaScript port vs a local server) and on D-04; see [PLAYGROUND_DESIGN](development/PLAYGROUND_DESIGN.md).
- **Bounded regex execution** (`re2` bindings as an extra, or a worker with a time budget) to replace the parse-tree filter before accepting contracts from untrusted sources (D-16).
- Research directions for the pattern learner: grammar induction, a minimum-description-length criterion for generalisation levels, probabilistic generalisation with calibrated confidence, a truly online update.
- Verifying the GitHub Action on a hosted runner, and publishing it as a separate action repository if wanted.
- Faster execution (vectorised paths for pandas/Arrow/Polars, incremental fingerprints, streaming beyond CSV).
- Lighter `import veripattern` (lazy audit/leakage imports behind a compatibility test, decision D-04).
- Real-world evaluation corpora and a head-to-head benchmark against Great Expectations, Pandera and Pydantic on equal workloads.
- A narrower hexadecimal class for UUID-like segments; handling of one extreme value inside the dominant structure.
- Pandera, Pydantic and Open Data Contract Standard interoperability; DuckDB, SQLAlchemy, Hugging Face and Spark adapters.
- Python 3.11-3.13 and Linux/macOS verification of the new layer in CI (a release blocker per the independent review), mypy/pyright on the new modules.

## Orchestration direction

Planned, not shipped: clustering and anomaly detection, forecasting-specific models, text and image inputs, Excel/database ingestion, combined group-and-time splits, multiclass calibration and classification uncertainty, fairness and drift checks. (Holdout robustness, binary calibration, regression conformal intervals and an API-key-protected prediction API are implemented.)
