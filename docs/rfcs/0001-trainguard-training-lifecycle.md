# RFC-0001: VeriPattern TrainGuard — Auditable Training Lifecycle & Model Verification Gate

- **Author:** VeriPattern Maintainers
- **Status:** Accepted
- **Target Version:** `veripattern >= 0.10.0` (built on `v0.9.0` evidence & registry foundations)

## Summary

VeriPattern TrainGuard adds a framework-independent training-quality, monitoring, verification, and deployment-gating layer (`veripattern.trainguard`) on top of VeriPattern's `v0.9.0` leakage audit, purged/panel CV, falsification, immutable `ExperimentRegistry`, and signed evidence bundle infrastructure. Rather than reimplementing gradient descent, GPU kernels, or neural architectures, TrainGuard wraps existing ML/DL/LLM frameworks through native adapters and callbacks, runs pre-training, post-training, and deployment gates, evaluates 10 independent model verification checks (never collapsed into one score), and exports verifiable `model-evidence/` bundles.

## Motivation & Prior Art

Through `v0.9.0`, VeriPattern excels at:
- Dataset and `sklearn.Pipeline` leakage auditing (`veripattern.audit`, `L1–L8` taxonomy, structure-preserving permutations).
- Nested fold-local pattern discovery and transferability (`veripattern.analyze`, `PatternEngine`).
- Append-only provenance and bundle integrity (`ExperimentRegistry`, `export_evidence_bundle`, `ValidationFirewall`).

However, `v0.9.0` lacked a unified training lifecycle API (`TrainingSession` / `veripattern.train()`), runtime training telemetry, model-level calibration/robustness/counterexample verification across arbitrary frameworks, model-specific evidence files, optional AutoML/LLM fine-tuning adapters, and `veripattern model verify` / `veripattern model gate` CLI policies.

## Detailed Design & Backward Compatibility

### 1. Universal Training Interface (`veripattern.trainguard.session`)
- `TrainingSession(task=..., target=..., validation=..., policy="strict")` manages `prepare(...) -> fit(model) -> evaluate(...) -> export_evidence(...)`.
- `veripattern.train(model, data, ...)` provides a one-call entrypoint that runs the full pre-training gate, framework fit, post-training verification, and optional evidence export.
- `prepare()` delegates pre-training checks to `LeakageAuditor` and `ValidationFirewall` and records canonical dataset/split fingerprints in `ExperimentRegistry`.

### 2. Framework-Native Adapters & Packaging (`veripattern.trainguard.adapters`, `pyproject.toml`)
- `TrainerAdapter` protocol supports Scikit-learn (`BaseEstimator`/`Pipeline`), XGBoost, LightGBM, CatBoost, PyTorch (`nn.Module` and `PyTorchTabularEstimator`), PyTorch Lightning, Hugging Face Transformers, and TensorFlow/Keras.
- Core `veripattern` dependencies and `[all]` stay compatible across Python `3.11–3.14` and Linux/Windows/macOS CI; new heavy integrations (`lightning`, `transformers`, `llm`, `tensorflow`, `catboost`, `optuna`, `mlflow`, `wandb`, `tracking`) are exposed as dedicated optional extras.

### 3. Training Intelligence & Monitoring (`veripattern.trainguard.monitoring`)
- `TrainingMonitor` captures epoch/iteration loss and validation curves, train-vs-val generalization gap, overfitting/underfitting/NaN divergence alerts, gradient norms (when accessible), wall-clock time, peak memory, and early-stopping recommendations.

### 4. Ten-Check Model Learning Verification Engine (`veripattern.trainguard.verifier`)
- Evaluates 10 distinct checks independently (`PASS | WARN | FAIL | NOT_EVALUATED`), never merged into a single synthetic score:
  1. Unseen-data verification
  2. Baseline comparison (vs dummy/placebo)
  3. Overfit / memorization check
  4. Perturbation robustness
  5. Calibration (ECE, MCE, Brier, reliability bins)
  6. Distribution shift
  7. Independent replication
  8. Transfer verification
  9. Model-level counterexample slicing
  10. Reproducibility & provenance check

### 5. Extended Model Evidence Bundle & Registry (`veripattern.evidence.bundle`)
- Extends `ExperimentRecord` and `evidence/bundle.py` with `export_model_evidence_bundle()` (`model-card.json`, `model-artifact-manifest.json`, `training-config.json`, `dataset-fingerprint.json`, `training-history.json`, `hyperparameters.json`, `evaluation-metrics.json`, `calibration-report.json`, `robustness-report.json`, `leakage-report.json`, `transfer-report.json`, `experiment-lineage.json`, `software-environment.json`, `provenance.json`, `checksums.sha256`, `signatures/`).
- `verify_evidence_bundle()` auto-detects `bundle_type="model_training"` while remaining 100% backward compatible with `pattern_analysis` bundles.
- Ephemeral model weights (`model_artifact_ref`) remain strictly isolated from verified `PatternDefinition` knowledge.

### 6. Quality Gates, AutoML & Multi-Paradigm Support
- **CLI & Policy Gate:** `veripattern model verify <dir>` and `veripattern model gate <dir>` enforce `[model_gate]` rules from `veripattern.toml`, integrated with `.github/actions/veripattern-gate/action.yml`.
- **AutoML Orchestration (`trainguard.automl`):** `auto_train()` wraps Optuna or leakage-safe CV search across installed model families with `deflated_performance_probability` multiple-testing accounting.
- **LLM Fine-Tuning (`trainguard.llm`):** `audit_llm_dataset()` and `fine_tune_llm()` integrate Hugging Face Transformers / PEFT / LoRA / TRL with prompt-completion leakage checks, base-model/tokenizer revision provenance, and trainable parameter accounting.
- **All AI Paradigms (`trainguard.paradigms`):** Dedicated validators for unsupervised clustering, semi-supervised split isolation, self-supervised corpus integrity, reinforcement learning, continual learning, and RAG retrieval validation (explicitly distinguished from model training).

## Verification Plan

- Unit and integration tests covering:
  - `TrainingSession` lifecycle & `veripattern.train()` on Sklearn, XGBoost, LightGBM, CatBoost, and PyTorch models.
  - Pre-training leakage blocking under `policy="strict"`.
  - All 10 `ModelLearningVerifier` checks (including honest `NOT_EVALUATED` states and tamper detection).
  - Model evidence bundle export, checksum/Ed25519 signature verification, and `veripattern model verify` / `veripattern model gate` CLI exit codes.
  - `auto_train()`, `audit_llm_dataset()`, `fine_tune_llm()` (with duck-typed/mocked trainer support when optional `peft`/`trl`/`optuna` are absent), and paradigm verifiers.
  - `pyproject.toml` extras parity and Ruff/Bandit/MkDocs strict checks.
