# VeriPattern Public Trust & Evidence Center (`TRUST_AND_EVIDENCE.md`)

> **Transparency Principle:** VeriPattern remains **Beta (`0.10.x`)** until external independent maintainers, third-party security reviewers, and external scientific reviewers verify claims outside this repository. Passing checks measure behavior on documented suites—never fabricated perfection. We separate maturity classifications explicitly: `Implemented`, `Unit/CI Tested`, `Benchmarked`, `Independently Reviewed`, and `Production Proven`.

---

## 1. Capability Evidence & Verification Status Matrix

| Capability | Evidence Required | Current Verification Label | Observed Scope & Honest Limitations |
|---|---|---|---|
| **210-Scenario Public Leakage Challenge & L1–L8 Auditor** | 4-state status semantics, single-feature AUC + CV depth-4 tree checks, governed fail-closed suppressions, drift separation | **Unit + 210-Scenario Challenge Benchmarked** | **210 scenarios:** TP=130, FN=20, FP=0, TN=60 (`Precision=1.0`, `Specificity=1.0`, `FDR=0.0`, `Detectable Non-XOR Recall=0.9630`, `F1=0.9286`). `0` false fails on `breast_cancer`, `wine`, `diabetes`, `digits`, OpenML `31`/`37`. **Published Misses:** pure XOR (`0/15`) and oscillating `sin(2u)>0` at `< 0.99` gate (`5/15` nonlinear). |
| **Scikit-Learn Pipeline Audit & Structure-Preserving Permutations** | `n_permutations >= 19` (`p_min=0.05`), `within_group`/`cluster_shuffle`/`circular_shift`/`block_permutation`/`panel_block_permutation`, zero chance fallback | **Unit + Benchmark Tested** | Emits warning if `n_permutations < 19`; failed permutation fits are omitted and flagged separately cleanly without fake chance substitution. |
| **Scientific Execution Attestation & Purged Panel Validation** | `ScientificExecutionAttestation` (`NOT_REQUESTED`..`FAILED`), `purge_samples`/`embargo_samples`/`label_end_times` in `analyze()`, `PanelTimeSeriesSplit`, `NO_COMPATIBLE_PATTERN` | **Unit Tested** | Never sets `fold_local_discovery_enforced=True` unless nested discovery actually completed on all outer folds. |
| **Append-Only Immutable `ExperimentRegistry` & Replay Contracts** | `leakage_status="NOT_EVALUATED"` default, full manifest (`git_commit`, `source_tree_hash`, `dependency_lock_hash`, `split_manifest`), `INSERT`-only immutability, `replay` vs `re_evaluate` | **Unit Tested** | Rejects duplicate ID overwrites; `replay(..., strict_data_match=True)` blocks silent mismatched-data reruns. |
| **Non-Tabular Splits (`audit_text_splits`, `audit_image_splits`) & DL Callbacks** | Exact + shingled Jaccard, 64-bit `dHash`, `NOT_EVALUATED` when PIL missing on image paths, inspected vs uninspected counts, Lightning / HF callbacks | **Unit Tested** | Never hashes compressed JPEG/PNG bytes when Pillow is unavailable; marks perceptual check `NOT_EVALUATED` instead. |
| **CI Integrations (`SARIF v2.1.0`, `.github/actions/veripattern-gate`, `veripattern.toml`, `pytest`)** | Fail-closed ISO expiry validation (`owner`, `issue_ref`, `approved_by`), distinct `SUPPRESSED` state, SARIF 2.1.0, `pytest11` | **Unit + CLI Tested** | Suppressions downgrade failures cleanly to governed audited warnings (never silent green `PASS`) and fail closed on invalid/expired dates. |
| **Fold-Local Nested Discovery, Horizon Alignment & 4-Role Separation** | Pattern discovery, encoding & imputation inside outer training folds; panel group horizon alignment; untouched `test_data` evaluation | **Unit Tested** | Regression-verified with future-only holdout patterns; opt-out available via `discover=False` / `--audit-only`. |
| **External Auditor Trust Root & Portable Evidence Bundles** | Key role separation (`register_auditor`), expiry/revocation, SHA-256 + Ed25519 verification (`veripattern evidence verify`) | **Unit + CLI Tested** | Signatures prove file integrity and key control, NOT independent third-party human reproduction. |
| **Transferability & Baseline Comparison** | Paired baseline vs assisted CIs, neutral/inconclusive reporting | **Unit + Multi-Dataset Benchmarked** | Shows neutral uplift on clean tabular Wine/Breast Cancer/Digits; real gain isolated on phase-shifted synthetic temporal motifs (`Plant A→C`). |
| **Security Posture** | Ruff, Bandit (`0` issues), CodeQL, `pip-audit`, CycloneDX SBOM, non-root Dockerfile | **Automated CI Scanned** | External third-party penetration test / security audit **Not Yet Completed** (`v1.0` gate). |
| **Governance & Independent Maintainers** | Multiple independent maintainers & external scientific signoff | **Not Implemented (`v1.0` Milestone)** | Single maintainer; see [MAINTAINERS.md](MAINTAINERS.md). |

---

## Honest by design

| Claim | How it is enforced | Test |
|---|---|---|
| Missing evidence is reported as `NOT_EVALUATED`, never as a pass | Checks without their inputs return `not_evaluated`; a clean audit is `INSUFFICIENT_EVIDENCE`, not a certificate; evidence cards mark unrun checks `not_evaluated` | `tests/test_audit_v08.py`, `tests/test_trainguard.py::test_universal_train_api_regression_and_not_evaluated_honesty`, `tests/test_automodel.py` |
| Distribution shift is reported separately from contamination leakage | Adversarial validation labels covariate shift `finding_class="distribution_shift"` (a warning); it is not counted as train-into-test leakage | `tests/test_audit_v08.py` (covariate shift +3.5 sigma case), challenge suite |
| Known detection misses are published beside the benchmarks | The 20 misses (XOR and nonlinear leakage) are listed in [Benchmarks](BENCHMARKS.md); the 130 TP / 20 FN / 0 FP / 60 TN baseline comes from the full challenge run; CI exercises only a smaller suite and does not pin those counts | `tests/test_v09_audit_hardening.py` |

Limits: these are synthetic benchmarks run by the maintainers, not independent evidence. A text or image overlap PASS does not prove the absence of contamination.
## 2. Explicit Anti-Hype Guarantees

1. **VeriPattern does NOT guarantee higher model accuracy.** Its primary value is catching target proxies, target encoding, entity overlap, pre-fitted pipelines, holdout reuse, and negative transfer early.
2. **Every published miss is preserved honestly.** Single-feature & target-encoding checks cannot catch purely high-order multi-feature XOR interaction leakage with zero marginal signal unless models/permutations expose it (`run_permutation_test=True`).
3. **Never confuse `not_evaluated` with `pass`.** Whenever split/group/timestamp inputs are omitted, `LeakageAuditor` reports `overall_assessment="INSUFFICIENT_EVIDENCE"` and emits concrete inference suggestions where possible.
