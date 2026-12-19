# External Scientific & Security Review Package (`v1.0` Readiness)

> [!IMPORTANT]
> This dossier prepares VeriPattern for independent third-party review prior to tagging `v1.0.0`.
> **No external review has been completed yet.** All sign-off rows below remain explicitly `PENDING_EXTERNAL_REVIEW`.

## 1. Review Sign-Off Matrix

| Review Domain | Scope | Status | Reviewer / Organization | Date |
|---|---|---|---|---|
| Statistical & Leakage Methodology | `audit/runner.py`, `leakage/auditor.py`, `validation/`, `transfer/engine.py` | `PENDING_EXTERNAL_REVIEW` | *Unassigned* | — |
| Deep-Learning & TrainGuard Verification | `trainguard/`, calibration ECE/MCE, temperature scaling, overfitting alerts | `PENDING_EXTERNAL_REVIEW` | *Unassigned* | — |
| Cryptographic & Supply-Chain Security | `packs/manager.py`, `evidence/bundle.py`, `privacy/policy.py`, REST API auth, CI/OIDC | `PENDING_EXTERNAL_REVIEW` | *Unassigned* | — |
| Packaging & Multi-OS Reproducibility | `pyproject.toml`, bare/extra wheels, `conda/meta.yaml`, `Dockerfile`, lock hashes | `PENDING_EXTERNAL_REVIEW` | *Unassigned* | — |

## 2. Scientific Assumptions & Known Limitations

- **Univariate/Depth-4 proxy scope:** Pure high-order bivariate XOR interactions and symmetric zero-mean functions (e.g. `sin(2u) > 0`) are **not** always caught by fast single-feature scans; documented openly in the 210-scenario Challenge Suite.
- **Permutation resolution:** Screening (`n=19`) gives `p_min = 0.05`. Confirmatory evidence strictly requires `profile="confirmatory"`, `n_permutations >= 199`, and disabled adaptive early stopping.
- **4-state honesty:** Missing `test_data`, `groups`, `timestamps`, or Pillow image decoder produce `NOT_EVALUATED` rather than green `PASS`.
- **Distribution shift ≠ contamination:** `L8 adversarial_drift` separates population shift from training leakage risk.

## 3. Security Threat Model Summary

- **No pickle loading for artifact identity:** `_safe_model_fingerprint()` hashes metadata, tensor/array buffers, and JSON tree dumps without executing pickle bytecode.
- **Pure JSON Pattern Packs & Challenges:** `PatternHubCatalog` and `validate_challenge_submission()` reject executable code tokens (`exec`, `eval`, `subprocess`, `pickle`).
- **Cryptographic integrity vs. scientific truth:** Valid SHA-256 checksums and Ed25519 signatures verify bundle integrity and signer identity — never causal truth or absence of unmeasured confounding.
- **Static analysis & supply chain:** Automated `ruff`, `bandit -r src -q`, CodeQL, `pip-audit`, and CycloneDX SBOM workflows run in GitHub Actions.

## 4. Reviewer Checklist

1. Confirm add-one permutation p-value formula `(1 + k) / (n + 1)` and structure-preserving null generators (`within_group`, `cluster_shuffle`, `circular_shift`, `block_permutation`, `panel_block_permutation`).
2. Confirm `PanelTimeSeriesSplit` & `PurgedEmbargoedSplit` prevent future boundary leakage and overlapping label windows.
3. Confirm append-only immutability in `ExperimentRegistry` and promotion gating in `ModelEvidenceRegistry`.
4. Confirm Ed25519 signature verification rejects tampered bytes, mismatched keys, and unpinned self-signed auditors when `require_pinned_auditor=True`.
5. Review `docs/MAINTAINERS.md` and `docs/COMPATIBILITY_POLICY.md` for `v1.0` readiness.
