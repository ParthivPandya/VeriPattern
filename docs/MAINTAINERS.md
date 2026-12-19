# Maintainers (`MAINTAINERS.md`)

## Current Maintainers

| Name | Role | GitHub Handle | Contact |
|---|---|---|---|
| **Parthiv Pandya** | Creator & Sole Current Maintainer | [@ParthivPandya](https://github.com/ParthivPandya) | `parthiv.pandya@yahoo.co.in` |

> **Governance & `v1.0` Multi-Maintainer Goal:** VeriPattern currently has **one active maintainer**. Before promoting from `0.x` Beta to `1.0.0`, the project aims to onboard at least two additional active maintainers, an external ML validation reviewer, and an external security reviewer (enforced alongside `.github/CODEOWNERS`). No external names are listed until confirmed.

---

## Maintainer Responsibilities

1. **Scientific & Validation Standards:** No PR may weaken Benjamini-Hochberg FDR gating, leakage audits, causal-claim protections, or independent replication tier separation without explicit RFC review (`docs/rfcs/`).
2. **Code & Security Hygiene:** Maintain `ruff check src tests` (0 errors), `bandit -r src -q` (0 findings), and full passing unit/regression/packaging CI before merging.
3. **Backward Compatibility:** Document any breaking envelope or API change in `CHANGELOG.md` and `docs/MIGRATION_GUIDE.md`.
4. **Security Vulnerability Triage:** Acknowledge private security reports cleanly without exposing secret material or public exploit PoCs before patched release tags are published.
5. **Reproducible Benchmarks:** Every release affecting discovery, validation, or transfer engines must re-run `veripattern benchmark` and `scripts/run_reproducible_benchmarks.py` with archived outputs under `benchmarks/results/`.

---

## Maintainer Onboarding Ladder (Path to Multi-Maintainer `v1.0`)

1. **Contributor:** Submit PRs passing `ruff`, `bandit`, `pytest`, and `mkdocs build --strict` (including challenge submissions or documentation improvements).
2. **Triage / Module Reviewer:** Consistent high-signal reviews on a scoped area (e.g. `audit/`, `trainguard/`, `evidence/`, `benchmarks/`, or docs/CI).
3. **Co-Maintainer:** Nominated via public issue/discussion after ≥3 substantive merged contributions and agreement to adhere to `docs/GOVERNANCE.md`, `docs/COMPATIBILITY_POLICY.md`, and `docs/SECURITY.md`. Added to `MAINTAINERS.md` and `.github/CODEOWNERS` only after explicit confirmation.
