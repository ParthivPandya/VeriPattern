# Orchestration architecture

VeriPattern is a verification-first orchestration layer: it automates the decisions an engineer would otherwise make by hand, and it stops and asks when the data cannot answer safely.

## Stages and status

| Stage | What VeriPattern decides | Status |
|---|---|---|
| Data understanding | Column kinds, target candidates, task, class balance, duplicates, open questions | Implemented (`veripattern profile`) |
| Problem selection | Classification or regression | Implemented. Clustering, anomaly detection, forecasting models, recommendation: not built |
| Pipeline construction | Imputation, encoding, scaling, missing indicators, candidate families | Implemented for tabular data. Text, image, date expansion: not built |
| Validation strategy | Stratified, grouped or time-ordered splits; groups plus time is rejected | Implemented |
| Verification | Leakage audit, baseline gate, untouched holdout with bootstrap interval | Implemented, including holdout robustness, calibration (binary) and conformal intervals (regression). Fairness, drift: `not_evaluated` |
| Model selection | Simplest candidate within one standard error of the best; small tuning search | Implemented |
| Delivery | Model, predict/serve scripts, model card, evidence card, reproducibility, checksums | Implemented (API-key auth, tested with FastAPI TestClient; no TLS or rate limiting) |

## Principles

1. **Automate only what can be inferred safely.** Undeclared date or entity-like columns produce questions (`NEEDS_INPUT`), not guesses.
2. **Reject before you ship.** A leakage failure gives `BLOCKED`; no baseline win on the holdout gives `NO_DEFENSIBLE_MODEL`.
3. **Evidence travels with the model.** Every package carries its report and evidence card; unevaluated checks are labelled, never implied.
4. **One validation policy.** `veripattern.automodel` and `trainguard.auto_train` both honour `groups` and `time` so neither falls back to shuffled folds on dependent data.

## Entry points

- CLI: `veripattern profile`, `veripattern automl`, plus the audit, gate and release commands in [CI quality gates](CI_QUALITY_GATES.md).
- Python: `veripattern.automodel`, `veripattern.profile_dataset`, `veripattern.audit`, `veripattern.trainguard`.

See [AutoML](AUTOML.md) for usage and limits, and the [roadmap](ROADMAP.md) for what is planned.
