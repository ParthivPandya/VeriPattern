# Public-Data & Reproducible Pilot Case Studies (`CASE_STUDIES.md`)

> **Transparency Statement:** All case studies below use **public datasets, standard-library codebases, or deterministic synthetic simulations** reproducible via commands in this repository. No unverified commercial pilot customers or proprietary numbers are claimed.

## When fixing the evaluation lowers the score

These are maintainer-run synthetic examples, not customer or production results.
The same five folds used for scoring are supplied to the auditor as explicit row
positions. The scores are means across the five validation folds (seed 42,
scikit-learn 1.8.0).

| Workflow | Misleading score | What the audit found | Correction | Corrected score |
|---|---:|---|---|---:|
| Predict for unseen customers | Accuracy **1.0000** | All five stratified row-wise folds shared customers with training, letting the model memorize their labels. | Keep the same logistic regression pipeline and use `GroupKFold` by customer. The fold finding is resolved. | **0.5775** |
| Forecast next-day demand | R² **0.9998** | All five chronological folds used tomorrow's `sensor_reading` before it arrived; each also included a training label ending at the validation boundary. | Rebuild `sensor_reading` from the last available measurement and purge training labels whose windows reach validation. The same contract now passes. | **0.0876** |

```bash
python examples/leakage_case_studies.py --output leakage-case-studies.json
```

The JSON includes the before/after scores, counts by fold, and the report diff.

---

## Case Study 1 — Chronological Sensor Motif Validation & Cross-Plant Transfer (`Plant A → B → C`)

- **Scenario:** Fault-signature time-series waveforms occur at unaligned offsets inside 48-sample windows where energy-matched cosinusoidal distractors appear in healthy windows (`examples/cross_project_workflow/`).
- **Failure Prevented:** Naive shuffled K-Fold or unaligned linear features fail (`baseline accuracy = 0.6957`). Feeding unvalidated random row-noise features slightly hurts generalization (`0.6696`, `inconclusive`).
- **VeriPattern Workflow:**
  1. Plant A discovers `time_series_motif` (`veripattern.temporal.v1`).
  2. Plant B performs independent block-permutation validation to promote to `VERIFIED` (`effect_size = 0.386`, `adj_p = 0.049505`).
  3. Plant C evaluates via fold-isolated **`walk_forward` CV** using `TemporalPatternDetector` inside folds only.
- **Measured Result:** Accuracy `0.6957 → 0.9739` (`+0.2783`, `95% CI [+0.0572, +0.4993]`, `p = 0.025021`, `PR-AUC: 0.8501 → 0.9942`, `Brier: 0.1917 → 0.0301`, verdict: `positive_transfer`).

---

## Case Study 2 — Signed Cross-Project Clinical Partition Reuse (`UCI Breast Cancer`)

- **Scenario:** Two separated workflows (`project_a_publisher` and `project_b_consumer`) inspect even/odd partitions of the public UCI Breast Cancer Wisconsin Diagnostic dataset without sharing raw patient tables or trained RandomForest binaries.
- **Security & Trust Verification:** Project B verifies an **Ed25519-signed `.vpack.json` bundle** against a pinned publisher key fingerprint (`TrustedKeyStore.register_publisher(...)`) and runs `DetectorCompatibilityReport` + `PatternApplicabilityReport`.
- **Measured Result:** `RandomForestClassifier` calibrated Brier score shifted `0.0417 → 0.0409`. Because improvement fell within the statistical equivalence band, VeriPattern honestly classified the transfer as **`neutral`** rather than exaggerating marginal fluctuation.

---

## Case Study 3 — Suppressing False Transfer in Clinical Regression (`UCI Diabetes`)

- **Scenario:** Automated pattern mining on `n=220` training patients extracts `23` candidate correlation and multivariate-regime patterns and tests whether adding them improves Ridge regression RMSE on clinical progression.
- **VeriPattern Workflow:** `evaluate_transfer_batch(..., correction_method="benjamini_hochberg", holdout_fraction=0.25)` adjusts all `23` candidate p-values simultaneously against fold baselines.
- **Measured Result:** **All `23/23` candidates rejected** after BH FDR and effect-size gating (`accepted_count = 0`, polynomial baseline `RMSE = 57.8634`), preventing post-hoc cherry-picking across multiple patterns.

---

## Case Study 4 — Genuine Multi-Repository External Software AST Reuse

- **Scenario:** Discover structural code anti-patterns/motifs in Python's standard library **`asyncio`** package, validate external replication on the independently authored standard library **`email`** package, and scan 15 modules in **`src/veripattern/`**.
- **VeriPattern Workflow:** `SoftwareASTDiscoveryAlgorithm` → external `ReplicationEvidence(independence_method="external_audit")` → `OccurrenceScanner` on target codebase.
- **Measured Result:** Achieved **`INDEPENDENCE_VERIFIED`** (`evidence_level = "external_replication"`) and identified **`2` structural AST occurrences** across `15` modules in `src/veripattern/` without manual rule writing.
