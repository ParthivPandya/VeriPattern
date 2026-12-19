# Competitive Benchmark Report (`veripattern v0.9.0`)

**Generated From Artifact:** [`benchmarks/results/latest_seed42.json`](https://github.com/ParthivPandya/VeriPattern/blob/main/benchmarks/results/latest_seed42.json)  
**Environment:** `Python 3.14.3` · `Windows-11-10.0.26300-SP0` · `numpy 2.4.4` · `pandas 3.0.5` · `scipy 1.17.1` · `scikit-learn 1.8.0` · `seed=42`

> **Benchmark Scope Note:** In `latest_seed42.json`, `optional_benchmarks_installed` reports `tsfresh: false`, `openml: false`, `flaml: false`, and `autogluon: false`. No comparative superiority claims are made against uninstalled optional suites in this artifact.

---

## 1. Executive Honest Findings

1. **Fast Leakage & Pipeline Audit (`veripattern.audit`) vs Competitors & Plain CV:**
   - **Real Public Datasets (`0` False Failures):** Across `breast_cancer` (`569x30`), `wine` (`178x13`), `diabetes` (`442x10`), and `digits` (`1797x64`), `veripattern.audit` completed with `0` false failures (emitting an honest `warn` on `breast_cancer` due to single-feature AUC `0.9755`). Optional live OpenML probing (`--openml`) on OpenML ID `31` (`credit-g`, `1000` rows) and ID `37` (`pima diabetes`, `768` rows) likewise finished cleanly with zero false failures.
   - **Literature Leakage Catch Rate (`12/12` Detectable + `1` Published Miss):** Caught linear & non-linear threshold (`signal > 0.5`) proxies, zero-correlation symmetric quadratic proxies, 1-to-1 categorical codes, globally standardized matrices without passing a scaler object, pre-fitted sklearn Pipelines/selectors, full-data target encoding (both with and without the source category column), noisy near-duplicate splits, inferred `patient_id` overlap without `groups=`, `+3 sigma` deployment covariate shift, and stateful memorizing transformers via pre-fit optimism gap / label permutation.
   - **Published Miss (`known_hard_miss`):** Pure bivariate XOR interaction (`y = b1 ^ b2` with `0` marginal feature signal) was missed by marginal proxy diagnostics (`overall_recall_including_hard_misses = 0.9231`).
   - **Runtime Overhead (`breast_cancer 569x30`):** Plain 5-fold `sklearn` CV ran in **`125.81 ms`**, while `veripattern.audit` ran in **`426.05 ms`** (`3.39x`), `veripattern.analyze(..., discover=False)` ran in **`379.10 ms`**, and full `Pipeline` inspection + 10-permutation empirical backstop ran in **`2,693.35 ms`**.
   - **210-Scenario Leakage Challenge (`leakage_challenge_210`):** Across 150 leaky and 60 clean scenarios (`20,502.95 ms`), VeriPattern recorded **130 TP, 20 FN, 0 FP, 60 TN** (`Precision = 1.0`, `Specificity = 1.0`, `Recall = 0.8667`, `Detectable Non-XOR Recall = 0.9630`), with the 20 misses explicitly disclosed (`15/15` XOR higher-order interactions, `5/15` nonlinear target leakage).
2. **Where Exploratory Pattern Discovery Adds Value vs Where Standard Estimators Win:**
   - On synthetic walk-forward phase-shifted motifs (`Plant A → B → C`), adding `TemporalPatternDetector` lifted `LogisticRegression` accuracy from **`0.6957` → `0.9739`** (`+0.2783`, `95% CI [+0.0572, +0.4993]`, `p = 0.025021`).
   - On clean tabular datasets (`UCI Wine`, `UCI Breast Cancer`, `UCI Digits`), standard `LogisticRegression` (`0.9833` acc in `135.52 ms`, `90.77 KB`) matches or beats pattern-augmented runs (`0.9833` acc, `6,537.04 ms`), so VeriPattern defaults to `veripattern.audit` / opt-in discovery rather than promising accuracy boosts everywhere.

---

## 2. External L1–L8 Leakage Battery (`seed=42`)

| Case ID | Taxonomy | Scenario | Detected | Strict Fail | Notes |
|---|---|---|---|---|---|
| `L1_threshold_proxy` | `L1` | `failure = (signal > 0.5)` non-linear cutoff | **Yes** | Yes | Caught via single-feature ROC-AUC (`= 1.0`) |
| `L1_quadratic_zero_linear_corr` | `L1` | `(u^2 < 1.2)` symmetric proxy (`\|r\| ~ 0`) | **Yes** | Yes | Caught via CV depth-2 tree AUC |
| `L1_categorical_1to1_proxy` | `L1` | 1-to-1 string class code proxy | **Yes** | Yes | Caught via OOF categorical accuracy |
| `L3_prescaled_matrix_no_scaler_arg` | `L3` | Globally scaled matrix split without scaler arg | **Yes** | Warn | Pre-scaled mean/std signature heuristic |
| `L3_prefitted_sklearn_pipeline` | `L3` | Pre-fitted `StandardScaler` inside `Pipeline` | **Yes** | Yes | Recursive step inspection |
| `L4_prefitted_selector_pipeline` | `L4` | Pre-fitted `SelectKBest` inside `Pipeline` | **Yes** | Yes | Recursive selector state check |
| `L5_full_data_target_encoding` | `L5` | `groupby(dept)[y].transform("mean")` | **Yes** | Yes | Zero within-group std + label correlation |
| `L5_dropped_category_target_encoding` | `L5` | Target-encoded float after dropping `dept` | **Yes** | Yes | Empirical pooled target-rate match |
| `L6_near_duplicate_split_leak` | `L6` | Cross-split duplicates with `N(0, 1e-4)` noise | **Yes** | Warn | Standardized RMS distance `< 2.5e-2` |
| `L7_inferred_patient_id_overlap` | `L7` | Repeated `patient_id` with `groups=` omitted | **Yes** | Yes | Candidate ID inference + cross-split overlap |
| `L8_deployment_covariate_drift` | `L8` | `+3 sigma` shifted test/deployment features | **Yes** | Yes | Adversarial CV domain classifier |
| `L8_stateful_pipeline_permutation_backstop` | `L8` | Custom memorizing transformer fitted prior to CV | **Yes** | Warn+Perm | `perm_caught=true` (`prefit_optimism_gap`) |
| `MISS_pure_bivariate_xor_interaction` | `L1` | `b1 ^ b2` XOR with zero individual feature signal | **No** | No | **Honest published miss** (marginal features unbiased) |

---

## 3. Head-to-Head Model Baseline Comparison (`UCI Wine`, 5-Fold Stratified CV, `seed=42`)

| Model / Workflow | Mean Accuracy | Mean Macro-F1 | Total CV Time (ms) | Peak Traced Memory (KB) | Notes |
|---|---:|---:|---:|---:|---|
| `LogisticRegression` (Baseline) | **0.9833** | 0.9829 | **135.52** | **90.77** | Fastest lightweight baseline on linearly separable Wine |
| **`VeriPattern + LogisticRegression`** (Fold-Isolated Discovery) | **0.9833** | **0.9834** | 6,537.04 | 932.55 | Full fold-local discovery; best Macro-F1 (`+0.0005`), discovery overhead |
| `RandomForestClassifier` | 0.9775 | 0.9784 | 3,104.81 | 198.91 | Competitive tree ensemble baseline |
| `LightGBM` (`LGBMClassifier`) | 0.9606 | 0.9622 | 393.78 | 1,421.98 | Fast GBDT baseline |
| `XGBoost` (`XGBClassifier`) | 0.9549 | 0.9568 | 931.27 | 156.06 | Un-tuned depth-4 XGBoost baseline |
| `PyTorchTabularClassifier` (`MLP`) | 0.9721 | 0.9726 | 35,261.56 | 143,296.19 | Highest latency & PyTorch tensor overhead on CPU |
