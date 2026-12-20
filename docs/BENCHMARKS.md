# VeriPattern Reproducible Benchmarks (`BENCHMARKS.md`)

Run the CLI quick suite or the full competitive + external + ablation suite anytime:

```bash
veripattern benchmark
python scripts/run_reproducible_benchmarks.py --seed 42 --output benchmarks/results/latest_seed42.json
# Add --openml when online to probe live OpenML-CC18 datasets
```

Dataset provenance, licenses, and split definitions live in [`benchmarks/manifest.json`](https://github.com/ParthivPandya/VeriPattern/blob/main/benchmarks/manifest.json), with archived JSON outputs in [`benchmarks/results/latest_seed42.json`](https://github.com/ParthivPandya/VeriPattern/blob/main/benchmarks/results/latest_seed42.json). Full comparative methodology and tables are in [COMPETITIVE_BENCHMARK_REPORT.md](COMPETITIVE_BENCHMARK_REPORT.md) and [BENCHMARK_METHODOLOGY.md](BENCHMARK_METHODOLOGY.md).

The standard challenge and synthetic scale harness are maintainer-run checks.
The scale harness does not measure end-to-end leakage auditing. The OpenML
research harness runs up to two live OpenML datasets; its UCR-style cases use
synthetic proxies even when networking is enabled. For end-to-end evidence on
new data, use the [independent replication runner](REPLICATION_PROGRAMME.md) and
report false alarms, misses, and inconclusive results separately.

## Observed Baseline Results (measured with `veripattern v0.9.0`; the 0.10.0 challenge baseline is unchanged at 130 TP / 20 FN / 0 FP / 60 TN, `seed=42`, `Python 3.14.3`)

0. **210-Scenario Public Leakage Challenge Suite (`leakage_challenge_210`, `run_leakage_challenge_suite`):**
   - **Confusion Matrix (`150` positive leaky, `60` clean/hard-benign across `14` families × `15` scenarios):** **TP = `130`, FN = `20`, FP = `0`, TN = `60`** (`20,502.95 ms`).
   - **Summary Rates & 95% Wilson CIs:** **Precision = `1.0`**, **Specificity = `1.0` (`[0.9398, 1.0]`)**, **FDR = `0.0`**, **Detectable Non-XOR Recall = `0.9630` (`[0.9162, 0.9841]`)**, **Overall Recall = `0.8667` (`[0.8030, 0.9120]`)**, **F1 = `0.9286`**.
   - **Transparent Miss Categories:** `xor_higher_order_interactions` (`0/15`), `nonlinear_target_leakage` (`10/15`, missed oscillating `sin(2u)>0` at `< 0.99` tree gate). Clean/hard-benign specificity is `15/15` (`1.0`) across `clean_iid_tabular`, `legitimate_high_correlation`, `legitimate_population_shift` (`+3.2 sigma`), and `clean_grouped_temporal`.
1. **External & Literature Leakage Suite (`external_leakage_benchmark`, `run_external_leakage_benchmark`):**
   - **Clean Public Datasets (`0` false failures):**
     - `breast_cancer` (`569x30`): `has_failures=false` (emits honest `warn` on `target_leakage` for high clinical feature AUC `0.9755`).
     - `wine` (`178x13`), `diabetes` (`442x10`), `digits` (`1797x64`): `has_failures=false`, `warnings=[]`.
     - Live OpenML (`--openml`): OpenML ID `31` (`credit-g`, `1000` rows, `has_failures=false`, `warn: train_test_overlap`, `1505.9 ms`) & ID `37` (`pima diabetes`, `768` rows, `has_failures=false`, `warnings=[]`, `575.82 ms`).
   - **Literature Leakage Cases Caught (`12/12` detectable + `1` transparent known miss, `0.9231` overall recall):**
     - Caught `L1_threshold_proxy` (`signal > 0.5`), `L1_quadratic_zero_linear_corr`, `L1_categorical_1to1_proxy`, `L3_prescaled_matrix_no_scaler_arg`, `L3_prefitted_sklearn_pipeline`, `L4_prefitted_selector_pipeline`, `L5_full_data_target_encoding`, `L5_dropped_category_target_encoding`, `L6_near_duplicate_split_leak`, `L7_inferred_patient_id_overlap`, `L8_deployment_covariate_drift`, and `L8_stateful_pipeline_permutation_backstop` (`perm_caught=true`).
     - **Published Miss (`known_hard_miss`):** `MISS_pure_bivariate_xor_interaction` (2-feature XOR target with zero individual feature signal; outside single-feature heuristic scope).
   - **Latency vs Plain Scikit-Learn CV (`breast_cancer 569x30`):**
     - `plain_sklearn_cv`: `125.81 ms`
     - `veripattern_fast_audit`: **`426.05 ms`**
     - `veripattern_analyze_audit_only` (`discover=False`): **`379.10 ms`**
     - `veripattern_pipeline_plus_10_perms`: `2,693.35 ms`
2. **Original `LeakageAuditor` Calibration (`leakage_auditor_benchmark`):**
   - `14` scenarios: **`TPR = 1.0` (`10/10`), `FPR = 0.0` (`0/4`), `Precision = 1.0`, `Recall = 1.0`** (`1,426.18 KB` peak traced heap).
3. **Industrial Time Series (`industrial_time_series`, Synthetic Deterministic):**
   - Discovered `4` patterns (`motif_found: true`), independently replicated via moving-block/block-permutation validation (`verification_state: "verified"`, `eval_effect_size: 0.386`, `eval_adjusted_p_value: 0.049505`).
   - Walk-forward transfer (`Plant A → Plant C`): accuracy `0.6957 → 0.9739` (`+0.2783`, `95% CI: [+0.0572, +0.4993]`, Nadeau–Bengio `p = 0.025021`, `positive_transfer`, `PR-AUC: 0.8501 → 0.9942`, `Brier: 0.1917 → 0.0301`) vs noise ablation `0.6696`.
4. **Competitive Head-to-Head Model Baselines (`UCI Wine`, 5-Fold Stratified CV):**
   - `LogisticRegression`: `0.9833` acc / `0.9829` F1 (`157.30 ms`, `91.22 KB`)
   - `VeriPattern + LogisticRegression`: `0.9833` acc / `0.9834` F1 (`10,917.99 ms`, `931.13 KB`)
   - `RandomForestClassifier`: `0.9775` acc / `0.9784` F1 (`6,553.39 ms`, `180.48 KB`)
   - `PyTorchTabularClassifier`: `0.9721` acc / `0.9726` F1 (`48,318.88 ms`, `143,296.82 KB`)
   - `LightGBM`: `0.9606` acc / `0.9622` F1 (`627.65 ms`, `1,422.50 KB`)
   - `XGBoost`: `0.9549` acc / `0.9568` F1 (`1,431.48 ms`, `155.98 KB`)
5. **Real Multi-Dataset, Null-Noise FDR & Scale:**
   - **External Cross-Repo AST Reuse (`asyncio → email → src/veripattern/`):** `INDEPENDENCE_VERIFIED`, `3` occurrences across `15` modules.
   - **UCI Breast Cancer (`RandomForestClassifier`):** `Brier: 0.0417 → 0.0409` (`neutral`); **UCI Digits:** `PR-AUC: 0.9993 → 0.9996` (`neutral`); **UCI Diabetes Batch-FDR:** `23` tested, `0` false promotions (`poly_rmse: 57.8634`).
   - **Null-Noise FDR & SQLite WAL:** `552` Pearson+Spearman tests: `Precision = 1.0`, `Recall = 1.0`, `FDR = 0.0`, Peak Memory `1,397.63 KB`; `25,000` inserts in `600.65 ms`, `4` concurrent reads in `10.627 ms`.
   - **Streaming Chunked Ingestion (`chunk_size = 10,000`):** `10,000` rows in `1,278.27 ms` (`7,823.0 rows/s`, `1,720.27 KB`); `100,000` rows in `14,646.66 ms` (`6,827.5 rows/s`, `2,116.11 KB` peak heap).

## Comparing exact sample overlap

On the public scikit-learn Wine split (seed 42, Python 3.12,
scikit-learn 1.5.2), VeriPattern 0.10.0, a plain pandas intersection of feature
rows, and Deepchecks 0.19.1 (`TrainTestSamplesMix`, zero-duplicate threshold)
all flagged the holdout with 30 planted duplicate samples and accepted the
unmodified holdout: **one true positive and one true negative per method,
with no misses or false alarms on these two fixtures**.

Run `python scripts/compare_leakage_audits.py` on an installed checkout to
compare VeriPattern and the plain assertion. To reproduce all three methods,
use a fresh Python 3.12 environment (the older Deepchecks release needs
legacy dependencies):

```bash
python -m pip install . "deepchecks==0.19.1" "numpy==1.26.4" "pandas==2.2.3" "scikit-learn==1.5.2" "ipython<9" "plotly<6" "setuptools<81"
python scripts/compare_leakage_audits.py --deepchecks --output comparison.json
```

The JSON preserves per-case outcomes, tool versions, and elapsed times.
The plain assertion is sufficient if exact overlap is the only check you need.
The [fold case studies](CASE_STUDIES.md#when-fixing-the-evaluation-lowers-the-score)
show where the contract adds value: verifying entity separation, feature arrival,
and label timing in the actual evaluation. Those checks are not part of this
overlap comparison. Single-run timings include different amounts of surrounding
work and are not suitable for ranking performance. This is a maintainer-run
smoke comparison, not independent evidence of superiority.

## Rare-event and scaling run (`scripts/benchmark_scaling.py`)

Maintainer-run, synthetic data, `profile="fast"`, `LogisticRegression`, Python 3.14.3, scikit-learn 1.8.0, veripattern 0.10.0, Windows 11, single job. Peak memory is the Python-allocator peak (`tracemalloc`), not process RSS. Reproduce with `python scripts/benchmark_scaling.py --sizes 10000 100000 1000000`.

| Scenario | Result |
|---|---|
| 1% positive rate, 20,000 rows, a near-copy of the label added as a feature (5 seeds) | flagged 5/5 |
| Same data without the planted feature (5 seeds) | 0/5 false alarms; assessment is `INSUFFICIENT_EVIDENCE`, not a clean certificate |

| Rows (clean, 30% positives) | Seconds | Peak MB |
|---|---|---|
| 10,000 | 5.2 | 4.2 |
| 100,000 | 11.9 | 39.3 |
| 1,000,000 | 81.5 | 390.9 |

Limits: one synthetic generator, one estimator, five seeds, one machine. This does not cover the known XOR and nonlinear misses, panel data, text or images, and it is not independent evidence. The 10M-row claim has not been measured.
