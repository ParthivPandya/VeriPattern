# API Reference (`VeriPattern v0.10.0`)

## 1. Fast Leakage & Pipeline Audit API (Primary Entry Point)

To audit the splits actually used by training, pass
`fold_contract=FoldContract(folds=[AuditFold(name="first", train=[0, 1], validation=[3, 4])])`
with `AuditFold` and `FoldContract` imported from `veripattern.audit.checks`.
Supply named `timestamp` and/or `groups` columns so the auditor can verify the
relevant boundaries. Fold positions refer to the original input order.
For available-at joins, set `feature_available_at` on the contract to map
feature names to their actual arrival columns. `label_end_column` names when
each label becomes known. Findings report affected folds and counts; a late
feature includes its evaluated-row denominator and a suggested fix.
See [CI quality gates](CI_QUALITY_GATES.md) for the corresponding CLI options.

### Compare candidate data and model releases

The checkout's `veripattern.release_checks` module exposes
`compare_dataset_snapshots(baseline, current, max_missing_increase=0.05)` and
`compare_holdout_predictions(holdout, target=..., baseline=..., candidate=...,
metric=..., segment_by=...)`. Both return typed reports that export with
`model_dump_json()`. Model comparisons require both predictions and the
observed label on every row. `improvement` is positive when the candidate
performs better, including for MAE where lower scores are better.
See [release checks](CI_QUALITY_GATES.md#validate-a-data-or-model-release)
for policy and CLI examples.

### Evaluate pattern reuse from the CLI

Discover candidate patterns on the source dataset and use a separate labeled
dataset to test whether a registered pattern helps. The new transfer command
does not promote or modify a pattern's verification status.

```bash
veripattern discover source.csv --db patterns.db
veripattern pattern-transfer PATTERN_ID target.csv --db patterns.db --target label --task classification --out transfer.json
```

Replace `PATTERN_ID` with one emitted by discovery. Supply `--groups`
for repeated entities or `--timestamp` for chronological evaluation; the
CLI does not combine them. Use `PatternEngine.evaluate_transfer(...)` for
custom split and purge settings. The report compares baseline and
pattern-assisted scores and reports effect size and uncertainty. A transfer
verdict is evidence for that target dataset, not automatic promotion or
independent validation. An inconclusive or negative result is still a valid
report. For cross-project pack exchange, see the
[publisher/consumer demo](https://github.com/ParthivPandya/VeriPattern/tree/main/examples/cross_project_workflow).
```python
import veripattern

# 1) Audit a dataset / DataFrame / Polars DataFrame / CSV / Parquet file
report = veripattern.audit(
    df_train,
    target="label",
    test_data=df_test,             # optional holdout split (enables overlap, TE & adversarial checks)
    timestamp="ts",                # optional (candidates inferred automatically if omitted)
    groups="patient_id",           # optional (candidates & overlap inferred automatically if omitted)
    non_temporal=False,            # set True for static snapshots
    independent_entities=False,    # set True for independent rows without entity IDs
    config="veripattern.toml",     # optional thresholds & audited check suppressions
    registry=exp_registry,         # optional ExperimentRegistry to track repeated holdout reuse
    output_sarif="audit.sarif",    # optional SARIF v2.1.0 output
)

# 2) Audit a real scikit-learn Pipeline + empirical label-permutation sanity check
pipe_report = veripattern.audit(
    pipeline,
    X,
    y,
    cv=5,                          # int, sklearn splitter, or "walk_forward" / "purged_walk_forward" / "panel_walk_forward" / "grouped_walk_forward" / "group"
    profile="permutation",         # "fast" | "standard" | "permutation" | "confirmatory" | "strict"
    n_permutations=19,             # >= 19 gives p_min <= 0.05; profile="confirmatory" runs >= 199 with no early stopping
    purge_samples=0,               # optional explicit purge gap rows for purged/panel CV
    embargo_samples=0,             # optional embargo rows after test boundaries
    label_end_times=None,          # optional label end-time column/series for overlapping-label purging
    sort_timestamps=False,         # preserve original row IDs and sort chronologically if True
    strict_timestamps=False,       # reject unsorted timestamps unless sort_timestamps=True
    n_jobs=-1,
    non_temporal=True,
    independent_entities=True,
)
```

- **Point-in-time contracts:** `audit(joined_train, target="label", timestamp="predict_at", groups="account_id", label_end_times="label_end", test_data=joined_holdout, feature_available_at={"balance": "balance_posted_at"})`. Run on the joined feature table. Use the actual availability time after ingestion and processing, not just the source event time. Late feature values and overlapping training label windows are failures; missing metadata is incomplete evidence. The checker does not run or reconstruct the join.
- **Interaction screening:** `audit(frame, target="label", interaction_features=["a", "b"], non_temporal=True, independent_entities=True)`. Opt-in for 2–8 finite numeric features and binary IID data with at least 20 examples per class; model fitting uses at most 4,000 stratified rows. It warns for CV balanced accuracy ≥0.95 and gain ≥0.15 over the better single feature; it does not prove leakage. Grouped and temporal data are not evaluated by this heuristic.
- **Parquet:** Install `veripattern[parquet]` (or `[cli,parquet]` for the CLI).

- **Non-tabular splits & framework callbacks:**
  - `veripattern.audit_text_splits(train_texts, test_texts, train_groups=..., test_groups=...)`
  - `veripattern.audit_image_splits(train_images, test_images, train_groups=..., test_groups=...)`
  - `veripattern.adapters.PyTorchLightningLeakageCallback` (`on_fit_start`) & `veripattern.adapters.HFTrainerLeakageCallback` (`on_train_begin`)
  - `veripattern.adapters.log_audit_to_mlflow(report, client)` & `veripattern.adapters.log_audit_to_wandb(report, run)`
  - Jupyter `_repr_html_()` supported on `AuditSuiteReport`, `LeakageAuditReport`, `AnalysisReport`, `FirewallDecision`, and `RobustnessVerdictReport`.

## 2. High-Level Nested Validation & Holdout API (`veripattern.analyze`)
```python
report = veripattern.analyze(
    data=df,
    target="label",
    task="classification",         # "auto" | "classification" | "regression"
    timestamp="timestamp",
    validation="purged_walk_forward", # "auto" | "stratified" | "kfold" | "group" | "walk_forward" | "purged_walk_forward" | "sliding_walk_forward" | "panel_walk_forward"
    forecast_horizon=5,
    purge_samples=5,
    embargo_samples=2,
    label_end_times="label_end",
    discover=False,                # set True to enable inside-fold pattern discovery & PatternEngine registration
    test_data=df_test,             # untouched final holdout evaluation
    replication_data=df_val,       # optional independent replication cohort
    estimator="xgboost",           # sklearn estimator or "xgboost" | "lightgbm" | "pytorch" | "rf"
    registry_db="experiments.db",
    output_html="report.html",
)
```

## 3. Core Knowledge, Validation, Firewall & Governance (`veripattern`)
- `veripattern.PatternEngine`: full lower-level engine (`ingest`, `discover`, `evaluate`, `register`, `search`, `audit_leakage`, `check_applicability`, `analyze_contradiction`, `compose`, `evaluate_transfer`, `evaluate_transfer_batch`, `explain`, `export_pack`, `install_pack`, `build_execution_contract`).
- `veripattern.LeakageAuditor` / `veripattern.audit_leakage`: 12 checks mapped across the L1–L8 taxonomy (`target_leakage`, `future_leakage`, `train_test_overlap`, `group_overlap`, `duplicate_rows`, `global_preprocessing_leakage`, `feature_selection_leakage`, `target_encoding_leakage`, `oversampling_leakage`, `rolling_window_leakage`, `horizon_contamination`, `adversarial_drift`, plus optional `holdout_reuse_leakage`).
- `veripattern.ExperimentRegistry`: SQLite provenance, `get_holdout_reuse_report`, `detect_stale_evidence`, lineage, and deterministic `replay`.
- **Offline Quantitative & Time-Series Validation (`numpy`/`pandas` zero-network):**
  - `PurgedEmbargoedSplit`, `PlaceboValidator`, `evaluate_cross_index_transfer`, `deflated_performance_probability`, `white_reality_check`, `holm_bonferroni_adjust`, `validate_series`.
- **CI/CD & Reporting:** `export_sarif`, `export_model_info_sheet`, `export_evidence_bundle`, `export_model_evidence_bundle`, `verify_evidence_bundle`, `ValidationFirewall`, `FalsificationEngine`, `ReplicationProgrammeRegistry`, `pytest11` fixture `veripattern_audit`.

## 4. VeriPattern TrainGuard (`TrainingSession`, `veripattern.train`, AutoML & LLM Fine-Tuning)
- `veripattern.TrainingSession`: `prepare(...) -> fit(model) -> verify() -> export("./model-evidence")`.
- TrainGuard validates actual group and temporal boundaries before training. Supply timestamps and groups for all relevant splits (column names, or `timestamps_val`/`timestamps_test` and `groups_val`/`groups_test` arrays). `panel_walk_forward` permits repeated entities across different dates; ordinary grouped validation does not. Use `label_end_times` and `label_end_times_val` to verify overlapping outcomes. Sample gaps apply to an internal chronological split, and cannot be inferred between separately supplied training and validation tables.
- `veripattern.train(model, data, target=..., test_data=...)`: one-call framework-native training wrapper (Scikit-learn, XGBoost, LightGBM, CatBoost, PyTorch, Lightning, HF Transformers, Keras) with `TrainingMonitor` and the 10-check non-aggregated `ModelLearningVerifier`.
- `veripattern.auto_train(...)`: leakage-safe CV / Optuna candidate selection with `deflated_performance_probability`.
- `veripattern.audit_llm_dataset(...)` & `veripattern.fine_tune_llm(...)`: prompt/completion/benchmark contamination checks and Transformers/PEFT/TRL provenance.
- `veripattern.verify_model_evidence(...)` & `veripattern.evaluate_model_gate(...)`: deployment quality gates over `model-evidence/` + `[model_gate]` in `veripattern.toml`.

To log model evidence to a **local MLflow SQLite store** (`pip install "veripattern[mlflow]"`), export
the bundle and log it from an active run:

```python
import mlflow
from veripattern.adapters.integrations import log_training_report_to_mlflow

mlflow.set_tracking_uri("sqlite:///veripattern-tracking.db")
mlflow.set_experiment("VeriPattern")
bundle = session.export_evidence("model-evidence")
with mlflow.start_run():
    log_training_report_to_mlflow(report, mlflow, artifact_dir=str(bundle))
```

Only upload bundles to remote trackers you trust and are allowed to use; reports can contain feature names and split information.

## 5. REST API, CLI & TypeScript SDK
- **CLI (`veripattern` / deprecated `upi`):**
  - `veripattern audit <source>` (`--target`, `--test-data`, `--permutation-test`, `--feature-available-at FEATURE=COLUMN`, `--interaction-feature COLUMN`, `--sarif`, `--config`, `--strict`)
  - `veripattern gate <source>` (`--format json|sarif|info_sheet`, `--config`, `--output`, `--require-complete`, `--report-only`)
  - `veripattern model verify <evidence-dir>` & `veripattern model gate <evidence-dir>` (`--config`, `--public-key`, `--require-signature`, `--require-complete`, `--strict`)
  - `veripattern analyze <source>` (`--discover / --audit-only`, `--sarif`, `--info-sheet`, `--evidence-dir`, `--cards-json`)
  - `veripattern validate-suite`, `evidence verify`, `discover`, `search`, `inspect`, `validate`, `applicability`, `compare`, `export`, `install`, `publish`, `uninstall`, `update`, `ui`, `benchmark`, `serve`, `mcp`.
- **REST & TypeScript SDK:** FastAPI OpenAPI at `/docs` (`veripattern serve`) and `VeriPatternClient` (`sdk/typescript/veripattern-client.ts`).
