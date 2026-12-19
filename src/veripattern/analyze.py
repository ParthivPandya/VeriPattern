"""High-level user-friendly VeriPattern API: leakage audit, nested fold-local discovery, untouched holdout evaluation & provenance."""

from __future__ import annotations

import hashlib
import html
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pandas as pd
from pydantic import BaseModel, Field

from veripattern.adapters.integrations import VeriPatternTabularPreprocessor
from veripattern.core.models import (
    Modality,
    ReplicationEvidence,
    VerificationState,
)
from veripattern.detectors.base import UnsupportedDetectorError
from veripattern.ingestion.engine import align_forecast_horizon, assess_dataset_overlap
from veripattern.leakage import LeakageAuditor, LeakageAuditReport
from veripattern.registry import ExperimentRecord, ExperimentRegistry
from veripattern.registry.experiments import capture_runtime_environment, compute_code_fingerprint, compute_holdout_hash
from veripattern.sdk.engine import PatternEngine
from veripattern.transfer.engine import TransferabilityEngine, TransferExperimentReport

NestedExecutionStatus = Literal[
    "NOT_REQUESTED",
    "NOT_STARTED",
    "SUCCEEDED",
    "PARTIALLY_SUCCEEDED",
    "SKIPPED",
    "FAILED",
]


class ScientificExecutionAttestation(BaseModel):
    """Machine-verifiable attestation of which nested evaluation stages ran, skipped, or failed."""

    nested_evaluation_requested: bool = False
    execution_status: NestedExecutionStatus = "NOT_REQUESTED"
    outer_folds_attempted: int = 0
    outer_folds_succeeded: int = 0
    outer_folds_skipped: int = 0
    outer_folds_failed: int = 0
    folds_with_discovery: int = 0
    fold_pattern_ids: list[list[str]] = Field(default_factory=list)
    selected_fold_pattern_ids: list[str | None] = Field(default_factory=list)
    incomplete_reasons: list[str] = Field(default_factory=list)
    label_window_verified: bool = False
    purge_samples: int = 0
    embargo_samples: int = 0
    purge_embargo_rationale: str | None = None
    attestation_digest: str = ""


class HoldoutEvaluationReport(BaseModel):
    """Untouched holdout (`test_data` or `validation_data`) metrics, uncertainty intervals, and evaluation record."""

    role: str
    sample_count: int
    task_type: str
    metric_name: str
    pattern_id: str | None = None
    detector_used: str = "none"
    estimator_used: str
    baseline_score: float
    pattern_assisted_score: float | None = None
    performance_delta: float | None = None
    delta_ci_lower: float | None = None
    delta_ci_upper: float | None = None
    p_value: float
    extra_metrics: dict[str, float] = Field(default_factory=dict)
    categorical_columns: list[str] = Field(default_factory=list)
    excluded_columns: dict[str, str] = Field(default_factory=dict)
    verdict: str
    evaluation_record: dict[str, Any] = Field(default_factory=dict)


class AnalysisReport(BaseModel):
    """Decision-ready JSON / HTML / CLI summary separating nested CV, replication, holdout test, and reference checks."""

    summary: str
    modality: str
    domain: str
    task_type: str
    cv_strategy: str
    sample_count: int
    feature_columns: list[str] = Field(default_factory=list)
    numeric_columns: list[str] = Field(default_factory=list)
    categorical_columns: list[str] = Field(default_factory=list)
    excluded_columns: dict[str, str] = Field(default_factory=dict)
    evaluation_scopes: list[str] = Field(default_factory=list)
    fold_local_discovery_enforced: bool = False
    nested_execution_status: NestedExecutionStatus = "NOT_REQUESTED"
    execution_attestation: ScientificExecutionAttestation = Field(default_factory=ScientificExecutionAttestation)
    horizon_alignment_mode: str = "none"
    drift_assessment: dict[str, Any] = Field(default_factory=dict)
    leakage_report: LeakageAuditReport
    discovered_patterns_count: int = 0
    verified_patterns_count: int = 0
    top_patterns: list[dict[str, Any]] = Field(default_factory=list)
    transfer_report: TransferExperimentReport | None = None
    validation_report: HoldoutEvaluationReport | None = None
    test_report: HoldoutEvaluationReport | None = None
    reference_overlap_report: dict[str, Any] | None = None
    recommendations: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    experiment_id: str | None = None

    def to_json(self, output_path: str | Path | None = None) -> str:
        text = self.model_dump_json(indent=2)
        if output_path is not None:
            Path(output_path).write_text(text, encoding="utf-8")
        return text

    def to_html(self, output_path: str | Path | None = None) -> str:
        checks_rows = "\n".join(
            "<tr>"
            f"<td><code>{html.escape(c.check_id)}</code></td>"
            f"<td>{html.escape(c.name)}</td>"
            f"<td><span class='badge {html.escape(c.status)}'>{html.escape(c.status.upper())}</span></td>"
            f"<td>{html.escape(c.plain_language_explanation)}</td>"
            "</tr>"
            for c in self.leakage_report.checks
        )
        pat_rows = "\n".join(
            "<tr>"
            f"<td><code>{html.escape(str(p.get('pattern_id', '')))}</code></td>"
            f"<td>{html.escape(str(p.get('name', '')))}</td>"
            f"<td>{html.escape(str(p.get('pattern_type', '')))}</td>"
            f"<td>{html.escape(str(p.get('verification_state', '')))}</td>"
            "</tr>"
            for p in self.top_patterns
        )
        tr_block = "<p>No supervised nested CV evaluation requested.</p>"
        if self.transfer_report is not None:
            t = self.transfer_report
            tr_delta_str = f"delta={t.performance_delta:+.4f}, " if t.performance_delta is not None else ""
            tr_assist_str = f"{t.pattern_assisted_mean:.4f} (assisted, {tr_delta_str}" if t.pattern_assisted_mean is not None else "NO_COMPATIBLE_PATTERN ("
            tr_block = (
                f"<p><strong>Scope:</strong> <code>{html.escape(t.evaluation_scope)}</code> | "
                f"<strong>Execution status:</strong> <code>{html.escape(self.nested_execution_status)}</code> | "
                f"<strong>Fold-local discovery:</strong> <code>{self.fold_local_discovery_enforced}</code></p>"
                f"<p><strong>Verdict:</strong> <code>{html.escape(t.verdict)}</code> | "
                f"<strong>Metric ({html.escape(t.metric_name)}):</strong> "
                f"{t.baseline_mean:.4f} (baseline) -> {tr_assist_str}"
                f"p={t.p_value:.4g})</p>"
                f"<p>{html.escape(t.explanation)}</p>"
            )
        hold_block = "<p>No untouched `test_data` with target labels provided.</p>"
        if self.test_report is not None:
            ht = self.test_report
            ht_assist = (
                f"{ht.pattern_assisted_score:.4f} (assisted, delta={ht.performance_delta:+.4f}, "
                if (ht.pattern_assisted_score is not None and ht.performance_delta is not None)
                else "NO_COMPATIBLE_PATTERN ("
            )
            hold_block = (
                f"<p><strong>Untouched `test_data` ({ht.sample_count} rows):</strong> "
                f"{html.escape(ht.metric_name)} = {ht.baseline_score:.4f} (baseline) -> "
                f"{ht_assist}"
                f"95% CI [{ht.delta_ci_lower}, {ht.delta_ci_upper}], p={ht.p_value:.4g}) | "
                f"<strong>Verdict:</strong> <code>{html.escape(ht.verdict)}</code></p>"
            )
        recs = "".join(f"<li>{html.escape(r)}</li>" for r in self.recommendations)
        lr = self.leakage_report
        assess_cls = (
            "pass"
            if lr.overall_assessment == "NO_KNOWN_ISSUES"
            else ("fail" if lr.overall_assessment == "ISSUES_FOUND" else "not_evaluated")
        )
        missing_line = (
            f"<p><strong>Missing Audit Inputs:</strong> <code>{html.escape(', '.join(lr.missing_inputs))}</code></p>"
            if lr.missing_inputs
            else ""
        )
        doc = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<title>VeriPattern Analysis Report</title>
<style>
  body {{ font-family: system-ui, sans-serif; margin: 2rem; background: #0f172a; color: #e2e8f0; line-height: 1.5; }}
  h1, h2 {{ color: #38bdf8; }}
  .card {{ background: #1e293b; border-radius: 8px; padding: 1.2rem; margin-bottom: 1.5rem; }}
  table {{ width: 100%; border-collapse: collapse; margin-top: 0.75rem; }}
  th, td {{ padding: 0.55rem 0.75rem; border-bottom: 1px solid #334155; text-align: left; font-size: 0.9rem; }}
  th {{ background: #020617; color: #94a3b8; }}
  .badge {{ padding: 0.2rem 0.5rem; border-radius: 9999px; font-size: 0.75rem; font-weight: 700; }}
  .pass {{ background: #166534; color: #dcfce7; }}
  .warn {{ background: #854d0e; color: #fef9c3; }}
  .fail {{ background: #991b1b; color: #fee2e2; }}
  .not_evaluated {{ background: #334155; color: #cbd5e1; }}
</style>
</head>
<body>
  <h1>VeriPattern Analysis Report</h1>
  <div class="card">
    <p><strong>Summary:</strong> {html.escape(self.summary)}</p>
    <p><strong>Modality:</strong> {html.escape(self.modality)} | <strong>Task:</strong> {html.escape(self.task_type)} |
       <strong>CV:</strong> {html.escape(self.cv_strategy)} | <strong>Samples:</strong> {self.sample_count} |
       <strong>Scopes:</strong> <code>{html.escape(', '.join(self.evaluation_scopes))}</code> |
       <strong>Experiment ID:</strong> <code>{html.escape(self.experiment_id or 'ephemeral')}</code></p>
    <p><strong>Features:</strong> numeric={len(self.numeric_columns)}, categorical={len(self.categorical_columns)}, excluded={len(self.excluded_columns)}</p>
  </div>
  <div class="card">
    <h2>1. Leakage Audit <span class="badge {assess_cls}">{html.escape(lr.overall_assessment)}</span> ({lr.checks_evaluated}/{len(lr.checks)} evaluated, {lr.evidence_coverage_pct:.0f}% coverage)</h2>
    {missing_line}
    <p><em>{html.escape(lr.limitations_notice)}</em></p>
    <table><thead><tr><th>ID</th><th>Check</th><th>Status</th><th>Explanation</th></tr></thead>
    <tbody>{checks_rows}</tbody></table>
  </div>
  <div class="card">
    <h2>2. Exploratory Patterns Discovered on Training Data ({self.discovered_patterns_count} discovered, {self.verified_patterns_count} verified)</h2>
    <table><thead><tr><th>Pattern ID</th><th>Name</th><th>Type</th><th>State</th></tr></thead>
    <tbody>{pat_rows}</tbody></table>
  </div>
  <div class="card">
    <h2>3. Nested Fold-Local Evaluation</h2>
    {tr_block}
  </div>
  <div class="card">
    <h2>4. Untouched Holdout Evaluation (`test_data`)</h2>
    {hold_block}
  </div>
  <div class="card">
    <h2>5. Actionable Recommendations</h2>
    <ul>{recs}</ul>
  </div>
</body>
</html>
"""
        if output_path is not None:
            Path(output_path).write_text(doc, encoding="utf-8")
        return doc

    def _repr_html_(self) -> str:
        return self.to_html()


def _load_input_table(source: Any) -> pd.DataFrame | np.ndarray:
    if isinstance(source, (str, Path)):
        p = Path(source)
        suf = p.suffix.lower()
        if suf == ".csv":
            return pd.read_csv(p)
        if suf == ".json":
            return pd.read_json(p)
        if suf == ".parquet":
            try:
                return pd.read_parquet(p)
            except ImportError as exc:
                raise ImportError("Reading Parquet requires pip install 'veripattern[parquet]'.") from exc
        if suf == ".npy":
            return np.load(p)
        raise ValueError(f"Unsupported file format '{suf}'. Use .csv, .json, .parquet, or .npy.")
    if isinstance(source, (pd.DataFrame, np.ndarray)):
        return source
    if hasattr(source, "to_pandas") and callable(source.to_pandas):
        return source.to_pandas()
    if isinstance(source, list):
        return pd.DataFrame(source)
    raise TypeError(f"Unsupported data input type: {type(source).__name__}")


def _to_frame(loaded: Any) -> pd.DataFrame:
    if isinstance(loaded, pd.DataFrame):
        return loaded.copy()
    if hasattr(loaded, "to_pandas") and callable(loaded.to_pandas):
        return loaded.to_pandas().copy()
    arr = np.asarray(loaded)
    if arr.ndim == 1:
        arr = arr.reshape(-1, 1)
    return pd.DataFrame(arr, columns=[f"f_{i}" for i in range(arr.shape[1])])


def _resolve_estimator_spec(estimator: Any, is_clf: bool, seed: int) -> Any:
    if estimator is None or not isinstance(estimator, str):
        return estimator
    key = estimator.lower().strip()
    if key in ("xgb", "xgboost"):
        from veripattern.adapters.ml_frameworks import XGBoostPatternAdapter

        return XGBoostPatternAdapter.default_estimator(is_clf=is_clf, random_state=seed)
    if key in ("lgb", "lgbm", "lightgbm"):
        from veripattern.adapters.ml_frameworks import LightGBMPatternAdapter

        return LightGBMPatternAdapter.default_estimator(is_clf=is_clf, random_state=seed)
    if key in ("rf", "random_forest"):
        from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor

        return (
            RandomForestClassifier(n_estimators=40, random_state=seed)
            if is_clf
            else RandomForestRegressor(n_estimators=40, random_state=seed)
        )
    if key in ("torch", "pytorch"):
        from veripattern.adapters.ml_frameworks import PyTorchTabularEstimator

        return PyTorchTabularEstimator(is_clf=is_clf, random_state=seed)
    return None


def _prepare_split_components(
    raw_df: pd.DataFrame,
    *,
    tgt_col: str | None,
    ts_col: str | None,
    grp_col: str | None,
    forecast_horizon: int | None,
    horizon_unit: str,
    horizon_timedelta: Any | None,
    external_groups: Any | None = None,
) -> tuple[pd.DataFrame, np.ndarray | None, pd.Series | None, np.ndarray | None, list[str], str]:
    df = raw_df.copy()
    horizon_mode = "none"
    h_warnings: list[str] = []

    if forecast_horizon is not None and forecast_horizon > 0 and tgt_col and tgt_col in df.columns:
        df, y_vec, ts_vec, grp_vec, h_warnings = align_forecast_horizon(
            df,
            target_col=tgt_col,
            timestamp_col=ts_col if ts_col in df.columns else None,
            group_col=grp_col if grp_col in df.columns else None,
            forecast_horizon=int(forecast_horizon),
            horizon_unit=horizon_unit,
            horizon_timedelta=horizon_timedelta,
        )
        prefix = "group_wise_" if (grp_col and grp_col in df.columns) else "single_series_"
        horizon_mode = f"{prefix}{horizon_unit}"
    else:
        y_vec = df[tgt_col].to_numpy() if (tgt_col and tgt_col in df.columns) else None
        ts_vec = df[ts_col] if (ts_col and ts_col in df.columns) else None
        if grp_col and grp_col in df.columns:
            grp_vec = df[grp_col].to_numpy()
        elif external_groups is not None:
            grp_vec = np.asarray(external_groups)
        else:
            grp_vec = None

    return df, y_vec, ts_vec, grp_vec, h_warnings, horizon_mode


def analyze(
    data: Any,
    *,
    target: str | np.ndarray | list[Any] | None = None,
    task: Literal["auto", "classification", "regression"] = "auto",
    strict_task: bool = False,
    timestamp: str | Any | None = None,
    sort_timestamps: bool = False,
    groups: str | Any | None = None,
    validation: Literal[
        "auto",
        "stratified",
        "kfold",
        "group",
        "walk_forward",
        "purged_walk_forward",
        "sliding_walk_forward",
        "panel_walk_forward",
    ] = "auto",
    forecast_horizon: int | None = None,
    purge_samples: int = 0,
    embargo_samples: int = 0,
    label_end_times: str | Any | None = None,
    horizon_unit: Literal["rows", "timedelta"] = "rows",
    horizon_timedelta: Any | None = None,
    metric: str = "auto",
    domain: str = "general",
    validation_data: Any | None = None,
    replication_data: Any | None = None,
    replication_evidence: ReplicationEvidence | None = None,
    trusted_keys: Any | None = None,
    require_cryptographic_attestation: bool = False,
    test_data: Any | None = None,
    reference_data: Any | None = None,
    non_temporal: bool = False,
    independent_entities: bool = False,
    categorical_strategy: Literal["auto", "onehot", "ordinal", "none"] = "auto",
    estimator: Any = None,
    discover: bool = True,
    adversarial_check: bool = True,
    config: Any | None = None,
    registry: ExperimentRegistry | None = None,
    registry_db: str | Path | None = None,
    experiment_name: str | None = None,
    parent_experiment_id: str | None = None,
    output_html: str | Path | None = None,
    output_json: str | Path | None = None,
    n_splits: int = 5,
    n_jobs: int = -1,
    seed: int = 42,
) -> AnalysisReport:
    """
    One-call VeriPattern workflow with strict leakage hygiene & explicit role separation:
      - `data`: training/development dataset (outer CV runs fold-local discovery inside each fold).
      - `validation_data`: optional separate validation set evaluated against training-fit models.
      - `replication_data`: separate cohort testing independent pattern replication (`PatternEngine.evaluate`).
      - `test_data`: untouched final holdout evaluation producing point metrics, CIs, and EvaluationRecord.
      - `reference_data`: integrity/overlap/schema reference only (never used for fitting or scoring).
    """
    raw_df = _to_frame(_load_input_table(data))
    if purge_samples < 0 or embargo_samples < 0:
        raise ValueError("purge_samples and embargo_samples must be non-negative.")
    if forecast_horizon is not None and forecast_horizon < 0:
        raise ValueError("forecast_horizon must be non-negative.")
    if validation in ("purged_walk_forward", "walk_forward", "sliding_walk_forward", "panel_walk_forward") and non_temporal:
        raise ValueError(f"Invalid combination: validation='{validation}' cannot be combined with non_temporal=True.")

    ts_col: str | None = timestamp if isinstance(timestamp, str) and timestamp in raw_df.columns else None
    grp_col: str | None = groups if isinstance(groups, str) and groups in raw_df.columns else None
    end_col: str | None = label_end_times if isinstance(label_end_times, str) and label_end_times in raw_df.columns else None
    tgt_col: str | None = target if isinstance(target, str) else None
    if tgt_col is not None and tgt_col not in raw_df.columns:
        raise ValueError(f"Target column '{tgt_col}' not found in data columns {list(raw_df.columns)}.")

    df, y_vec, ts_vec, grp_vec, horizon_warnings, horizon_mode = _prepare_split_components(
        raw_df,
        tgt_col=tgt_col,
        ts_col=ts_col,
        grp_col=grp_col,
        forecast_horizon=forecast_horizon,
        horizon_unit=horizon_unit,
        horizon_timedelta=horizon_timedelta,
        external_groups=groups if grp_col is None else None,
    )
    if ts_vec is None and ts_col is None and timestamp is not None:
        ts_vec = pd.Series(timestamp)
        if forecast_horizon and forecast_horizon > 0 and tgt_col is None and y_vec is None:
            ts_vec = ts_vec.iloc[: len(df)].reset_index(drop=True)
    if y_vec is None and target is not None and tgt_col is None:
        y_vec = np.asarray(target)

    label_end_vec: pd.Series | None = None
    if end_col is not None:
        label_end_vec = df[end_col].reset_index(drop=True)
    elif label_end_times is not None and not isinstance(label_end_times, str):
        label_end_vec = pd.Series(label_end_times).iloc[: len(df)].reset_index(drop=True)
    elif ts_vec is not None and forecast_horizon is not None and forecast_horizon > 0:
        # Derive explicit horizon window end timestamps after group/temporal alignment
        ts_parsed = pd.to_datetime(ts_vec, errors="coerce")
        if not ts_parsed.isna().any():
            if horizon_unit == "timedelta" and horizon_timedelta is not None:
                label_end_vec = ts_parsed + pd.Timedelta(horizon_timedelta)
            else:
                shifted_end = ts_parsed.shift(-int(forecast_horizon))
                label_end_vec = shifted_end.fillna(ts_parsed.iloc[-1])

    excluded_ids = {c for c in (tgt_col, ts_col, grp_col, end_col) if c is not None}
    feat_df = df.drop(columns=[c for c in excluded_ids if c in df.columns])

    probe_prep = VeriPatternTabularPreprocessor(scale=False, categorical_strategy=categorical_strategy)
    num_cols, cat_cols, model_excluded = probe_prep._split_df_columns(feat_df)
    all_excluded: dict[str, str] = {}
    if tgt_col:
        all_excluded[tgt_col] = "target_column"
    if ts_col:
        all_excluded[ts_col] = "timestamp_column"
    if grp_col:
        all_excluded[grp_col] = "group_identifier"
    if end_col:
        all_excluded[end_col] = "label_end_times_column"
    all_excluded.update(model_excluded)

    is_ts = ts_vec is not None or validation in ("walk_forward", "purged_walk_forward", "sliding_walk_forward", "panel_walk_forward")
    modality = Modality.TIME_SERIES if is_ts else Modality.TABULAR

    eff_cv = validation
    if eff_cv == "auto":
        if is_ts and grp_vec is not None:
            eff_cv = "panel_walk_forward"
        elif is_ts:
            eff_cv = "purged_walk_forward" if (forecast_horizon and forecast_horizon > 0) or label_end_vec is not None else "walk_forward"
        elif grp_vec is not None:
            eff_cv = "group"

    eff_purge = int(purge_samples)
    if eff_purge == 0 and eff_cv in ("purged_walk_forward", "panel_walk_forward") and forecast_horizon and forecast_horizon > 0:
        eff_purge = int(forecast_horizon)
        horizon_warnings.append(
            f"Auto-derived purge_samples={eff_purge} from forecast_horizon={forecast_horizon} under validation='{eff_cv}'."
        )
    if validation == "purged_walk_forward" and ts_vec is None and label_end_vec is None and eff_purge == 0 and embargo_samples == 0:
        raise ValueError(
            "validation='purged_walk_forward' requires timestamps/label_end_times, forecast_horizon > 0, or explicit purge_samples/embargo_samples."
        )

    # Prepare untouched test_data / validation_data / reference_data for leakage audit & evaluation
    test_df_raw = _to_frame(_load_input_table(test_data)) if test_data is not None else None
    val_df_raw = _to_frame(_load_input_table(validation_data)) if validation_data is not None else None
    ref_df_raw = _to_frame(_load_input_table(reference_data)) if reference_data is not None else None

    audit_x_test: pd.DataFrame | None = None
    audit_y_test: np.ndarray | None = None
    audit_groups_test: np.ndarray | None = None
    audit_split_df = test_df_raw if test_df_raw is not None else (val_df_raw if val_df_raw is not None else ref_df_raw)
    if audit_split_df is not None:
        drop_te = [c for c in (tgt_col, ts_col, grp_col, end_col) if c in audit_split_df.columns]
        audit_x_test = audit_split_df.drop(columns=drop_te)
        if tgt_col and tgt_col in audit_split_df.columns:
            audit_y_test = audit_split_df[tgt_col].to_numpy()
        if grp_col and grp_col in audit_split_df.columns:
            audit_groups_test = audit_split_df[grp_col].to_numpy()

    reg_instance = registry or (ExperimentRegistry(registry_db) if registry_db is not None else None)
    test_holdout_hash: str | None = None
    holdout_reuse_cnt: int | None = None
    if audit_x_test is not None:
        test_holdout_hash = compute_holdout_hash(audit_x_test)
        if reg_instance is not None:
            hr = reg_instance.get_holdout_reuse_report(test_holdout_hash)
            holdout_reuse_cnt = int(hr.get("reuse_count", 0))

    preprocs = [estimator] if estimator is not None and not isinstance(estimator, str) and hasattr(estimator, "mean_") else None
    leakage_rep = LeakageAuditor().audit(
        feat_df.copy(),
        y_vec,
        X_test=audit_x_test,
        y_test=audit_y_test,
        timestamps=ts_vec,
        groups=grp_vec,
        groups_test=audit_groups_test,
        cv_strategy=eff_cv,
        forecast_horizon=forecast_horizon,
        preprocessors=preprocs,
        non_temporal=non_temporal and not is_ts,
        independent_entities=independent_entities,
        run_adversarial_check=adversarial_check,
        holdout_reuse_count=holdout_reuse_cnt,
        config=config,
    )

    if task == "auto":
        if y_vec is None:
            eff_task = "unsupervised"
            is_clf = False
            task_warns: list[str] = []
        else:
            is_clf, task_warns = TransferabilityEngine._resolve_task_is_clf(
                y_vec, task_type=task, strict_task_type=strict_task
            )
            eff_task = "classification" if is_clf else "regression"
    else:
        eff_task = task
        is_clf = eff_task == "classification"
        task_warns = []

    resolved_est = _resolve_estimator_spec(estimator, is_clf=is_clf, seed=seed)
    eng = PatternEngine(":memory:")
    warnings_list: list[str] = list(horizon_warnings) + list(task_warns)
    if cat_cols:
        warnings_list.append(
            f"Encoded {len(cat_cols)} categorical column(s) strictly inside folds ({cat_cols}); categorical_strategy='{categorical_strategy}'."
        )
    if model_excluded:
        warnings_list.append(f"Explicitly excluded columns from feature modeling: {model_excluded}")

    eval_scopes: list[str] = []
    transfer_rep: TransferExperimentReport | None = None
    algos = ["temporal" if modality == Modality.TIME_SERIES else "statistical"]
    modeled_df = feat_df[[c for c in feat_df.columns if c in num_cols or c in cat_cols]]

    # 1. TRUE NESTED FOLD-LOCAL DISCOVERY + CV EVALUATION (outer validation folds never seen during discovery!)
    del n_jobs
    nested_requested = bool(discover and y_vec is not None)
    nested_status: NestedExecutionStatus = "NOT_REQUESTED"
    nested_incomplete_reasons: list[str] = []
    if not nested_requested:
        nested_status = "NOT_REQUESTED"
    elif modeled_df.empty or len(modeled_df) < 10:
        nested_status = "SKIPPED"
        nested_incomplete_reasons.append(
            "modeled_df has fewer than 10 rows or 0 modeled feature columns."
        )
        warnings_list.append("Nested CV evaluation skipped: insufficient rows or modeled columns.")
    else:
        nested_status = "NOT_STARTED"
        try:
            transfer_rep = eng.transfer.evaluate_nested_transfer(
                modeled_df,
                y_vec,
                modality=modality,
                domain=domain,
                algorithms=algos,
                task_type=eff_task if eff_task in ("classification", "regression") else "auto",
                strict_task_type=strict_task,
                cv_strategy=eff_cv,
                eval_metric=metric,
                groups=grp_vec,
                timestamps=ts_vec,
                label_end_times=label_end_vec,
                sort_timestamps=sort_timestamps,
                purge_samples=eff_purge,
                embargo_samples=embargo_samples,
                categorical_strategy=categorical_strategy,
                estimator=resolved_est,
                n_splits=min(n_splits, max(2, len(modeled_df) // 4)),
                seed=seed,
            )
            eval_scopes.append("within_dataset_nested_cv")
            nested_incomplete_reasons.extend(transfer_rep.incomplete_reasons)
            if (
                transfer_rep.outer_folds_failed == 0
                and transfer_rep.outer_folds_skipped == 0
                and transfer_rep.outer_folds_succeeded > 0
                and transfer_rep.folds_with_discovery == transfer_rep.outer_folds_succeeded
            ):
                nested_status = "SUCCEEDED"
            elif transfer_rep.outer_folds_succeeded > 0:
                nested_status = "PARTIALLY_SUCCEEDED"
            else:
                nested_status = "FAILED"
        except ValueError as exc:
            nested_status = "FAILED"
            nested_incomplete_reasons.append(str(exc))
            warnings_list.append(f"Nested CV evaluation failed: {exc}")

    att_payload = {
        "nested_evaluation_requested": nested_requested,
        "execution_status": nested_status,
        "outer_folds_attempted": transfer_rep.outer_folds_attempted if transfer_rep else 0,
        "outer_folds_succeeded": transfer_rep.outer_folds_succeeded if transfer_rep else 0,
        "outer_folds_skipped": transfer_rep.outer_folds_skipped if transfer_rep else 0,
        "outer_folds_failed": transfer_rep.outer_folds_failed if transfer_rep else 0,
        "folds_with_discovery": transfer_rep.folds_with_discovery if transfer_rep else 0,
        "fold_pattern_ids": transfer_rep.fold_pattern_ids if transfer_rep else [],
        "selected_fold_pattern_ids": transfer_rep.selected_fold_pattern_ids if transfer_rep else [],
        "incomplete_reasons": nested_incomplete_reasons,
        "label_window_verified": transfer_rep.label_window_verified if transfer_rep else (label_end_vec is not None and ts_vec is not None),
        "purge_samples": transfer_rep.purge_samples if transfer_rep else eff_purge,
        "embargo_samples": transfer_rep.embargo_samples if transfer_rep else embargo_samples,
        "purge_embargo_rationale": (
            transfer_rep.purge_embargo_rationale
            if transfer_rep and transfer_rep.purge_embargo_rationale
            else f"strategy={eff_cv}, purge_samples={eff_purge}, embargo_samples={embargo_samples}"
        ),
    }
    att_digest = hashlib.sha256(json.dumps(att_payload, sort_keys=True, default=str).encode("utf-8")).hexdigest()
    exec_attestation = ScientificExecutionAttestation(**att_payload, attestation_digest=att_digest)
    fold_local_strictly_enforced = bool(
        nested_status == "SUCCEEDED"
        and exec_attestation.outer_folds_succeeded > 0
        and exec_attestation.folds_with_discovery == exec_attestation.outer_folds_succeeded
    )

    # 2. Exploratory training-only ingestion & discovery (skipped in fast `discover=False` audit mode)
    ds_train = eng.ingest(
        df,
        modality=modality,
        domain=domain,
        dataset_id=f"analyze-{domain}",
        timestamp_column=ts_col,
        target_column=tgt_col,
        exclude_columns=[grp_col] if grp_col else None,
        forecast_horizon=0,  # Already aligned cleanly with group-wise align_forecast_horizon above
        evaluation_mode=True,
        compute_fingerprints=bool(replication_data is not None or reference_data is not None),
    )
    warnings_list.extend(ds_train.quality.warnings)
    cands = eng.discover(ds_train, algorithms=algos, seed=seed) if discover else []
    for c in cands:
        eng.register(c)

    # Pick compatible pattern discovered strictly from training data for downstream replication/holdout
    primary_cand = None
    schema_probe = {
        "modality": modality.value,
        "domain": domain,
        "columns": list(num_cols) if num_cols else list(modeled_df.columns),
        "sample_count": len(df),
    }
    for c in cands:
        try:
            det = eng.detectors.resolve(c.pattern)
            ok, _ = det.is_compatible(c.pattern, schema_probe)
            if ok:
                primary_cand = c
                break
        except UnsupportedDetectorError as exc:
            warnings_list.append(str(exc))

    # 3. Independent replication on separate replication_data
    if replication_data is not None and cands:
        rep_loaded = _to_frame(_load_input_table(replication_data))
        ds_rep = eng.ingest(
            rep_loaded,
            modality=modality,
            domain=domain,
            dataset_id=f"analyze-{domain}-rep",
            source_id=replication_evidence.source_id if replication_evidence else "replication_source",
            timestamp_column=ts_col if ts_col in rep_loaded.columns else None,
            target_column=tgt_col if tgt_col in rep_loaded.columns else None,
            exclude_columns=[grp_col] if (grp_col and grp_col in rep_loaded.columns) else None,
            evaluation_mode=True,
        )
        rep_ev = replication_evidence or ReplicationEvidence(
            dataset_id=ds_rep.dataset_id,
            dataset_hash=ds_rep.dataset_hash,
            source_id="replication_source",
            cohort_id="replication_cohort",
            independence_method="verified_cohort",
            is_independent_replication=True,
        )
        for c in cands[:3]:
            eng.evaluate(
                c,
                dataset=ds_rep,
                replication=rep_ev,
                trusted_keys=trusted_keys,
                require_cryptographic_attestation=require_cryptographic_attestation,
                seed=seed,
            )
        eval_scopes.append("independent_replication")

    # 4. Separate validation_data / untouched test_data holdout evaluation (with metrics, CI & evaluation record!)
    def _eval_split(raw_split: pd.DataFrame, split_role: str) -> HoldoutEvaluationReport | None:
        if y_vec is None or not tgt_col or tgt_col not in raw_split.columns or modeled_df.empty:
            return None
        s_df, y_s, _, _, s_warns, _ = _prepare_split_components(
            raw_split,
            tgt_col=tgt_col,
            ts_col=ts_col if ts_col in raw_split.columns else None,
            grp_col=grp_col if grp_col in raw_split.columns else None,
            forecast_horizon=forecast_horizon,
            horizon_unit=horizon_unit,
            horizon_timedelta=horizon_timedelta,
        )
        warnings_list.extend(f"[{split_role}] {w}" for w in s_warns)
        if y_s is None or len(y_s) < 4:
            warnings_list.append(f"[{split_role}] Insufficient rows after horizon alignment for evaluation.")
            return None
        split_feats = s_df[[c for c in modeled_df.columns if c in s_df.columns]]
        if split_feats.shape[1] != modeled_df.shape[1]:
            warnings_list.append(f"[{split_role}] Feature schema mismatch against training columns.")
            return None
        res_dict = eng.transfer.evaluate_untouched_holdout(
            modeled_df,
            y_vec,
            split_feats,
            y_s,
            pattern=primary_cand.pattern if primary_cand else None,
            task_type=eff_task if eff_task in ("classification", "regression") else "auto",
            strict_task_type=strict_task,
            eval_metric=metric,
            categorical_strategy=categorical_strategy,
            estimator=resolved_est,
            seed=seed,
        )
        ds_s = eng.ingest(
            s_df,
            modality=modality,
            domain=domain,
            dataset_id=f"analyze-{domain}-{split_role}",
            timestamp_column=ts_col if ts_col in s_df.columns else None,
            target_column=tgt_col,
            evaluation_mode=True,
        )
        return HoldoutEvaluationReport(
            role=split_role,
            **res_dict,
            evaluation_record={
                "split_role": split_role,
                "dataset_id": ds_s.dataset_id,
                "dataset_hash": ds_s.dataset_hash,
                "evaluated_at": datetime.now(UTC).isoformat(),
            },
        )

    validation_rep: HoldoutEvaluationReport | None = None
    if val_df_raw is not None:
        validation_rep = _eval_split(val_df_raw, "validation_data")
        if validation_rep is not None:
            eval_scopes.append("validation_split")

    test_rep: HoldoutEvaluationReport | None = None
    if test_df_raw is not None:
        test_rep = _eval_split(test_df_raw, "test_data")
        if test_rep is not None:
            eval_scopes.append("untouched_test_holdout")
        else:
            warnings_list.append("`test_data` supplied without target column; used for overlap/leakage check only.")

    # 5. Reference data overlap/integrity check (never trained on)
    ref_overlap_rep: dict[str, Any] | None = None
    if ref_df_raw is not None:
        ds_ref = eng.ingest(
            ref_df_raw,
            modality=modality,
            domain=domain,
            dataset_id=f"analyze-{domain}-reference",
            timestamp_column=ts_col if ts_col in ref_df_raw.columns else None,
            target_column=tgt_col if tgt_col in ref_df_raw.columns else None,
            evaluation_mode=True,
        )
        ratio, status, cov = assess_dataset_overlap(ds_train, ds_ref)
        ref_overlap_rep = {
            "reference_dataset_id": ds_ref.dataset_id,
            "reference_dataset_hash": ds_ref.dataset_hash,
            "overlap_ratio": ratio,
            "overlap_status": status,
            "fingerprint_coverage": cov,
            "role": "integrity_and_overlap_comparison_only",
        }
        eval_scopes.append("reference_overlap_check")

    top_patterns = [
        {
            "pattern_id": c.pattern.pattern_id,
            "name": c.pattern.name,
            "pattern_family": c.pattern.pattern_family.value,
            "pattern_type": c.pattern.pattern_type,
            "verification_state": c.pattern.lifecycle.verification_state.value,
        }
        for c in cands[:5]
    ]
    verified_ids = [
        c.pattern.pattern_id
        for c in cands
        if c.pattern.lifecycle.verification_state == VerificationState.VERIFIED
    ]

    recs: list[str] = []
    if leakage_rep.has_failures:
        recs.append("CRITICAL: Resolve failed leakage checks before trusting any validation or holdout score.")
    elif leakage_rep.overall_assessment == "INSUFFICIENT_EVIDENCE":
        recs.append(
            f"Leakage coverage incomplete ({leakage_rep.checks_evaluated}/{len(leakage_rep.checks)} checks evaluated; "
            f"missing: {', '.join(leakage_rep.missing_inputs)}). Do not certify leakage absence from omitted inputs."
        )
    if not verified_ids and cands:
        recs.append(
            "Supply an independent replication dataset (`replication_data=...`) with external auditor trust to promote provisional patterns to VERIFIED."
        )
    if transfer_rep is not None and transfer_rep.negative_transfer_detected:
        recs.append("Negative transfer detected inside nested folds: do NOT deploy discovered pattern features on this target task.")
    elif transfer_rep is not None and transfer_rep.verdict == "positive_transfer":
        recs.append("Validated positive gain established inside fold-local nested CV.")
    if test_rep is not None:
        if test_rep.pattern_assisted_score is not None:
            recs.append(
                f"Untouched `test_data` evaluation ({test_rep.metric_name}): {test_rep.baseline_score:.4f} -> "
                f"{test_rep.pattern_assisted_score:.4f} (verdict={test_rep.verdict})."
            )
        else:
            recs.append(
                f"Untouched `test_data` evaluation ({test_rep.metric_name}): baseline={test_rep.baseline_score:.4f} "
                f"(verdict={test_rep.verdict}; assisted comparison omitted cleanly)."
            )
    if not recs:
        recs.append("All supplied checks evaluated with no detected leakage failures; preserve evidence bundle for provenance.")

    tr_summary = ""
    if transfer_rep:
        d_txt = f" delta={transfer_rep.performance_delta:+.4f}" if transfer_rep.performance_delta is not None else ""
        tr_summary = f" Nested CV verdict: {transfer_rep.verdict} ({transfer_rep.metric_name}{d_txt})."
    te_summary = ""
    if test_rep:
        te_summary = (
            f" Untouched test_data delta={test_rep.performance_delta:+.4f} ({test_rep.verdict})."
            if test_rep.performance_delta is not None
            else f" Untouched test_data ({test_rep.verdict})."
        )
    summary = (
        f"{leakage_rep.summary} Exploratory training patterns: {len(cands)} ({len(verified_ids)} verified)."
        + tr_summary
        + te_summary
    )

    drift_auc = float(leakage_rep.overlap_metrics.get("adversarial_drift_auc", 0.0)) if leakage_rep.overlap_metrics else None
    drift_sev = "not_evaluated"
    if drift_auc is not None and leakage_rep.overlap_metrics.get("adversarial_drift_auc") is not None:
        drift_sev = "severe" if drift_auc >= 0.88 else ("moderate" if drift_auc >= 0.70 else "low")
    drift_assessment: dict[str, Any] = {
        "contamination_leakage_risk": leakage_rep.risk_level,
        "distribution_shift": {
            "status": drift_sev,
            "adversarial_auc": drift_auc,
            "note": "Distribution shift indicates train vs split covariate mismatch and does not by itself prove train-into-test leakage.",
        },
        "model_performance_degradation_risk": (
            "elevated"
            if (transfer_rep and transfer_rep.negative_transfer_detected) or (test_rep and test_rep.verdict == "negative_transfer")
            else ("monitor" if drift_sev in ("moderate", "severe") else "low")
        ),
        "applicability_risk": "high" if drift_sev == "severe" else ("moderate" if drift_sev == "moderate" else "low"),
        "statistical_uncertainty": {
            "nested_p_value": transfer_rep.p_value if transfer_rep else None,
            "nested_ci": [transfer_rep.delta_ci_lower, transfer_rep.delta_ci_upper] if transfer_rep else None,
            "test_p_value": test_rep.p_value if test_rep else None,
            "test_ci": [test_rep.delta_ci_lower, test_rep.delta_ci_upper] if test_rep else None,
        },
    }

    from veripattern.registry.experiments import serialize_typed_params

    est_params: dict[str, Any] = serialize_typed_params(resolved_est, deep=False)
    nested_pipe_params: dict[str, Any] = (
        serialize_typed_params(resolved_est, deep=True) if hasattr(resolved_est, "steps") else {}
    )
    split_manifest = {
        "validation_requested": validation,
        "cv_strategy_used": eff_cv,
        "n_splits": n_splits,
        "purge_samples": exec_attestation.purge_samples,
        "embargo_samples": exec_attestation.embargo_samples,
        "label_window_verified": exec_attestation.label_window_verified,
        "fold_sizes": [
            {"fold": r.get("fold_idx"), "train": r.get("train_size"), "val": r.get("val_size")}
            for r in (transfer_rep.outer_fold_records if transfer_rep else [])
        ],
    }

    exp_id: str | None = None
    if reg_instance is not None or experiment_name is not None:
        if reg_instance is None:
            reg_instance = ExperimentRegistry(":memory:")
        metrics_map: dict[str, float] = {}
        if transfer_rep is not None:
            metrics_map["baseline_mean"] = transfer_rep.baseline_mean
            if transfer_rep.pattern_assisted_mean is not None:
                metrics_map["assisted_mean"] = transfer_rep.pattern_assisted_mean
            if transfer_rep.performance_delta is not None:
                metrics_map["delta"] = transfer_rep.performance_delta
            metrics_map["p_value"] = transfer_rep.p_value
        if test_rep is not None:
            metrics_map["test_baseline"] = test_rep.baseline_score
            if test_rep.pattern_assisted_score is not None:
                metrics_map["test_assisted"] = test_rep.pattern_assisted_score
            if test_rep.performance_delta is not None:
                metrics_map["test_delta"] = test_rep.performance_delta
        from veripattern.registry.experiments import capture_manifest_provenance

        prov = capture_manifest_provenance()
        rec = ExperimentRecord(
            name=experiment_name or f"analyze-{domain}",
            dataset_id=ds_train.dataset_id,
            dataset_hash=ds_train.dataset_hash,
            raw_dataset_hash=compute_holdout_hash(raw_df),
            holdout_dataset_hash=test_holdout_hash,
            holdout_metric_value=test_rep.baseline_score if test_rep else None,
            domain=domain,
            modality=modality.value,
            task_type=eff_task,
            target_column=tgt_col,
            timestamp_column=ts_col,
            cv_strategy=eff_cv,
            metric_name=transfer_rep.metric_name if transfer_rep else (test_rep.metric_name if test_rep else metric),
            seed=seed,
            estimator_name=transfer_rep.estimator_used if transfer_rep else (test_rep.estimator_used if test_rep else type(resolved_est).__name__ if resolved_est else "auto"),
            estimator_factory_id=type(resolved_est).__name__ if resolved_est is not None else None,
            hyperparameters=est_params,
            nested_pipeline_params=nested_pipe_params,
            discovered_pattern_ids=[c.pattern.pattern_id for c in cands],
            verified_pattern_ids=verified_ids,
            model_artifact_uri=None,
            model_artifact_sha256=None,
            model_artifact_ref=None,
            leakage_status=leakage_rep.overall_assessment,
            leakage_passed=leakage_rep.passed,
            transfer_verdict=transfer_rep.verdict if transfer_rep else (test_rep.verdict if test_rep else None),
            evaluation_method=eff_cv,
            split_manifest=split_manifest,
            fold_metrics=list(transfer_rep.outer_fold_records) if transfer_rep else [],
            metrics=metrics_map,
            parent_experiment_id=parent_experiment_id,
            package_versions=capture_runtime_environment(),
            code_sha256=compute_code_fingerprint(),
            product_version=prov["product_version"],
            git_commit=prov["git_commit"],
            dirty_working_tree=prov["dirty_working_tree"],
            source_tree_hash=prov["source_tree_hash"],
            wheel_sha256=prov["wheel_sha256"],
            dependency_lock_hash=prov["dependency_lock_hash"],
            feature_schema_hash=hashlib.sha256(",".join(sorted(map(str, modeled_df.columns))).encode("utf-8")).hexdigest(),
            config_payload=json.loads(
                json.dumps(
                    {
                        "target": tgt_col,
                        "task": task,
                        "strict_task": strict_task,
                        "timestamp": ts_col,
                        "groups": grp_col,
                        "validation": validation,
                        "forecast_horizon": forecast_horizon,
                        "purge_samples": eff_purge,
                        "embargo_samples": embargo_samples,
                        "label_end_times": end_col,
                        "horizon_unit": horizon_unit,
                        "categorical_strategy": categorical_strategy,
                        "metric": metric,
                        "estimator": estimator if isinstance(estimator, str) else (type(estimator).__name__ if estimator is not None else None),
                        "discover": discover,
                        "adversarial_check": adversarial_check,
                        "non_temporal": non_temporal,
                        "independent_entities": independent_entities,
                        "sort_timestamps": sort_timestamps,
                        "n_splits": n_splits,
                        "seed": seed,
                    }
                )
            ),
        )
        exp_id = reg_instance.log_experiment(rec)

    report = AnalysisReport(
        summary=summary,
        modality=modality.value,
        domain=domain,
        task_type=eff_task,
        cv_strategy=eff_cv,
        sample_count=len(df),
        feature_columns=list(modeled_df.columns),
        numeric_columns=num_cols,
        categorical_columns=cat_cols,
        excluded_columns=all_excluded,
        evaluation_scopes=eval_scopes or ["leakage_audit_and_discovery"],
        fold_local_discovery_enforced=fold_local_strictly_enforced,
        nested_execution_status=nested_status,
        execution_attestation=exec_attestation,
        horizon_alignment_mode=horizon_mode,
        drift_assessment=drift_assessment,
        leakage_report=leakage_rep,
        discovered_patterns_count=len(cands),
        verified_patterns_count=len(verified_ids),
        top_patterns=top_patterns,
        transfer_report=transfer_rep,
        validation_report=validation_rep,
        test_report=test_rep,
        reference_overlap_report=ref_overlap_rep,
        recommendations=recs,
        warnings=warnings_list,
        experiment_id=exp_id,
    )
    if output_html is not None:
        report.to_html(output_html)
    if output_json is not None:
        report.to_json(output_json)
    return report


import inspect as _inspect
import sys as _sys
import types as _types


class _CallableAnalyzeModule(_types.ModuleType):
    """Ensure `veripattern.analyze(...)` remains directly callable even when `veripattern.analyze` module is imported."""

    def __call__(self, *args: Any, **kwargs: Any) -> AnalysisReport:
        return analyze(*args, **kwargs)


_sys.modules[__name__].__class__ = _CallableAnalyzeModule
_sys.modules[__name__].__signature__ = _inspect.signature(analyze)  # type: ignore[attr-defined]
