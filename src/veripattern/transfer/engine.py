"""Controlled cross-domain transferability engine with validated metrics, fold-isolated preprocessing, universal detector integration, and arbitrary estimator evaluation."""

from __future__ import annotations

import copy
from typing import Any, Literal

import numpy as np
import pandas as pd
from pydantic import BaseModel, Field
from scipy import stats
from sklearn.base import clone
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    f1_score,
    mean_absolute_error,
    r2_score,
    roc_auc_score,
    root_mean_squared_error,
)
from sklearn.model_selection import GroupKFold, KFold, StratifiedKFold, TimeSeriesSplit
from sklearn.preprocessing import StandardScaler, label_binarize

from veripattern.adapters.integrations import VeriPatternTabularPreprocessor
from veripattern.core.models import Modality, PatternDefinition
from veripattern.detectors.base import UnsupportedDetectorError
from veripattern.detectors.registry import DetectorRegistry
from veripattern.discovery.engine import PatternDiscoveryEngine
from veripattern.ingestion.engine import DatasetBundle, UniversalIngestionEngine
from veripattern.validation.engine import (
    benjamini_hochberg_adjust,
    bonferroni_adjust,
    holm_bonferroni_adjust,
)

METRIC_REGISTRY: dict[tuple[str, str], dict[str, Any]] = {
    ("accuracy", "classification"): {"direction": "higher_is_better", "averaging": "micro", "min_effect": 0.01, "eq_margin": 0.02},
    ("balanced_accuracy", "classification"): {"direction": "higher_is_better", "averaging": "macro_recall", "min_effect": 0.01, "eq_margin": 0.02},
    ("f1", "classification"): {"direction": "higher_is_better", "averaging": "binary_or_macro", "min_effect": 0.015, "eq_margin": 0.025},
    ("brier", "classification"): {"direction": "lower_is_better", "averaging": "mean_squared_prob_error", "min_effect": 0.01, "eq_margin": 0.02},
    ("roc_auc", "classification"): {"direction": "higher_is_better", "averaging": "binary_or_ovr_macro", "min_effect": 0.015, "eq_margin": 0.025},
    ("pr_auc", "classification"): {"direction": "higher_is_better", "averaging": "binary_or_ovr_macro", "min_effect": 0.015, "eq_margin": 0.025},
    ("r2", "regression"): {"direction": "higher_is_better", "averaging": "variance_weighted", "min_effect": 0.015, "eq_margin": 0.025},
    ("mae", "regression"): {"direction": "lower_is_better", "averaging": "uniform_mean", "min_effect": None, "eq_margin": None},
    ("rmse", "regression"): {"direction": "lower_is_better", "averaging": "root_mean_squared", "min_effect": None, "eq_margin": None},
}


class CompatibilityReport(BaseModel):
    """Pre-transfer structural, domain, and context compatibility check."""

    source_pattern_id: str
    target_domain: str
    target_modality: str
    domain_compatible: bool
    modality_compatible: bool
    structural_overlap_score: float
    warnings: list[str] = Field(default_factory=list)


class TransferExperimentReport(BaseModel):
    """Controlled experiment comparing target-domain baseline vs. pattern-assisted learning."""

    source_pattern_id: str
    target_domain: str
    task_type: str  # classification | regression
    metric_name: str
    metric_direction: str = "higher_is_better"
    averaging_strategy: str = "micro"
    cv_strategy: str = "stratified"
    fold_isolation_enforced: bool = True
    fold_local_discovery: bool = False
    evaluation_scope: str = "cross_dataset_transfer"
    timestamps_verified: bool = False
    preprocessor_consistent: bool = True
    skipped_folds_count: int = 0
    used_folds_count: int = 0
    outer_folds_attempted: int = 0
    outer_folds_succeeded: int = 0
    outer_folds_skipped: int = 0
    outer_folds_failed: int = 0
    folds_with_discovery: int = 0
    fold_pattern_ids: list[list[str]] = Field(default_factory=list)
    selected_fold_pattern_ids: list[str | None] = Field(default_factory=list)
    incomplete_reasons: list[str] = Field(default_factory=list)
    purge_samples: int = 0
    embargo_samples: int = 0
    purged_overlap_rows: int = 0
    embargoed_rows: int = 0
    label_window_verified: bool = False
    purge_embargo_rationale: str | None = None
    categorical_columns: list[str] = Field(default_factory=list)
    excluded_columns: dict[str, str] = Field(default_factory=dict)
    outer_fold_records: list[dict[str, Any]] = Field(default_factory=list)
    detector_used: str = "veripattern.detector.auto"
    estimator_used: str = "LogisticRegression"
    baseline_mean: float
    baseline_std: float
    pattern_assisted_mean: float | None = None
    pattern_assisted_std: float | None = None
    performance_delta: float | None = None
    normalized_delta: float = 0.0
    target_scale: float = 1.0
    delta_ci_lower: float | None = None
    delta_ci_upper: float | None = None
    p_value: float
    significance_test: str = "nadeau_bengio_corrected_t"
    pattern_feature_importance: float = 0.0
    extra_metrics: dict[str, float] = Field(default_factory=dict)
    verdict: str  # positive_transfer | negative_transfer | neutral | inconclusive
    negative_transfer_detected: bool
    explanation: str
    limitations: list[str] = Field(default_factory=list)
    reproducibility_seed: int = 42


class TransferCandidateEvaluation(BaseModel):
    """Per-candidate transfer summary inside a multi-pattern FDR batch evaluation."""

    pattern_id: str
    raw_p_value: float
    adjusted_p_value: float
    fdr_accepted: bool
    performance_delta: float
    cv_verdict: str
    accepted: bool
    rejection_reason: str | None = None
    report: TransferExperimentReport


class TransferBatchReport(BaseModel):
    """Batch transfer evaluation with family-wise FDR control, holdout verification, and full candidate registry."""

    target_domain: str
    task_type: str
    metric_name: str
    correction_method: str
    hypothesis_count: int
    holdout_fraction: float
    min_effect_margin: float | None = None
    accepted_pattern_ids: list[str] = Field(default_factory=list)
    rejected_pattern_ids: list[str] = Field(default_factory=list)
    candidate_results: list[TransferCandidateEvaluation] = Field(default_factory=list)
    selected_pattern_id: str | None = None
    holdout_report: TransferExperimentReport | None = None
    explanation: str = ""


class TransferabilityEngine:
    """
    Evaluates cross-project transferability using:
      - Universal Detector Registry for non-zero features across every PatternFamily
      - Inside-fold SimpleImputer (with missingness indicators) and scaling
      - Arbitrary user estimators / factories / Scikit-learn Pipelines
      - Walk-forward & purged/embargoed CV + validated metric registry (no silent metric fallback)
    """

    def __init__(self, detector_registry: DetectorRegistry | None = None) -> None:
        self.detectors = detector_registry or DetectorRegistry()

    def assess_compatibility(
        self, pattern: PatternDefinition, target_dataset: DatasetBundle
    ) -> CompatibilityReport:
        domain_compat = pattern.context.domain == target_dataset.domain
        mod_compat = pattern.context.modality == target_dataset.modality
        warnings: list[str] = []

        overlap = 0.0
        if isinstance(target_dataset.data, pd.DataFrame) and pattern.structure.attributes:
            cols = set(map(str, target_dataset.data.columns))
            attrs = set(pattern.structure.attributes)
            overlap = len(cols & attrs) / max(1, len(attrs))
        elif isinstance(target_dataset.data, np.ndarray) and pattern.representations.temporal:
            shape = pattern.representations.temporal.get("shape_vector", [])
            overlap = 1.0 if len(target_dataset.data) >= len(shape) else 0.0
        elif isinstance(target_dataset.data, list) and pattern.structure.sequences:
            vocab = {tok for seq in target_dataset.data if isinstance(seq, list) for tok in seq}
            pat_toks = set(pattern.structure.events)
            overlap = len(vocab & pat_toks) / max(1, len(pat_toks))

        if not domain_compat:
            warnings.append(f"Cross-domain transfer: '{pattern.context.domain}' -> '{target_dataset.domain}'.")
        if not mod_compat:
            warnings.append(f"Cross-modality transfer: '{pattern.context.modality.value}' -> '{target_dataset.modality.value}'.")
        if overlap < 0.5:
            warnings.append(f"Low structural overlap ({overlap:.2f}); high risk of negative transfer.")

        return CompatibilityReport(
            source_pattern_id=pattern.pattern_id,
            target_domain=target_dataset.domain,
            target_modality=target_dataset.modality.value,
            domain_compatible=domain_compat,
            modality_compatible=mod_compat,
            structural_overlap_score=round(overlap, 4),
            warnings=warnings,
        )

    @staticmethod
    def _validate_inputs(
        X: np.ndarray | pd.DataFrame,
        y: np.ndarray,
        is_clf: bool,
        groups: np.ndarray | None,
        n_splits: int,
    ) -> None:
        if isinstance(X, pd.DataFrame):
            num_sub = X.select_dtypes(include=[np.number]).to_numpy(dtype=float)
            if num_sub.size > 0 and np.isinf(num_sub).any():
                raise ValueError("X_target contains infinite values (NaNs are imputed cleanly inside folds).")
        else:
            if X.ndim != 2:
                raise ValueError(f"X_target must be 2D array (got shape {X.shape}).")
            if np.isinf(X).any():
                raise ValueError("X_target contains infinite values (NaNs are imputed cleanly inside folds).")
        if len(X) != len(y):
            raise ValueError(f"X_target ({len(X)}) and y_target ({len(y)}) must have identical length.")
        if len(X) < 6:
            raise ValueError(f"Transfer evaluation requires at least 6 samples (got {len(X)}).")
        if is_clf:
            if pd.isna(pd.Series(y)).any():
                raise ValueError("y_target contains missing/NaN values.")
        else:
            y_num = np.asarray(y, dtype=float)
            if not np.isfinite(y_num).all():
                raise ValueError("y_target contains NaN or infinite values.")
        if groups is not None:
            if len(groups) != len(y):
                raise ValueError("groups must match length of y_target.")
            if len(np.unique(groups)) < 2:
                raise ValueError("groups must contain at least 2 distinct groups.")
        if is_clf:
            classes, counts = np.unique(y, return_counts=True)
            if len(classes) < 2:
                raise ValueError("Classification transfer evaluation requires at least 2 classes in y_target.")
            if np.min(counts) < 2 and n_splits >= 2:
                raise ValueError("Each class must have at least 2 samples for CV evaluation.")

    @staticmethod
    def _resolve_task_is_clf(
        y: np.ndarray,
        task_type: Literal["auto", "classification", "regression"] = "auto",
        strict_task_type: bool = False,
    ) -> tuple[bool, list[str]]:
        warns: list[str] = []
        if task_type == "classification":
            return True, warns
        if task_type == "regression":
            return False, warns
        unique_y = np.unique(y)
        is_int_like = y.dtype.kind in ("i", "u") or (
            y.dtype.kind == "f" and np.all(np.isfinite(y)) and np.all(np.equal(np.mod(np.asarray(unique_y, dtype=float), 1), 0))
        )
        if strict_task_type and is_int_like and len(unique_y) >= 3:
            raise ValueError(
                f"Ambiguous integer-valued target ({len(unique_y)} unique values) in strict mode; "
                "specify task='classification' or task='regression' explicitly."
            )
        is_clf = y.dtype.kind in ("U", "S", "O", "b") or (len(unique_y) <= 10 and is_int_like)
        if is_int_like and 3 <= len(unique_y) <= 10:
            warns.append(
                f"task='auto' inferred 'classification' for {len(unique_y)} unique integer target values; pass explicit task='regression' if continuous counts."
            )
        return is_clf, warns

    @staticmethod
    def _build_splits_with_meta(
        X: np.ndarray | pd.DataFrame,
        y: np.ndarray,
        *,
        is_clf: bool,
        groups: np.ndarray | None,
        cv_strategy: str,
        n_splits: int,
        purge_samples: int,
        embargo_samples: int,
        seed: int,
        timestamps: Any | None = None,
        label_end_times: Any | None = None,
        embargo_pct: float = 0.0,
        max_train_size: int | None = None,
        require_timestamps: bool = False,
        group_timestamps: bool = True,
        sort_timestamps: bool = False,
    ) -> tuple[list[tuple[np.ndarray, np.ndarray]], str, dict[str, Any]]:
        if purge_samples < 0 or embargo_samples < 0 or embargo_pct < 0.0:
            raise ValueError("purge_samples, embargo_samples, and embargo_pct must be non-negative.")
        k_folds = min(n_splits, max(2, len(y) // 4))
        strategy = cv_strategy
        if strategy == "auto":
            if timestamps is not None and groups is not None:
                strategy = "panel_walk_forward"
            elif timestamps is not None:
                strategy = "walk_forward"
            elif groups is not None:
                strategy = "group"
            elif is_clf:
                strategy = "stratified"
            else:
                strategy = "kfold"

        ts_meta: dict[str, Any] = {
            "timestamps_verified": False,
            "warnings": [],
            "skipped_folds_count": 0,
            "irregular_timestamps": False,
            "purged_overlap_rows": 0,
            "embargoed_rows": 0,
            "purge_samples": int(purge_samples),
            "embargo_samples": int(embargo_samples),
            "label_window_verified": False,
            "purge_embargo_rationale": None,
            "sorted_by_timestamp": False,
            "row_order_map_applied": False,
        }
        splits: list[tuple[np.ndarray, np.ndarray]] = []
        skipped_folds = 0
        if strategy in ("walk_forward", "purged_walk_forward", "sliding_walk_forward", "panel_walk_forward", "grouped_walk_forward"):
            ts_series: pd.Series | None = None
            end_series: pd.Series | None = None
            order_map: np.ndarray | None = None
            y_work = y
            groups_work = groups
            if timestamps is not None:
                ts_series = pd.to_datetime(pd.Series(timestamps), errors="coerce").reset_index(drop=True)
                if len(ts_series) != len(y):
                    raise ValueError(f"timestamps length ({len(ts_series)}) must match y_target ({len(y)}).")
                if ts_series.isna().any():
                    raise ValueError("Temporal CV blocked: timestamps contain invalid or missing values.")
                if not ts_series.is_monotonic_increasing:
                    if not sort_timestamps:
                        raise ValueError(
                            "Temporal CV blocked: timestamps are not monotonically sorted in chronological order."
                        )
                    order_map = np.argsort(ts_series.to_numpy(), kind="mergesort")
                    ts_series = ts_series.iloc[order_map].reset_index(drop=True)
                    y_work = y[order_map]
                    groups_work = groups[order_map] if groups is not None else None
                    ts_meta["sorted_by_timestamp"] = True
                    ts_meta["row_order_map_applied"] = True
                    ts_meta["warnings"].append(
                        "Input records were sorted chronologically by timestamp while preserving original row indices in CV splits."
                    )
                ts_meta["timestamps_verified"] = True
                dt_secs = ts_series.diff().dropna().dt.total_seconds().to_numpy(dtype=float)
                pos_dt = dt_secs[dt_secs > 0]
                if len(pos_dt) >= 3 and float(np.median(pos_dt)) > 0 and float(np.std(pos_dt) / np.median(pos_dt)) > 0.15:
                    ts_meta["irregular_timestamps"] = True
                    ts_meta["warnings"].append(
                        "Irregular timestamp intervals detected; ensure label/purge windows reflect elapsed time."
                    )
                if ts_series.duplicated().any() and strategy not in ("panel_walk_forward", "grouped_walk_forward"):
                    ts_meta["warnings"].append(
                        "Duplicate timestamps detected; boundary rows sharing timestamps with test fold are excluded from train."
                    )
            elif require_timestamps:
                raise ValueError(
                    "Temporal CV blocked: require_timestamps=True demands explicit monotonically sorted timestamps."
                )
            else:
                ts_meta["warnings"].append(
                    "Chronological order assumed from row indices (supply `timestamps=...` for strict timestamp integrity)."
                )

            if label_end_times is not None:
                end_series = pd.to_datetime(pd.Series(label_end_times), errors="coerce").reset_index(drop=True)
                if order_map is not None:
                    end_series = end_series.iloc[order_map].reset_index(drop=True)
                if len(end_series) != len(y) or end_series.isna().any():
                    raise ValueError("label_end_times must match sample length and contain valid timestamps.")
                if ts_series is not None and bool((end_series < ts_series).any()):
                    raise ValueError("label_end_times contains end times earlier than observation start timestamps.")
                if ts_series is not None:
                    ts_meta["label_window_verified"] = True
            else:
                if strategy == "purged_walk_forward":
                    ts_meta["warnings"].append(
                        "label_end_times unavailable; sample-count purge/embargo applied without verified outcome end timestamps."
                    )

            gap = purge_samples if strategy in ("purged_walk_forward", "panel_walk_forward", "grouped_walk_forward") or purge_samples > 0 else 0
            emb = embargo_samples if strategy in ("purged_walk_forward", "panel_walk_forward", "grouped_walk_forward") or embargo_samples > 0 else 0
            if embargo_pct > 0.0:
                emb = max(emb, round(len(y) * float(embargo_pct)))
            ts_meta["purge_samples"] = int(gap)
            ts_meta["embargo_samples"] = int(emb)
            ts_meta["purge_embargo_rationale"] = (
                f"strategy={strategy}, purge_samples={gap}, embargo_samples={emb}, label_window_verified={ts_meta['label_window_verified']}"
            )

            raw_candidates: list[tuple[np.ndarray, np.ndarray]] = []
            if strategy == "grouped_walk_forward" and ts_series is not None and groups_work is not None:
                unique_grps = np.unique(groups_work)
                if len(unique_grps) < 2:
                    raise ValueError("grouped_walk_forward requires at least 2 distinct groups.")
                g_folds = min(k_folds, len(unique_grps))
                g_splitter = GroupKFold(n_splits=g_folds)
                ts_np = ts_series.to_numpy()
                unique_ts_sorted = pd.Index(ts_series.drop_duplicates().sort_values())
                split_cut_idx = max(1, len(unique_ts_sorted) // 2)
                cutoff_ts = unique_ts_sorted[split_cut_idx]
                for tr_g_idx, te_g_idx in g_splitter.split(np.arange(len(y_work)), y_work, groups=groups_work):
                    te_after = te_g_idx[ts_np[te_g_idx] >= cutoff_ts]
                    if len(te_after) == 0:
                        te_after = te_g_idx
                    t_te_min = ts_np[te_after].min()
                    tr_before = tr_g_idx[ts_np[tr_g_idx] < t_te_min]
                    if gap > 0 and len(tr_before) > gap:
                        tr_before = tr_before[:-gap]
                    if emb > 0 and len(tr_before) > emb + 1:
                        tr_before = tr_before[:-emb]
                    raw_candidates.append((tr_before, te_after))
            elif strategy == "panel_walk_forward" and ts_series is not None:
                unique_ts = pd.Index(ts_series.drop_duplicates().sort_values())
                if len(unique_ts) < 4:
                    raise ValueError("panel_walk_forward requires at least 4 distinct chronological timestamps across panel observations.")
                n_ts_folds = min(k_folds, max(2, len(unique_ts) // 2))
                ts_splitter = TimeSeriesSplit(n_splits=n_ts_folds, max_train_size=max_train_size)
                ts_np = ts_series.to_numpy()
                for tr_t_idx, te_t_idx in ts_splitter.split(np.arange(len(unique_ts))):
                    if gap > 0 and len(tr_t_idx) > gap:
                        ts_meta["purged_overlap_rows"] += int(np.isin(ts_np, unique_ts[tr_t_idx[-gap:]]).sum())
                        tr_t_idx = tr_t_idx[:-gap]
                    elif gap > 0 and len(tr_t_idx) <= gap:
                        skipped_folds += 1
                        continue
                    if emb > 0 and len(tr_t_idx) > emb + 1:
                        ts_meta["embargoed_rows"] += int(np.isin(ts_np, unique_ts[tr_t_idx[-emb:]]).sum())
                        tr_t_idx = tr_t_idx[:-emb]
                    tr_idx = np.where(np.isin(ts_np, unique_ts[tr_t_idx]))[0]
                    te_idx = np.where(np.isin(ts_np, unique_ts[te_t_idx]))[0]
                    raw_candidates.append((tr_idx, te_idx))
            else:
                max_tr = (
                    (max_train_size or max(4, len(y) // (min(k_folds, max(2, len(y) - 2)) + 1)))
                    if strategy == "sliding_walk_forward"
                    else max_train_size
                )
                ts_cv = TimeSeriesSplit(
                    n_splits=min(k_folds, max(2, len(y) - 2)),
                    max_train_size=max_tr,
                )
                for tr, te in ts_cv.split(np.arange(len(y_work))):
                    if gap > 0:
                        cutoff = int(te[0]) - gap
                        before_len = len(tr)
                        tr = tr[tr < cutoff]
                        ts_meta["purged_overlap_rows"] += before_len - len(tr)
                    if emb > 0 and len(tr) > emb + 2:
                        ts_meta["embargoed_rows"] += emb
                        tr = tr[:-emb]
                    raw_candidates.append((tr, te))

            for tr, te in raw_candidates:
                if end_series is not None and ts_series is not None and len(tr) > 0 and len(te) > 0:
                    t_te_min = ts_series.iloc[te].min()
                    t_te_max = end_series.iloc[te].max()
                    non_overlap = (end_series.iloc[tr] < t_te_min).to_numpy() | (ts_series.iloc[tr] > t_te_max).to_numpy()
                    purged_n = int((~non_overlap).sum())
                    ts_meta["purged_overlap_rows"] += purged_n
                    tr = tr[non_overlap]
                if ts_series is not None and group_timestamps and strategy != "panel_walk_forward" and len(tr) > 0 and len(te) > 0:
                    test_ts = set(ts_series.iloc[te].tolist())
                    ts_mask = ~ts_series.iloc[tr].isin(test_ts).to_numpy()
                    tr = tr[ts_mask]
                if groups_work is not None and strategy != "panel_walk_forward" and len(tr) > 0:
                    test_groups = set(groups_work[te].tolist())
                    mask = np.asarray([g not in test_groups for g in groups_work[tr]], dtype=bool)
                    tr = tr[mask]
                if len(tr) >= 2 and len(te) >= 1 and (not is_clf or len(np.unique(y_work[tr])) >= 2):
                    if order_map is not None:
                        splits.append((order_map[tr], order_map[te]))
                    else:
                        splits.append((tr, te))
                else:
                    skipped_folds += 1
            if skipped_folds > 0:
                ts_meta["skipped_folds_count"] = skipped_folds
                ts_meta["warnings"].append(
                    f"Skipped {skipped_folds} temporal CV fold(s) that violated minimum size/class/group/boundary constraints after isolation."
                )
        elif strategy == "group":
            if groups is None:
                raise ValueError("cv_strategy='group' requires non-None groups array.")
            g_cv = GroupKFold(n_splits=min(k_folds, len(np.unique(groups))))
            splits = [(tr, te) for tr, te in g_cv.split(X, y, groups=groups)]
        elif strategy == "stratified":
            _, counts = np.unique(y, return_counts=True)
            sk_folds = max(2, min(k_folds, int(np.min(counts))))
            s_cv = StratifiedKFold(n_splits=sk_folds, shuffle=True, random_state=seed)
            splits = [(tr, te) for tr, te in s_cv.split(X, y)]
        else:
            k_cv = KFold(n_splits=k_folds, shuffle=True, random_state=seed)
            splits = [(tr, te) for tr, te in k_cv.split(X)]

        if not splits:
            raise ValueError(f"CV strategy '{strategy}' produced 0 valid splits after purging/embargo.")
        return splits, strategy, ts_meta

    @staticmethod
    def _build_splits(
        X: np.ndarray,
        y: np.ndarray,
        *,
        is_clf: bool,
        groups: np.ndarray | None,
        cv_strategy: str,
        n_splits: int,
        purge_samples: int,
        embargo_samples: int,
        seed: int,
        timestamps: Any | None = None,
        label_end_times: Any | None = None,
        max_train_size: int | None = None,
        require_timestamps: bool = False,
        group_timestamps: bool = True,
        sort_timestamps: bool = False,
    ) -> tuple[list[tuple[np.ndarray, np.ndarray]], str]:
        splits, strategy, _ = TransferabilityEngine._build_splits_with_meta(
            X,
            y,
            is_clf=is_clf,
            groups=groups,
            cv_strategy=cv_strategy,
            n_splits=n_splits,
            purge_samples=purge_samples,
            embargo_samples=embargo_samples,
            seed=seed,
            timestamps=timestamps,
            label_end_times=label_end_times,
            max_train_size=max_train_size,
            require_timestamps=require_timestamps,
            group_timestamps=group_timestamps,
            sort_timestamps=sort_timestamps,
        )
        return splits, strategy

    def _compute_fold_feature(
        self,
        X_tr: np.ndarray,
        y_tr: np.ndarray,
        X_te: np.ndarray,
        pattern: PatternDefinition,
        pattern_feature_fn: Any,
        pattern_feature_transformer: Any,
        detector: Any,
    ) -> tuple[np.ndarray, np.ndarray, str]:
        """Compute pattern features STRICTLY inside each fold."""
        if pattern_feature_transformer is not None:
            try:
                tr = clone(pattern_feature_transformer)
            except (TypeError, AttributeError):
                tr = copy.deepcopy(pattern_feature_transformer)
            f_tr = np.asarray(tr.fit_transform(X_tr, y_tr), dtype=float).reshape(len(X_tr), -1)
            f_te = np.asarray(tr.transform(X_te), dtype=float).reshape(len(X_te), -1)
            return f_tr, f_te, type(pattern_feature_transformer).__name__

        if pattern_feature_fn is not None:
            if hasattr(pattern_feature_fn, "fit") and hasattr(pattern_feature_fn, "transform"):
                try:
                    tr = clone(pattern_feature_fn)
                except (TypeError, AttributeError):
                    tr = copy.deepcopy(pattern_feature_fn)
                tr.fit(X_tr, y_tr)
                f_tr = np.asarray(tr.transform(X_tr), dtype=float).reshape(len(X_tr), -1)
                f_te = np.asarray(tr.transform(X_te), dtype=float).reshape(len(X_te), -1)
                return f_tr, f_te, type(pattern_feature_fn).__name__
            f_tr = np.asarray(pattern_feature_fn(X_tr, pattern), dtype=float).reshape(len(X_tr), -1)
            f_te = np.asarray(pattern_feature_fn(X_te, pattern), dtype=float).reshape(len(X_te), -1)
            return f_tr, f_te, getattr(pattern_feature_fn, "__name__", "custom_feature_fn")

        det = copy.deepcopy(detector) if detector is not None else copy.deepcopy(self.detectors.resolve(pattern))
        det.fit(pattern, X_tr, y_tr)
        f_tr = np.asarray(det.transform(pattern, X_tr), dtype=float).reshape(len(X_tr), -1)
        f_te = np.asarray(det.transform(pattern, X_te), dtype=float).reshape(len(X_te), -1)
        return f_tr, f_te, det.detector_name

    @staticmethod
    def _build_estimator(estimator: Any, estimator_factory: Any, is_clf: bool, seed: int) -> Any:
        if estimator is not None:
            try:
                return clone(estimator)
            except (TypeError, AttributeError):
                return copy.deepcopy(estimator)
        if estimator_factory is not None:
            return estimator_factory(is_clf, seed)
        return LogisticRegression(max_iter=500, random_state=seed) if is_clf else Ridge(alpha=1.0)

    @staticmethod
    def _score_predictions(
        metric_name: str,
        y_true: np.ndarray,
        y_pred: np.ndarray,
        y_prob: np.ndarray | None,
        classes: np.ndarray | None,
        is_clf: bool,
    ) -> float:
        if is_clf:
            uniq = np.unique(y_true)
            binary = len(uniq) == 2 and (classes is None or len(classes) == 2)
            if metric_name == "accuracy":
                return float(accuracy_score(y_true, y_pred))
            if metric_name == "balanced_accuracy":
                return float(balanced_accuracy_score(y_true, y_pred))
            if metric_name == "f1":
                return float(f1_score(y_true, y_pred, average="binary" if binary else "macro", zero_division=0))
            if metric_name == "brier":
                if y_prob is None:
                    raise ValueError("Metric 'brier' requires estimator.predict_proba().")
                if binary:
                    return float(brier_score_loss(y_true == (classes[1] if classes is not None else 1), y_prob[:, 1]))
                if classes is None:
                    raise ValueError("Class labels required for multiclass 'brier' scoring.")
                Y_bin = label_binarize(y_true, classes=classes)
                return float(np.mean(np.sum((y_prob - Y_bin) ** 2, axis=1) / len(classes)))
            if metric_name == "pr_auc":
                if y_prob is None:
                    raise ValueError("Metric 'pr_auc' requires estimator.predict_proba().")
                if binary:
                    return float(average_precision_score(y_true == (classes[1] if classes is not None else 1), y_prob[:, 1]))
                if classes is None:
                    raise ValueError("Class labels required for multiclass 'pr_auc' scoring.")
                Y_bin = label_binarize(y_true, classes=classes)
                return float(average_precision_score(Y_bin, y_prob, average="macro"))
            if metric_name == "roc_auc":
                if y_prob is None:
                    raise ValueError("Metric 'roc_auc' requires estimator.predict_proba().")
                if binary:
                    return float(roc_auc_score(y_true == (classes[1] if classes is not None else 1), y_prob[:, 1]))
                return float(roc_auc_score(y_true, y_prob, multi_class="ovr"))
            raise ValueError(f"Unsupported classification metric '{metric_name}'.")

        if metric_name == "r2":
            return float(r2_score(y_true, y_pred))
        if metric_name == "mae":
            return float(mean_absolute_error(y_true, y_pred))
        if metric_name == "rmse":
            return float(root_mean_squared_error(y_true, y_pred))
        raise ValueError(f"Unsupported regression metric '{metric_name}'.")

    def evaluate_transfer(
        self,
        pattern: PatternDefinition,
        X_target: np.ndarray | pd.DataFrame,
        y_target: np.ndarray,
        *,
        target_domain: str = "target",
        task_type: Literal["auto", "classification", "regression"] = "auto",
        strict_task_type: bool = False,
        cv_strategy: Literal[
            "auto",
            "stratified",
            "kfold",
            "group",
            "walk_forward",
            "purged_walk_forward",
            "sliding_walk_forward",
            "panel_walk_forward",
        ] = "auto",
        eval_metric: str = "auto",
        feature_indices: list[int] | None = None,
        groups: np.ndarray | None = None,
        timestamps: Any | None = None,
        label_end_times: Any | None = None,
        max_train_size: int | None = None,
        require_timestamps: bool = False,
        group_timestamps: bool = True,
        sort_timestamps: bool = False,
        detector: Any = None,
        target_schema: dict[str, Any] | None = None,
        pattern_feature_fn: Any = None,
        pattern_feature_transformer: Any = None,
        estimator: Any = None,
        estimator_factory: Any = None,
        n_splits: int = 5,
        purge_samples: int = 0,
        embargo_samples: int = 0,
        alpha: float = 0.05,
        min_effect_margin: float | None = None,
        equivalence_margin: float | None = None,
        seed: int = 42,
    ) -> TransferExperimentReport:
        """Run a fold-isolated transfer experiment with validated metrics and arbitrary estimator support."""
        if target_schema is not None and pattern_feature_fn is None and pattern_feature_transformer is None:
            det_check = detector or self.detectors.resolve(pattern)
            ok, issues = det_check.is_compatible(pattern, target_schema)
            if not ok:
                raise ValueError(f"Detector compatibility check failed before transfer execution: {'; '.join(issues)}")

        eff_timestamps = timestamps
        df_raw: pd.DataFrame | None = None
        cat_cols: list[str] = []
        excluded_cols: dict[str, str] = {}
        if isinstance(X_target, pd.DataFrame):
            df_raw = X_target.copy()
            if eff_timestamps is None:
                dt_cols = [c for c in df_raw.columns if pd.api.types.is_datetime64_any_dtype(df_raw[c])]
                if dt_cols:
                    eff_timestamps = df_raw[dt_cols[0]]
            num_df = df_raw.select_dtypes(include=[np.number])
            X = num_df.to_numpy(dtype=float) if not num_df.empty else np.zeros((len(df_raw), 0), dtype=float)
            probe_prep = VeriPatternTabularPreprocessor(scale=False)
            _, cat_cols, excluded_cols = probe_prep._split_df_columns(df_raw)
        else:
            X = np.asarray(X_target, dtype=float)
        y = np.asarray(y_target)
        limitations: list[str] = []
        if excluded_cols:
            limitations.append(f"Excluded non-modeled columns: {excluded_cols}")

        if strict_task_type and task_type == "auto":
            raise ValueError("strict_task_type=True requires explicit task_type='classification' or 'regression'.")

        is_clf, task_warns = self._resolve_task_is_clf(y, task_type=task_type, strict_task_type=strict_task_type)
        limitations.extend(task_warns)

        task_str = "classification" if is_clf else "regression"
        metric_name = ("accuracy" if is_clf else "r2") if eval_metric == "auto" else eval_metric
        reg_entry = METRIC_REGISTRY.get((metric_name, task_str))
        if reg_entry is None:
            valid_for_task = [m for (m, t) in METRIC_REGISTRY if t == task_str]
            raise ValueError(
                f"Metric '{metric_name}' is invalid for task '{task_str}'. Supported: {valid_for_task}"
            )

        self._validate_inputs(df_raw if df_raw is not None else X, y, is_clf, groups, n_splits)

        direction = reg_entry["direction"]
        lower_is_better = direction == "lower_is_better"
        target_scale = float(np.std(np.asarray(y, dtype=float))) if not is_clf else 1.0
        target_scale = max(1e-8, target_scale)

        eff_margin = (
            float(min_effect_margin)
            if min_effect_margin is not None
            else (0.02 * target_scale if reg_entry["min_effect"] is None else float(reg_entry["min_effect"]))
        )
        eq_margin = (
            float(equivalence_margin)
            if equivalence_margin is not None
            else (0.04 * target_scale if reg_entry["eq_margin"] is None else float(reg_entry["eq_margin"]))
        )

        splits, used_strategy, ts_meta = self._build_splits_with_meta(
            df_raw if df_raw is not None else X,
            y,
            is_clf=is_clf,
            groups=groups,
            cv_strategy=cv_strategy,
            n_splits=n_splits,
            purge_samples=purge_samples,
            embargo_samples=embargo_samples,
            seed=seed,
            timestamps=eff_timestamps,
            label_end_times=label_end_times,
            max_train_size=max_train_size,
            require_timestamps=require_timestamps,
            group_timestamps=group_timestamps,
            sort_timestamps=sort_timestamps,
        )
        limitations.extend(ts_meta.get("warnings", []))

        base_scores: list[float] = []
        aug_scores: list[float] = []
        bal_base: list[float] = []
        bal_aug: list[float] = []
        pr_aucs_base: list[float] = []
        pr_aucs_aug: list[float] = []
        briers_base: list[float] = []
        briers_aug: list[float] = []
        mae_base: list[float] = []
        mae_aug: list[float] = []
        rmse_base: list[float] = []
        rmse_aug: list[float] = []
        train_test_ratios: list[float] = []
        imp_drops: list[float] = []

        binary_clf = is_clf and len(np.unique(y)) == 2
        X_mapped = X[:, feature_indices] if (feature_indices and X.shape[1] > 0) else X
        detector_used = "veripattern.detector"
        estimator_used = "LogisticRegression" if is_clf else "Ridge"

        for train_idx, test_idx in splits:
            train_test_ratios.append(len(test_idx) / max(1, len(train_idx)))

            if df_raw is not None and cat_cols:
                fold_prep = VeriPatternTabularPreprocessor(scale=False, add_missing_indicators=True)
                X_tr_clean = fold_prep.fit_transform(df_raw.iloc[train_idx])
                X_te_clean = fold_prep.transform(df_raw.iloc[test_idx])
                if X_mapped.shape[1] > 0:
                    imp_map = SimpleImputer(strategy="median", add_indicator=False, keep_empty_features=True)
                    X_map_tr = np.nan_to_num(imp_map.fit_transform(X_mapped[train_idx]), nan=0.0)
                    X_map_te = np.nan_to_num(imp_map.transform(X_mapped[test_idx]), nan=0.0)
                else:
                    X_map_tr = X_tr_clean
                    X_map_te = X_te_clean
            else:
                # 1. Fit tabular missing-value imputation STRICTLY inside each fold identically for model and detector
                has_nan = bool(np.isnan(X[train_idx]).any() or np.isnan(X[test_idx]).any())
                if has_nan:
                    imp = SimpleImputer(strategy="median", add_indicator=True, keep_empty_features=True)
                    X_tr_clean = imp.fit_transform(X[train_idx])
                    X_te_clean = imp.transform(X[test_idx])
                    imp_map = SimpleImputer(strategy="median", add_indicator=False, keep_empty_features=True)
                    X_map_tr = np.nan_to_num(imp_map.fit_transform(X_mapped[train_idx]), nan=0.0)
                    X_map_te = np.nan_to_num(imp_map.transform(X_mapped[test_idx]), nan=0.0)
                else:
                    X_tr_clean = X[train_idx]
                    X_te_clean = X[test_idx]
                    X_map_tr = X_mapped[train_idx]
                    X_map_te = X_mapped[test_idx]

            # 2. Compute pattern features inside each fold using Universal Detector or user callback
            f_tr, f_te, detector_used = self._compute_fold_feature(
                X_map_tr,
                y[train_idx],
                X_map_te,
                pattern,
                pattern_feature_fn,
                pattern_feature_transformer,
                detector,
            )
            f_tr = np.nan_to_num(f_tr, nan=0.0)
            f_te = np.nan_to_num(f_te, nan=0.0)

            Xa_tr_raw = np.hstack([X_tr_clean, f_tr])
            Xa_te_raw = np.hstack([X_te_clean, f_te])

            scaler_b = StandardScaler()
            Xb_tr = scaler_b.fit_transform(X_tr_clean)
            Xb_te = scaler_b.transform(X_te_clean)

            scaler_a = StandardScaler()
            Xa_tr = scaler_a.fit_transform(Xa_tr_raw)
            Xa_te = scaler_a.transform(Xa_te_raw)

            mb = self._build_estimator(estimator, estimator_factory, is_clf, seed)
            ma = self._build_estimator(estimator, estimator_factory, is_clf, seed)
            estimator_used = type(mb).__name__

            mb.fit(Xb_tr, y[train_idx])
            ma.fit(Xa_tr, y[train_idx])
            pred_b = mb.predict(Xb_te)
            pred_a = ma.predict(Xa_te)
            prob_b = mb.predict_proba(Xb_te) if (is_clf and hasattr(mb, "predict_proba")) else None
            prob_a = ma.predict_proba(Xa_te) if (is_clf and hasattr(ma, "predict_proba")) else None
            classes = getattr(ma, "classes_", None)

            sc_b = self._score_predictions(metric_name, y[test_idx], pred_b, prob_b, classes, is_clf)
            sc_a = self._score_predictions(metric_name, y[test_idx], pred_a, prob_a, classes, is_clf)
            base_scores.append(sc_b)
            aug_scores.append(sc_a)

            # Quick fold-level permutation importance of augmented pattern feature columns
            rng_perm = np.random.default_rng(seed + len(base_scores))
            n_base_cols = Xb_tr.shape[1]
            Xa_perm = Xa_te.copy()
            for c_idx in range(n_base_cols, Xa_te.shape[1]):
                Xa_perm[:, c_idx] = rng_perm.permutation(Xa_perm[:, c_idx])
            pred_p = ma.predict(Xa_perm)
            prob_p = ma.predict_proba(Xa_perm) if (is_clf and hasattr(ma, "predict_proba")) else None
            sc_p = self._score_predictions(metric_name, y[test_idx], pred_p, prob_p, classes, is_clf)
            drop = (sc_p - sc_a) if lower_is_better else (sc_a - sc_p)
            imp_drops.append(max(0.0, float(drop)))

            if is_clf:
                if len(np.unique(y[test_idx])) >= 2:
                    bal_base.append(float(balanced_accuracy_score(y[test_idx], pred_b)))
                    bal_aug.append(float(balanced_accuracy_score(y[test_idx], pred_a)))
                if (
                    binary_clf
                    and prob_b is not None
                    and prob_a is not None
                    and classes is not None
                    and len(np.unique(y[test_idx])) >= 2
                ):
                    pos_cls = classes[1]
                    pr_aucs_base.append(float(average_precision_score(y[test_idx] == pos_cls, prob_b[:, 1])))
                    pr_aucs_aug.append(float(average_precision_score(y[test_idx] == pos_cls, prob_a[:, 1])))
                    briers_base.append(float(brier_score_loss(y[test_idx] == pos_cls, prob_b[:, 1])))
                    briers_aug.append(float(brier_score_loss(y[test_idx] == pos_cls, prob_a[:, 1])))
            else:
                mae_base.append(float(mean_absolute_error(y[test_idx], pred_b)))
                mae_aug.append(float(mean_absolute_error(y[test_idx], pred_a)))
                rmse_base.append(float(root_mean_squared_error(y[test_idx], pred_b)))
                rmse_aug.append(float(root_mean_squared_error(y[test_idx], pred_a)))

        return self._summarize_paired_folds(
            source_pattern_id=pattern.pattern_id,
            target_domain=target_domain,
            task_str=task_str,
            metric_name=metric_name,
            reg_entry=reg_entry,
            used_strategy=used_strategy,
            fold_local_discovery=False,
            evaluation_scope="cross_dataset_transfer",
            ts_meta=ts_meta,
            categorical_columns=cat_cols,
            excluded_columns=excluded_cols,
            outer_fold_records=[],
            detector_used=detector_used,
            estimator_used=estimator_used,
            is_clf=is_clf,
            lower_is_better=lower_is_better,
            target_scale=target_scale,
            eff_margin=eff_margin,
            eq_margin=eq_margin,
            alpha=alpha,
            base_scores=base_scores,
            aug_scores=aug_scores,
            bal_base=bal_base,
            bal_aug=bal_aug,
            pr_aucs_base=pr_aucs_base,
            pr_aucs_aug=pr_aucs_aug,
            briers_base=briers_base,
            briers_aug=briers_aug,
            mae_base=mae_base,
            mae_aug=mae_aug,
            rmse_base=rmse_base,
            rmse_aug=rmse_aug,
            train_test_ratios=train_test_ratios,
            imp_drops=imp_drops,
            limitations=limitations,
            seed=seed,
        )

    def _summarize_paired_folds(
        self,
        *,
        source_pattern_id: str,
        target_domain: str,
        task_str: str,
        metric_name: str,
        reg_entry: dict[str, Any],
        used_strategy: str,
        fold_local_discovery: bool,
        evaluation_scope: str,
        ts_meta: dict[str, Any],
        categorical_columns: list[str],
        excluded_columns: dict[str, str],
        outer_fold_records: list[dict[str, Any]],
        detector_used: str,
        estimator_used: str,
        is_clf: bool,
        lower_is_better: bool,
        target_scale: float,
        eff_margin: float,
        eq_margin: float,
        alpha: float,
        base_scores: list[float],
        aug_scores: list[float],
        bal_base: list[float],
        bal_aug: list[float],
        pr_aucs_base: list[float],
        pr_aucs_aug: list[float],
        briers_base: list[float],
        briers_aug: list[float],
        mae_base: list[float],
        mae_aug: list[float],
        rmse_base: list[float],
        rmse_aug: list[float],
        train_test_ratios: list[float],
        imp_drops: list[float],
        limitations: list[str],
        seed: int,
        no_compatible_pattern: bool = False,
    ) -> TransferExperimentReport:
        b_mean = float(np.mean(base_scores))
        b_std = float(np.std(base_scores))

        if no_compatible_pattern:
            extra_ncp: dict[str, float] = {}
            if is_clf and bal_base:
                extra_ncp["baseline_balanced_accuracy"] = round(float(np.mean(bal_base)), 4)
            if pr_aucs_base:
                extra_ncp["baseline_pr_auc"] = round(float(np.mean(pr_aucs_base)), 4)
                extra_ncp["baseline_brier"] = round(float(np.mean(briers_base)), 4)
            if mae_base:
                extra_ncp["baseline_mae"] = round(float(np.mean(mae_base)), 4)
                extra_ncp["baseline_rmse"] = round(float(np.mean(rmse_base)), 4)
            return TransferExperimentReport(
                source_pattern_id=source_pattern_id,
                target_domain=target_domain,
                task_type=task_str,
                metric_name=metric_name,
                metric_direction=reg_entry["direction"],
                averaging_strategy=reg_entry["averaging"],
                cv_strategy=used_strategy,
                fold_isolation_enforced=True,
                fold_local_discovery=fold_local_discovery,
                evaluation_scope=evaluation_scope,
                timestamps_verified=bool(ts_meta.get("timestamps_verified", False)),
                preprocessor_consistent=True,
                skipped_folds_count=int(ts_meta.get("skipped_folds_count", 0)),
                used_folds_count=len(base_scores),
                outer_folds_attempted=int(ts_meta.get("outer_folds_attempted", len(outer_fold_records) + int(ts_meta.get("skipped_folds_count", 0)))),
                outer_folds_succeeded=len(base_scores),
                outer_folds_skipped=int(ts_meta.get("skipped_folds_count", 0)),
                outer_folds_failed=int(ts_meta.get("outer_folds_failed", 0)),
                folds_with_discovery=int(ts_meta.get("folds_with_discovery", 0)),
                fold_pattern_ids=[list(r.get("discovered_pattern_ids", [])) for r in outer_fold_records],
                selected_fold_pattern_ids=[r.get("selected_pattern_id") for r in outer_fold_records],
                incomplete_reasons=list(ts_meta.get("incomplete_reasons", [])),
                purge_samples=int(ts_meta.get("purge_samples", 0)),
                embargo_samples=int(ts_meta.get("embargo_samples", 0)),
                purged_overlap_rows=int(ts_meta.get("purged_overlap_rows", 0)),
                embargoed_rows=int(ts_meta.get("embargoed_rows", 0)),
                label_window_verified=bool(ts_meta.get("label_window_verified", False)),
                purge_embargo_rationale=ts_meta.get("purge_embargo_rationale"),
                categorical_columns=categorical_columns,
                excluded_columns=excluded_columns if isinstance(excluded_columns, dict) else {},
                outer_fold_records=outer_fold_records,
                detector_used="none",
                estimator_used=estimator_used,
                baseline_mean=round(b_mean, 4),
                baseline_std=round(b_std, 4),
                pattern_assisted_mean=None,
                pattern_assisted_std=None,
                performance_delta=None,
                normalized_delta=0.0,
                target_scale=round(target_scale, 4),
                delta_ci_lower=None,
                delta_ci_upper=None,
                p_value=1.0,
                pattern_feature_importance=0.0,
                extra_metrics=extra_ncp,
                verdict="NO_COMPATIBLE_PATTERN",
                negative_transfer_detected=False,
                explanation=f"[{evaluation_scope}] Baseline {metric_name}={b_mean:.4f}; NO_COMPATIBLE_PATTERN discovered across folds (assisted score omitted).",
                limitations=limitations,
                reproducibility_seed=seed,
            )

        a_mean = float(np.mean(aug_scores))
        a_std = float(np.std(aug_scores))

        # Positive delta ALWAYS means pattern-assisted beat baseline
        diffs = (
            np.asarray(base_scores) - np.asarray(aug_scores)
            if lower_is_better
            else np.asarray(aug_scores) - np.asarray(base_scores)
        )
        delta = float(np.mean(diffs))
        norm_delta = round(delta / max(1e-8, target_scale), 4)

        k = len(diffs)
        ci_lo: float | None = None
        ci_hi: float | None = None
        if k >= 2 and float(np.var(diffs, ddof=1)) > 1e-12:
            ratio = float(np.mean(train_test_ratios))
            var_corr = (1.0 / k + ratio) * float(np.var(diffs, ddof=1))
            se_corr = float(np.sqrt(var_corr))
            t_stat = delta / max(1e-12, se_corr)
            p_val = float(2.0 * stats.t.sf(abs(t_stat), df=k - 1))
            t_crit = float(stats.t.ppf(1.0 - alpha / 2.0, df=k - 1))
            ci_lo = round(delta - t_crit * se_corr, 4)
            ci_hi = round(delta + t_crit * se_corr, 4)
        else:
            pos_folds = int(np.sum(diffs > 0))
            neg_folds = int(np.sum(diffs < 0))
            if k >= 2 and (pos_folds == k or neg_folds == k) and abs(delta) >= eff_margin:
                p_val = float(stats.binomtest(max(pos_folds, neg_folds), k, p=0.5, alternative="two-sided").pvalue)
            else:
                p_val = 1.0
            ci_lo = round(delta, 4)
            ci_hi = round(delta, 4)

        extra: dict[str, float] = {}
        if is_clf and bal_base:
            extra["baseline_balanced_accuracy"] = round(float(np.mean(bal_base)), 4)
            extra["assisted_balanced_accuracy"] = round(float(np.mean(bal_aug)), 4)
        if pr_aucs_base:
            extra["baseline_pr_auc"] = round(float(np.mean(pr_aucs_base)), 4)
            extra["assisted_pr_auc"] = round(float(np.mean(pr_aucs_aug)), 4)
            extra["baseline_brier"] = round(float(np.mean(briers_base)), 4)
            extra["assisted_brier"] = round(float(np.mean(briers_aug)), 4)
        if mae_base:
            extra["baseline_mae"] = round(float(np.mean(mae_base)), 4)
            extra["assisted_mae"] = round(float(np.mean(mae_aug)), 4)
            extra["baseline_rmse"] = round(float(np.mean(rmse_base)), 4)
            extra["assisted_rmse"] = round(float(np.mean(rmse_aug)), 4)

        stat_sig = p_val <= alpha
        ci_positive = ci_lo is not None and ci_lo > 0.0
        ci_negative = ci_hi is not None and ci_hi < 0.0
        within_eq = ci_lo is not None and ci_hi is not None and ci_lo >= -eq_margin and ci_hi <= eq_margin
        direction = reg_entry["direction"]

        if delta >= eff_margin and stat_sig and ci_positive:
            verdict = "positive_transfer"
            neg = False
            expl = (
                f"[{evaluation_scope}] Positive improvement via '{estimator_used}' + '{detector_used}': "
                f"{metric_name} improved by {delta:+.4f} ({b_mean:.4f} -> {a_mean:.4f}, "
                f"95% CI [{ci_lo:+.4f}, {ci_hi:+.4f}], p={p_val:.4f})."
            )
        elif delta <= -eff_margin and stat_sig and ci_negative:
            verdict = "negative_transfer"
            neg = True
            expl = (
                f"[{evaluation_scope}] Negative transfer via '{estimator_used}': performance degraded by {delta:+.4f} "
                f"({b_mean:.4f} -> {a_mean:.4f}, 95% CI [{ci_lo:+.4f}, {ci_hi:+.4f}], p={p_val:.4f}). "
                f"Do NOT deploy pattern features on '{target_domain}'."
            )
        elif within_eq and abs(delta) < eff_margin:
            verdict = "neutral"
            neg = False
            expl = (
                f"[{evaluation_scope}] Neutral result: delta={delta:+.4f} (95% CI [{ci_lo:+.4f}, {ci_hi:+.4f}]) "
                f"lies within equivalence margin +/-{eq_margin:.4f}."
            )
        else:
            verdict = "inconclusive"
            neg = False
            expl = (
                f"[{evaluation_scope}] Inconclusive result: delta={delta:+.4f} ({b_mean:.4f} -> {a_mean:.4f}, "
                f"CI [{ci_lo:+.4f}, {ci_hi:+.4f}], p={p_val:.4f}) lacks statistical confidence "
                f"at alpha={alpha} to classify benefit or harm."
            )

        return TransferExperimentReport(
            source_pattern_id=source_pattern_id,
            target_domain=target_domain,
            task_type=task_str,
            metric_name=metric_name,
            metric_direction=direction,
            averaging_strategy=reg_entry["averaging"],
            cv_strategy=used_strategy,
            fold_isolation_enforced=True,
            fold_local_discovery=fold_local_discovery,
            evaluation_scope=evaluation_scope,
            timestamps_verified=bool(ts_meta.get("timestamps_verified", False)),
            preprocessor_consistent=True,
            skipped_folds_count=int(ts_meta.get("skipped_folds_count", 0)),
            used_folds_count=len(base_scores),
            outer_folds_attempted=int(ts_meta.get("outer_folds_attempted", len(outer_fold_records) + int(ts_meta.get("skipped_folds_count", 0)))),
            outer_folds_succeeded=len(base_scores),
            outer_folds_skipped=int(ts_meta.get("skipped_folds_count", 0)),
            outer_folds_failed=int(ts_meta.get("outer_folds_failed", 0)),
            folds_with_discovery=int(ts_meta.get("folds_with_discovery", 0)),
            fold_pattern_ids=[list(r.get("discovered_pattern_ids", [])) for r in outer_fold_records],
            selected_fold_pattern_ids=[r.get("selected_pattern_id") for r in outer_fold_records],
            incomplete_reasons=list(ts_meta.get("incomplete_reasons", [])),
            purge_samples=int(ts_meta.get("purge_samples", 0)),
            embargo_samples=int(ts_meta.get("embargo_samples", 0)),
            purged_overlap_rows=int(ts_meta.get("purged_overlap_rows", 0)),
            embargoed_rows=int(ts_meta.get("embargoed_rows", 0)),
            label_window_verified=bool(ts_meta.get("label_window_verified", False)),
            purge_embargo_rationale=ts_meta.get("purge_embargo_rationale"),
            categorical_columns=categorical_columns,
            excluded_columns=excluded_columns if isinstance(excluded_columns, dict) else {},
            outer_fold_records=outer_fold_records,
            detector_used=detector_used,
            estimator_used=estimator_used,
            baseline_mean=round(b_mean, 4),
            baseline_std=round(b_std, 4),
            pattern_assisted_mean=round(a_mean, 4),
            pattern_assisted_std=round(a_std, 4),
            performance_delta=round(delta, 4),
            normalized_delta=norm_delta,
            target_scale=round(target_scale, 4),
            delta_ci_lower=ci_lo,
            delta_ci_upper=ci_hi,
            p_value=round(p_val, 6),
            pattern_feature_importance=round(float(np.mean(imp_drops)) if imp_drops else 0.0, 4),
            extra_metrics=extra,
            verdict=verdict,
            negative_transfer_detected=neg,
            explanation=expl,
            limitations=limitations,
            reproducibility_seed=seed,
        )

    def evaluate_nested_transfer(
        self,
        df_features: pd.DataFrame,
        y_target: np.ndarray,
        *,
        modality: Modality,
        domain: str = "general",
        algorithms: list[str] | None = None,
        task_type: Literal["auto", "classification", "regression"] = "auto",
        strict_task_type: bool = False,
        cv_strategy: Literal[
            "auto",
            "stratified",
            "kfold",
            "group",
            "walk_forward",
            "purged_walk_forward",
            "sliding_walk_forward",
            "panel_walk_forward",
        ] = "auto",
        eval_metric: str = "auto",
        groups: np.ndarray | None = None,
        timestamps: Any | None = None,
        label_end_times: Any | None = None,
        require_timestamps: bool = False,
        sort_timestamps: bool = False,
        categorical_strategy: Literal["auto", "onehot", "ordinal", "none"] = "auto",
        estimator: Any = None,
        estimator_factory: Any = None,
        n_splits: int = 5,
        purge_samples: int = 0,
        embargo_samples: int = 0,
        alpha: float = 0.05,
        min_effect_margin: float | None = None,
        equivalence_margin: float | None = None,
        discovery_engine: PatternDiscoveryEngine | None = None,
        seed: int = 42,
    ) -> TransferExperimentReport:
        """
        True nested fold-local pattern discovery & validation:
        Every outer fold runs ingestion, pattern discovery, pattern selection, categorical encoding,
        imputation, and estimator fitting STRICTLY inside the outer training fold without ever exposing
        outer validation rows to pattern discovery.
        """
        df_in = df_features.copy()
        y = np.asarray(y_target)
        limitations: list[str] = [
            "Within-dataset nested CV evaluates fold-local discovery on `data`; separate from cross-domain transfer."
        ]

        is_clf, task_warns = self._resolve_task_is_clf(y, task_type=task_type, strict_task_type=strict_task_type)
        limitations.extend(task_warns)

        task_str = "classification" if is_clf else "regression"
        metric_name = ("accuracy" if is_clf else "r2") if eval_metric == "auto" else eval_metric
        reg_entry = METRIC_REGISTRY.get((metric_name, task_str))
        if reg_entry is None:
            valid_for_task = [m for (m, t) in METRIC_REGISTRY if t == task_str]
            raise ValueError(f"Metric '{metric_name}' is invalid for task '{task_str}'. Supported: {valid_for_task}")

        self._validate_inputs(df_in, y, is_clf, groups, n_splits)
        direction = reg_entry["direction"]
        lower_is_better = direction == "lower_is_better"
        target_scale = float(np.std(np.asarray(y, dtype=float))) if not is_clf else 1.0
        target_scale = max(1e-8, target_scale)

        eff_margin = (
            float(min_effect_margin)
            if min_effect_margin is not None
            else (0.02 * target_scale if reg_entry["min_effect"] is None else float(reg_entry["min_effect"]))
        )
        eq_margin = (
            float(equivalence_margin)
            if equivalence_margin is not None
            else (0.04 * target_scale if reg_entry["eq_margin"] is None else float(reg_entry["eq_margin"]))
        )

        splits, used_strategy, ts_meta = self._build_splits_with_meta(
            df_in,
            y,
            is_clf=is_clf,
            groups=groups,
            cv_strategy=cv_strategy,
            n_splits=n_splits,
            purge_samples=purge_samples,
            embargo_samples=embargo_samples,
            seed=seed,
            timestamps=timestamps,
            label_end_times=label_end_times,
            require_timestamps=require_timestamps,
            sort_timestamps=sort_timestamps,
        )
        limitations.extend(ts_meta.get("warnings", []))

        probe_prep = VeriPatternTabularPreprocessor(scale=False, categorical_strategy=categorical_strategy)
        num_cols, cat_cols, excluded_cols = probe_prep._split_df_columns(df_in)
        if excluded_cols:
            limitations.append(f"Excluded non-modeled columns: {excluded_cols}")

        disc_eng = discovery_engine or PatternDiscoveryEngine()
        ing_eng = UniversalIngestionEngine()
        algos = algorithms or (["temporal"] if modality == Modality.TIME_SERIES else ["statistical"])

        base_scores: list[float] = []
        aug_scores: list[float] = []
        bal_base: list[float] = []
        bal_aug: list[float] = []
        pr_aucs_base: list[float] = []
        pr_aucs_aug: list[float] = []
        briers_base: list[float] = []
        briers_aug: list[float] = []
        mae_base: list[float] = []
        mae_aug: list[float] = []
        rmse_base: list[float] = []
        rmse_aug: list[float] = []
        train_test_ratios: list[float] = []
        imp_drops: list[float] = []
        outer_fold_records: list[dict[str, Any]] = []
        binary_clf = is_clf and len(np.unique(y)) == 2
        estimator_used = "LogisticRegression" if is_clf else "Ridge"
        detector_used = "nested_fold_local"

        ts_series_all = pd.Series(timestamps) if timestamps is not None else None
        outer_folds_attempted = len(splits) + int(ts_meta.get("skipped_folds_count", 0))
        outer_folds_failed = 0
        folds_with_discovery = 0
        folds_with_compatible = 0
        incomplete_reasons: list[str] = list(ts_meta.get("warnings", []))

        for fold_idx, (train_idx, test_idx) in enumerate(splits):
            try:
                df_tr = df_in.iloc[train_idx].reset_index(drop=True)
                df_te = df_in.iloc[test_idx].reset_index(drop=True)
                y_tr = y[train_idx]
                y_te = y[test_idx]

                # 1. Fit mixed numeric + categorical preprocessor ONLY on outer training fold
                prep = VeriPatternTabularPreprocessor(
                    scale=False,
                    add_missing_indicators=True,
                    categorical_strategy=categorical_strategy,
                )
                X_tr_clean = prep.fit_transform(df_tr)
                X_te_clean = prep.transform(df_te)

                if num_cols:
                    imp_map = SimpleImputer(strategy="median", add_indicator=False, keep_empty_features=True)
                    X_map_tr = np.nan_to_num(imp_map.fit_transform(df_tr[num_cols].astype(float).to_numpy()), nan=0.0)
                    X_map_te = np.nan_to_num(imp_map.transform(df_te[num_cols].astype(float).to_numpy()), nan=0.0)
                else:
                    X_map_tr = X_tr_clean
                    X_map_te = X_te_clean

                # 2. Discover candidate patterns STRICTLY inside outer training fold (never seeing df_te!)
                df_tr_ing = df_tr.copy()
                ts_fold_col: str | None = None
                if ts_series_all is not None:
                    df_tr_ing["__vp_ts"] = ts_series_all.iloc[train_idx].reset_index(drop=True)
                    ts_fold_col = "__vp_ts"
                ds_tr = ing_eng.ingest(
                    df_tr_ing,
                    modality=modality,
                    domain=domain,
                    dataset_id=f"nested-{domain}-fold{fold_idx}",
                    timestamp_column=ts_fold_col,
                    evaluation_mode=True,
                    compute_fingerprints=False,
                )
                fold_cands = disc_eng.discover(ds_tr, algorithms=algos, seed=seed + fold_idx)
                folds_with_discovery += 1

                schema_tr = {
                    "modality": modality.value,
                    "domain": domain,
                    "columns": list(num_cols) if num_cols else list(df_tr.columns),
                    "sample_count": len(df_tr),
                }
                best_pat: PatternDefinition | None = None
                best_det: Any = None
                best_score_tr = -1.0
                for cand in fold_cands:
                    try:
                        det = self.detectors.resolve(cand.pattern)
                        ok, _ = det.is_compatible(cand.pattern, schema_tr)
                        if not ok:
                            continue
                        # Training-fold only signal check so selection never sees y_te/X_te
                        cand_score = float(cand.pattern.outcomes.confidence or 0.0)
                        if best_pat is None or cand_score > best_score_tr:
                            best_pat = cand.pattern
                            best_det = det
                            best_score_tr = cand_score
                    except UnsupportedDetectorError:
                        continue

                scaler_b = StandardScaler()
                Xb_tr = scaler_b.fit_transform(X_tr_clean)
                Xb_te = scaler_b.transform(X_te_clean)
                mb = self._build_estimator(estimator, estimator_factory, is_clf, seed)
                estimator_used = type(mb).__name__
                mb.fit(Xb_tr, y_tr)
                pred_b = mb.predict(Xb_te)
                prob_b = mb.predict_proba(Xb_te) if (is_clf and hasattr(mb, "predict_proba")) else None

                if best_pat is not None and best_det is not None:
                    folds_with_compatible += 1
                    det_fold = copy.deepcopy(best_det)
                    det_fold.fit(best_pat, X_map_tr, y_tr)
                    f_tr = np.nan_to_num(np.asarray(det_fold.transform(best_pat, X_map_tr), dtype=float).reshape(len(df_tr), -1), nan=0.0)
                    f_te = np.nan_to_num(np.asarray(det_fold.transform(best_pat, X_map_te), dtype=float).reshape(len(df_te), -1), nan=0.0)
                    detector_used = det_fold.detector_name
                    Xa_tr_raw = np.hstack([X_tr_clean, f_tr])
                    Xa_te_raw = np.hstack([X_te_clean, f_te])
                    scaler_a = StandardScaler()
                    Xa_tr = scaler_a.fit_transform(Xa_tr_raw)
                    Xa_te = scaler_a.transform(Xa_te_raw)
                    ma = self._build_estimator(estimator, estimator_factory, is_clf, seed)
                    ma.fit(Xa_tr, y_tr)
                    pred_a = ma.predict(Xa_te)
                    prob_a = ma.predict_proba(Xa_te) if (is_clf and hasattr(ma, "predict_proba")) else None
                    classes = getattr(ma, "classes_", None)
                    sc_b = self._score_predictions(metric_name, y_te, pred_b, prob_b, classes, is_clf)
                    sc_a = self._score_predictions(metric_name, y_te, pred_a, prob_a, classes, is_clf)
                    rng_perm = np.random.default_rng(seed + fold_idx + 1)
                    Xa_perm = Xa_te.copy()
                    for c_idx in range(Xb_tr.shape[1], Xa_te.shape[1]):
                        Xa_perm[:, c_idx] = rng_perm.permutation(Xa_perm[:, c_idx])
                    pred_p = ma.predict(Xa_perm)
                    prob_p = ma.predict_proba(Xa_perm) if (is_clf and hasattr(ma, "predict_proba")) else None
                    sc_p = self._score_predictions(metric_name, y_te, pred_p, prob_p, classes, is_clf)
                    imp_drops.append(max(0.0, float((sc_p - sc_a) if lower_is_better else (sc_a - sc_p))))
                else:
                    classes = getattr(mb, "classes_", None)
                    sc_b = self._score_predictions(metric_name, y_te, pred_b, prob_b, classes, is_clf)
                    sc_a = sc_b
                    pred_a = pred_b
                    prob_a = prob_b

                train_test_ratios.append(len(test_idx) / max(1, len(train_idx)))
                base_scores.append(sc_b)
                aug_scores.append(sc_a)

                fold_delta = (sc_b - sc_a) if lower_is_better else (sc_a - sc_b)
                outer_fold_records.append(
                    {
                        "fold_idx": fold_idx,
                        "train_size": len(train_idx),
                        "val_size": len(test_idx),
                        "discovered_count": len(fold_cands),
                        "discovered_pattern_ids": [c.pattern.pattern_id for c in fold_cands[:5]],
                        "selected_pattern_id": best_pat.pattern_id if best_pat else None,
                        "selected_pattern_type": best_pat.pattern_type if best_pat else None,
                        "baseline_score": round(sc_b, 4),
                        "assisted_score": round(sc_a, 4) if best_pat is not None else None,
                        "delta": round(fold_delta, 4) if best_pat is not None else None,
                    }
                )

                if is_clf:
                    if len(np.unique(y_te)) >= 2:
                        bal_base.append(float(balanced_accuracy_score(y_te, pred_b)))
                        bal_aug.append(float(balanced_accuracy_score(y_te, pred_a)))
                    if binary_clf and prob_b is not None and prob_a is not None and classes is not None and len(np.unique(y_te)) >= 2:
                        pos_cls = classes[1]
                        pr_aucs_base.append(float(average_precision_score(y_te == pos_cls, prob_b[:, 1])))
                        pr_aucs_aug.append(float(average_precision_score(y_te == pos_cls, prob_a[:, 1])))
                        briers_base.append(float(brier_score_loss(y_te == pos_cls, prob_b[:, 1])))
                        briers_aug.append(float(brier_score_loss(y_te == pos_cls, prob_a[:, 1])))
                else:
                    mae_base.append(float(mean_absolute_error(y_te, pred_b)))
                    mae_aug.append(float(mean_absolute_error(y_te, pred_a)))
                    rmse_base.append(float(root_mean_squared_error(y_te, pred_b)))
                    rmse_aug.append(float(root_mean_squared_error(y_te, pred_a)))
            except (ValueError, TypeError, RuntimeError) as fold_exc:
                outer_folds_failed += 1
                incomplete_reasons.append(f"fold_{fold_idx}_failed: {fold_exc}")

        if not base_scores:
            raise ValueError(f"All {outer_folds_attempted} outer fold(s) failed during nested evaluation: {'; '.join(incomplete_reasons)}")

        ts_meta["outer_folds_attempted"] = outer_folds_attempted
        ts_meta["outer_folds_failed"] = outer_folds_failed
        ts_meta["folds_with_discovery"] = folds_with_discovery
        ts_meta["incomplete_reasons"] = incomplete_reasons
        no_compat = folds_with_compatible == 0

        rep_source_id = next((r["selected_pattern_id"] for r in outer_fold_records if r["selected_pattern_id"]), f"nested-{domain}")
        return self._summarize_paired_folds(
            source_pattern_id=rep_source_id,
            target_domain=domain,
            task_str=task_str,
            metric_name=metric_name,
            reg_entry=reg_entry,
            used_strategy=used_strategy,
            fold_local_discovery=folds_with_discovery > 0,
            evaluation_scope="within_dataset_nested_cv",
            ts_meta=ts_meta,
            categorical_columns=cat_cols,
            excluded_columns=excluded_cols,
            outer_fold_records=outer_fold_records,
            detector_used=detector_used,
            estimator_used=estimator_used,
            is_clf=is_clf,
            lower_is_better=lower_is_better,
            target_scale=target_scale,
            eff_margin=eff_margin,
            eq_margin=eq_margin,
            alpha=alpha,
            base_scores=base_scores,
            aug_scores=aug_scores,
            bal_base=bal_base,
            bal_aug=bal_aug,
            pr_aucs_base=pr_aucs_base,
            pr_aucs_aug=pr_aucs_aug,
            briers_base=briers_base,
            briers_aug=briers_aug,
            mae_base=mae_base,
            mae_aug=mae_aug,
            rmse_base=rmse_base,
            rmse_aug=rmse_aug,
            train_test_ratios=train_test_ratios,
            imp_drops=imp_drops,
            limitations=limitations,
            seed=seed,
            no_compatible_pattern=no_compat,
        )

    def evaluate_untouched_holdout(
        self,
        df_train: pd.DataFrame,
        y_train: np.ndarray,
        df_holdout: pd.DataFrame,
        y_holdout: np.ndarray,
        *,
        pattern: PatternDefinition | None = None,
        task_type: Literal["auto", "classification", "regression"] = "auto",
        strict_task_type: bool = False,
        eval_metric: str = "auto",
        categorical_strategy: Literal["auto", "onehot", "ordinal", "none"] = "auto",
        estimator: Any = None,
        estimator_factory: Any = None,
        n_bootstrap: int = 200,
        seed: int = 42,
    ) -> dict[str, Any]:
        """
        Evaluate models + pattern detector fitted STRICTLY on df_train against genuinely untouched
        holdout/test data, returning point metrics, paired bootstrap CIs, and paired permutation p-value.
        """
        y_tr = np.asarray(y_train)
        y_te = np.asarray(y_holdout)
        is_clf, _ = self._resolve_task_is_clf(y_tr, task_type=task_type, strict_task_type=strict_task_type)
        task_str = "classification" if is_clf else "regression"
        metric_name = ("accuracy" if is_clf else "r2") if eval_metric == "auto" else eval_metric
        reg_entry = METRIC_REGISTRY.get((metric_name, task_str))
        if reg_entry is None:
            valid_for_task = [m for (m, t) in METRIC_REGISTRY if t == task_str]
            raise ValueError(f"Metric '{metric_name}' invalid for '{task_str}'. Supported: {valid_for_task}")

        prep = VeriPatternTabularPreprocessor(scale=False, add_missing_indicators=True, categorical_strategy=categorical_strategy)
        X_tr_clean = prep.fit_transform(df_train)
        X_te_clean = prep.transform(df_holdout)

        num_cols = prep.numeric_features_
        if num_cols:
            imp_map = SimpleImputer(strategy="median", add_indicator=False, keep_empty_features=True)
            X_map_tr = np.nan_to_num(imp_map.fit_transform(df_train[num_cols].astype(float).to_numpy()), nan=0.0)
            X_map_te = np.nan_to_num(imp_map.transform(df_holdout[num_cols].astype(float).to_numpy()), nan=0.0)
        else:
            X_map_tr = X_tr_clean
            X_map_te = X_te_clean

        sb = StandardScaler()
        Xb_tr = sb.fit_transform(X_tr_clean)
        Xb_te = sb.transform(X_te_clean)
        mb = self._build_estimator(estimator, estimator_factory, is_clf, seed)
        mb.fit(Xb_tr, y_tr)
        pred_b = mb.predict(Xb_te)
        prob_b = mb.predict_proba(Xb_te) if (is_clf and hasattr(mb, "predict_proba")) else None
        classes_b = getattr(mb, "classes_", None)
        sc_b = self._score_predictions(metric_name, y_te, pred_b, prob_b, classes_b, is_clf)
        n_te = len(y_te)

        if pattern is None:
            extra_base: dict[str, float] = {}
            if is_clf:
                extra_base["baseline_balanced_accuracy"] = round(float(balanced_accuracy_score(y_te, pred_b)), 4)
            else:
                extra_base["baseline_mae"] = round(float(mean_absolute_error(y_te, pred_b)), 4)
                extra_base["baseline_rmse"] = round(float(root_mean_squared_error(y_te, pred_b)), 4)
            return {
                "sample_count": n_te,
                "task_type": task_str,
                "metric_name": metric_name,
                "pattern_id": None,
                "detector_used": "none",
                "estimator_used": type(mb).__name__,
                "baseline_score": round(sc_b, 4),
                "pattern_assisted_score": None,
                "performance_delta": None,
                "delta_ci_lower": None,
                "delta_ci_upper": None,
                "p_value": 1.0,
                "extra_metrics": extra_base,
                "categorical_columns": prep.categorical_features_,
                "excluded_columns": prep.excluded_features_,
                "verdict": "NO_COMPATIBLE_PATTERN",
            }

        det = copy.deepcopy(self.detectors.resolve(pattern))
        det.fit(pattern, X_map_tr, y_tr)
        f_tr = np.nan_to_num(np.asarray(det.transform(pattern, X_map_tr), dtype=float).reshape(len(df_train), -1), nan=0.0)
        f_te = np.nan_to_num(np.asarray(det.transform(pattern, X_map_te), dtype=float).reshape(len(df_holdout), -1), nan=0.0)
        detector_name = det.detector_name

        Xa_tr_raw = np.hstack([X_tr_clean, f_tr])
        Xa_te_raw = np.hstack([X_te_clean, f_te])
        sa = StandardScaler()
        Xa_tr = sa.fit_transform(Xa_tr_raw)
        Xa_te = sa.transform(Xa_te_raw)

        ma = self._build_estimator(estimator, estimator_factory, is_clf, seed)
        ma.fit(Xa_tr, y_tr)
        pred_a = ma.predict(Xa_te)
        prob_a = ma.predict_proba(Xa_te) if (is_clf and hasattr(ma, "predict_proba")) else None
        classes = getattr(ma, "classes_", None)

        sc_a = self._score_predictions(metric_name, y_te, pred_a, prob_a, classes, is_clf)
        lower_is_better = reg_entry["direction"] == "lower_is_better"
        delta = (sc_b - sc_a) if lower_is_better else (sc_a - sc_b)

        rng = np.random.default_rng(seed)
        boot_deltas: list[float] = []
        for _ in range(n_bootstrap):
            idx = rng.integers(0, n_te, size=n_te)
            if is_clf and len(np.unique(y_te[idx])) < 2 and metric_name in ("roc_auc", "pr_auc", "balanced_accuracy"):
                continue
            try:
                sb_i = self._score_predictions(
                    metric_name, y_te[idx], pred_b[idx], prob_b[idx] if prob_b is not None else None, classes, is_clf
                )
                sa_i = self._score_predictions(
                    metric_name, y_te[idx], pred_a[idx], prob_a[idx] if prob_a is not None else None, classes, is_clf
                )
                boot_deltas.append((sb_i - sa_i) if lower_is_better else (sa_i - sb_i))
            except ValueError:
                continue
        ci_lo = round(float(np.percentile(boot_deltas, 2.5)), 4) if boot_deltas else round(delta, 4)
        ci_hi = round(float(np.percentile(boot_deltas, 97.5)), 4) if boot_deltas else round(delta, 4)

        # Paired sample loss/correctness permutation test on untouched holdout predictions
        if is_clf:
            per_b = (pred_b == y_te).astype(float)
            per_a = (pred_a == y_te).astype(float)
        else:
            per_b = -np.abs(np.asarray(y_te, dtype=float) - np.asarray(pred_b, dtype=float))
            per_a = -np.abs(np.asarray(y_te, dtype=float) - np.asarray(pred_a, dtype=float))
        diff_vec = per_a - per_b
        obs_diff = abs(float(np.mean(diff_vec)))
        perm_ge = 0
        for _ in range(n_bootstrap):
            signs = rng.choice([-1.0, 1.0], size=len(diff_vec))
            if abs(float(np.mean(diff_vec * signs))) >= obs_diff - 1e-12:
                perm_ge += 1
        p_val = round((perm_ge + 1) / (n_bootstrap + 1), 6)

        extra: dict[str, float] = {}
        if is_clf:
            extra["baseline_balanced_accuracy"] = round(float(balanced_accuracy_score(y_te, pred_b)), 4)
            extra["assisted_balanced_accuracy"] = round(float(balanced_accuracy_score(y_te, pred_a)), 4)
        else:
            extra["baseline_mae"] = round(float(mean_absolute_error(y_te, pred_b)), 4)
            extra["assisted_mae"] = round(float(mean_absolute_error(y_te, pred_a)), 4)
            extra["baseline_rmse"] = round(float(root_mean_squared_error(y_te, pred_b)), 4)
            extra["assisted_rmse"] = round(float(root_mean_squared_error(y_te, pred_a)), 4)

        return {
            "sample_count": n_te,
            "task_type": task_str,
            "metric_name": metric_name,
            "pattern_id": pattern.pattern_id,
            "detector_used": detector_name,
            "estimator_used": type(mb).__name__,
            "baseline_score": round(sc_b, 4),
            "pattern_assisted_score": round(sc_a, 4),
            "performance_delta": round(delta, 4),
            "delta_ci_lower": ci_lo,
            "delta_ci_upper": ci_hi,
            "p_value": p_val,
            "extra_metrics": extra,
            "categorical_columns": prep.categorical_features_,
            "excluded_columns": prep.excluded_features_,
            "verdict": (
                "positive_transfer"
                if (delta > 0.01 and ci_lo > 0.0 and p_val <= 0.05)
                else ("negative_transfer" if (delta < -0.01 and ci_hi < 0.0 and p_val <= 0.05) else "neutral_or_inconclusive")
            ),
        }

    def evaluate_transfer_batch(
        self,
        patterns: list[PatternDefinition],
        X_target: np.ndarray,
        y_target: np.ndarray,
        *,
        target_domain: str = "target",
        task_type: Literal["auto", "classification", "regression"] = "auto",
        strict_task_type: bool = False,
        cv_strategy: Literal[
            "auto",
            "stratified",
            "kfold",
            "group",
            "walk_forward",
            "purged_walk_forward",
            "sliding_walk_forward",
            "panel_walk_forward",
        ] = "auto",
        eval_metric: str = "auto",
        correction_method: Literal["benjamini_hochberg", "holm_bonferroni", "bonferroni"] = "benjamini_hochberg",
        holdout_fraction: float = 0.0,
        target_schema: dict[str, Any] | None = None,
        estimator: Any = None,
        estimator_factory: Any = None,
        n_splits: int = 5,
        alpha: float = 0.05,
        min_effect_margin: float | None = None,
        seed: int = 42,
    ) -> TransferBatchReport:
        """
        Evaluate a family of candidate patterns jointly with BH/Bonferroni multiple-testing correction,
        preserving rejected candidates and optionally verifying the best survivor on an independent holdout.
        """
        if not patterns:
            raise ValueError("patterns list cannot be empty in evaluate_transfer_batch().")
        X_arr = np.asarray(X_target, dtype=float)
        y_arr = np.asarray(y_target)
        if not 0.0 <= holdout_fraction < 0.5:
            raise ValueError("holdout_fraction must be in [0.0, 0.5).")

        if holdout_fraction > 0.0 and len(X_arr) >= 20:
            n_hold = max(4, round(len(X_arr) * holdout_fraction))
            if cv_strategy in ("walk_forward", "purged_walk_forward", "sliding_walk_forward"):
                X_search, y_search = X_arr[:-n_hold], y_arr[:-n_hold]
                X_hold, y_hold = X_arr[-n_hold:], y_arr[-n_hold:]
            else:
                rng = np.random.default_rng(seed)
                perm = rng.permutation(len(X_arr))
                hold_idx, search_idx = perm[:n_hold], perm[n_hold:]
                X_search, y_search = X_arr[search_idx], y_arr[search_idx]
                X_hold, y_hold = X_arr[hold_idx], y_arr[hold_idx]
        else:
            X_search, y_search = X_arr, y_arr
            X_hold, y_hold = None, None

        reports: list[TransferExperimentReport] = []
        raw_pvals: list[float] = []
        for idx, pat in enumerate(patterns):
            rep = self.evaluate_transfer(
                pat,
                X_search,
                y_search,
                target_domain=target_domain,
                task_type=task_type,
                strict_task_type=strict_task_type,
                cv_strategy=cv_strategy,
                eval_metric=eval_metric,
                target_schema=target_schema,
                estimator=estimator,
                estimator_factory=estimator_factory,
                n_splits=n_splits,
                alpha=alpha,
                min_effect_margin=min_effect_margin,
                seed=seed + idx,
            )
            reports.append(rep)
            # Only penalize p-values strictly on positive-improvement candidates (two-sided small p for harm stays flagged)
            raw_pvals.append(float(rep.p_value if rep.performance_delta > 0 else 1.0))

        adj_pvals = (
            bonferroni_adjust(raw_pvals)
            if correction_method == "bonferroni"
            else (
                holm_bonferroni_adjust(raw_pvals)
                if correction_method == "holm_bonferroni"
                else benjamini_hochberg_adjust(raw_pvals)
            )
        )
        eff_req = float(min_effect_margin) if min_effect_margin is not None else 0.01

        candidates: list[TransferCandidateEvaluation] = []
        accepted_ids: list[str] = []
        rejected_ids: list[str] = []
        best_acc_rep: TransferCandidateEvaluation | None = None
        best_pat: PatternDefinition | None = None

        for pat, rep, raw_p, adj_p in zip(patterns, reports, raw_pvals, adj_pvals):
            fdr_ok = adj_p <= alpha
            eff_ok = rep.performance_delta >= eff_req and rep.verdict == "positive_transfer"
            acc = bool(fdr_ok and eff_ok)
            reason = None
            if not acc:
                if rep.negative_transfer_detected:
                    reason = "negative_transfer_detected"
                elif not fdr_ok:
                    reason = f"fdr_rejected(adj_p={adj_p:.4f} > alpha={alpha})"
                elif rep.verdict != "positive_transfer":
                    reason = f"cv_verdict_{rep.verdict}"
                else:
                    reason = f"delta_below_margin({rep.performance_delta:.4f} < {eff_req:.4f})"
                rejected_ids.append(pat.pattern_id)
            else:
                accepted_ids.append(pat.pattern_id)

            item = TransferCandidateEvaluation(
                pattern_id=pat.pattern_id,
                raw_p_value=round(raw_p, 6),
                adjusted_p_value=round(adj_p, 6),
                fdr_accepted=fdr_ok,
                performance_delta=rep.performance_delta,
                cv_verdict=rep.verdict,
                accepted=acc,
                rejection_reason=reason,
                report=rep,
            )
            candidates.append(item)
            if acc and (best_acc_rep is None or item.performance_delta > best_acc_rep.performance_delta):
                best_acc_rep = item
                best_pat = pat

        holdout_report: TransferExperimentReport | None = None
        if best_pat is not None and X_hold is not None and len(X_hold) >= max(4, n_splits):
            holdout_report = self.evaluate_transfer(
                best_pat,
                X_hold,
                y_hold,
                target_domain=target_domain,
                task_type=task_type,
                strict_task_type=strict_task_type,
                cv_strategy="kfold" if reports[0].task_type != "classification" else cv_strategy,
                eval_metric=reports[0].metric_name,
                estimator=estimator,
                estimator_factory=estimator_factory,
                n_splits=min(n_splits, max(2, len(X_hold) // 2)),
                alpha=alpha,
                min_effect_margin=min_effect_margin,
                seed=seed + 999,
            )

        return TransferBatchReport(
            target_domain=target_domain,
            task_type=reports[0].task_type,
            metric_name=reports[0].metric_name,
            correction_method=correction_method,
            hypothesis_count=len(patterns),
            holdout_fraction=holdout_fraction,
            min_effect_margin=min_effect_margin,
            accepted_pattern_ids=accepted_ids,
            rejected_pattern_ids=rejected_ids,
            candidate_results=candidates,
            selected_pattern_id=best_pat.pattern_id if best_pat else None,
            holdout_report=holdout_report,
            explanation=(
                f"Evaluated {len(patterns)} candidate patterns under {correction_method} FDR control: "
                f"{len(accepted_ids)} accepted, {len(rejected_ids)} rejected."
            ),
        )

    def _default_pattern_feature(self, X: np.ndarray, pattern: PatternDefinition) -> np.ndarray:
        """Delegate cleanly to DetectorRegistry (uses configured registry; zero silent fallback)."""
        return self.detectors.resolve(pattern).transform(pattern, X)


class PurgedEmbargoedSplit:
    """
    Lightweight sklearn-compatible purged & embargoed walk-forward CV splitter for overlapping labels.
    Works offline with plain numpy/pandas inputs (`split(X, y, groups=..., timestamps=..., label_end_times=...)`).
    """

    def __init__(
        self,
        *,
        n_splits: int = 5,
        purge_samples: int = 0,
        embargo_samples: int = 0,
        embargo_pct: float = 0.0,
        require_timestamps: bool = False,
        group_timestamps: bool = True,
        timestamps: Any | None = None,
        label_end_times: Any | None = None,
    ) -> None:
        self.n_splits = n_splits
        self.purge_samples = purge_samples
        self.embargo_samples = embargo_samples
        self.embargo_pct = embargo_pct
        self.require_timestamps = require_timestamps
        self.group_timestamps = group_timestamps
        self._timestamps = timestamps
        self._label_end_times = label_end_times
        self.last_meta_: dict[str, Any] = {}

    def get_n_splits(self, X: Any = None, y: Any = None, groups: Any = None) -> int:
        return self.n_splits

    def split(
        self,
        X: np.ndarray | pd.DataFrame,
        y: np.ndarray | list[Any] | None = None,
        groups: np.ndarray | None = None,
        *,
        timestamps: Any | None = None,
        label_end_times: Any | None = None,
    ) -> list[tuple[np.ndarray, np.ndarray]]:
        y_arr = np.asarray(y) if y is not None else np.zeros(len(X), dtype=int)
        splits, _, meta = TransferabilityEngine._build_splits_with_meta(
            X,
            y_arr,
            is_clf=y is not None and len(np.unique(y_arr)) <= 10,
            groups=groups,
            cv_strategy="purged_walk_forward",
            n_splits=self.n_splits,
            purge_samples=self.purge_samples,
            embargo_samples=self.embargo_samples,
            embargo_pct=self.embargo_pct,
            seed=42,
            timestamps=timestamps if timestamps is not None else self._timestamps,
            label_end_times=label_end_times if label_end_times is not None else self._label_end_times,
            require_timestamps=self.require_timestamps,
            group_timestamps=self.group_timestamps,
        )
        self.last_meta_ = meta
        return splits


class PanelTimeSeriesSplit:
    """
    Dedicated chronological panel time-series splitter ensuring all groups respect shared temporal
    train/validation cutoffs with optional sample purging, embargo, group isolation, and timestamp sorting.
    """

    def __init__(
        self,
        *,
        n_splits: int = 5,
        purge_samples: int = 0,
        embargo_samples: int = 0,
        sort_timestamps: bool = False,
        group_isolation: bool = False,
        timestamps: Any | None = None,
        label_end_times: Any | None = None,
    ) -> None:
        self.n_splits = n_splits
        self.purge_samples = purge_samples
        self.embargo_samples = embargo_samples
        self.sort_timestamps = sort_timestamps
        self.group_isolation = group_isolation
        self._timestamps = timestamps
        self._label_end_times = label_end_times
        self.last_meta_: dict[str, Any] = {}

    def get_n_splits(self, X: Any = None, y: Any = None, groups: Any = None) -> int:
        return self.n_splits

    def split(
        self,
        X: np.ndarray | pd.DataFrame,
        y: np.ndarray | list[Any] | None = None,
        groups: np.ndarray | None = None,
        *,
        timestamps: Any | None = None,
        label_end_times: Any | None = None,
    ) -> list[tuple[np.ndarray, np.ndarray]]:
        eff_ts = timestamps if timestamps is not None else self._timestamps
        if eff_ts is None:
            raise ValueError("PanelTimeSeriesSplit requires `timestamps` either at init or in split().")
        eff_end = label_end_times if label_end_times is not None else self._label_end_times
        y_arr = np.asarray(y) if y is not None else np.zeros(len(X), dtype=int)
        cv_mode = "grouped_walk_forward" if (self.group_isolation and groups is not None) else "panel_walk_forward"
        splits, _, meta = TransferabilityEngine._build_splits_with_meta(
            X,
            y_arr,
            is_clf=y is not None and len(np.unique(y_arr)) <= 10,
            groups=groups,
            cv_strategy=cv_mode,
            n_splits=self.n_splits,
            purge_samples=self.purge_samples,
            embargo_samples=self.embargo_samples,
            seed=42,
            timestamps=eff_ts,
            label_end_times=eff_end,
            require_timestamps=True,
            sort_timestamps=self.sort_timestamps,
        )
        self.last_meta_ = meta
        return splits
