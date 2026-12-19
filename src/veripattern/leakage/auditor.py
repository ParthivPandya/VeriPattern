"""12-check ML data & evaluation leakage auditor mapped to the L1-L8 taxonomy with honest not-evaluated semantics."""

from __future__ import annotations

import hashlib
import html
import re
from datetime import date
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pandas as pd
from pydantic import BaseModel, Field
from scipy.stats import spearmanr
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, r2_score, roc_auc_score
from sklearn.model_selection import KFold, StratifiedKFold
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

from veripattern.config import SuppressionRule, VeriPatternConfig, load_veripattern_config
from veripattern.leakage.taxonomy import get_taxonomy_for_check

_TARGET_NAME_PATTERNS = re.compile(
    r"(^|_)(target|label|y_true|ground_truth|outcome|leak|leaked|churned_flag|default_flag)($|_)",
    re.IGNORECASE,
)
_FUTURE_NAME_PATTERNS = re.compile(
    r"(^|_)(future|lead|next_step|next_day|next_month|t_plus_|post_event|post_treatment|after_)(_|$|[0-9])",
    re.IGNORECASE,
)
_ROLLING_COL_PATTERNS = re.compile(r"(_lag_?\d+|_roll_|rolling_mean|rolling_std|window_\d+)", re.IGNORECASE)
_TE_NAME_PATTERNS = re.compile(
    r"(^|_)(target_enc|target_encoded|te_|_te|oof_mean|target_mean|agg_mean|group_mean|label_mean)($|_)",
    re.IGNORECASE,
)
_GROUP_CANDIDATE_PATTERNS = re.compile(
    r"(^|_)(id|patient|subject|user|customer|client|account|entity|session|machine|device|unit|hospital|clinic|ticker|symbol|cohort)(_id|$|_)",
    re.IGNORECASE,
)
_TS_CANDIDATE_PATTERNS = re.compile(
    r"(^|_)(timestamp|datetime|date|time|created_at|updated_at|event_time|recorded_at|ts)(_|$)",
    re.IGNORECASE,
)


def _walk_sklearn_estimators(objs: list[Any] | None) -> list[Any]:
    """Recursively expand Pipeline and ColumnTransformer hierarchies so nested fitted steps are never missed."""
    visited: list[Any] = []
    stack = list(objs or [])
    seen_ids: set[int] = set()
    while stack:
        obj = stack.pop(0)
        if obj is None or isinstance(obj, str) or id(obj) in seen_ids:
            continue
        seen_ids.add(id(obj))
        visited.append(obj)
        steps = getattr(obj, "steps", None)
        if isinstance(steps, (list, tuple)):
            stack.extend(step for _, step in steps)
        named_steps = getattr(obj, "named_steps", None)
        if isinstance(named_steps, dict) and not steps:
            stack.extend(named_steps.values())
        transformers = getattr(obj, "transformers_", None) or getattr(obj, "transformers", None)
        if isinstance(transformers, (list, tuple)):
            for item in transformers:
                if isinstance(item, (list, tuple)) and len(item) >= 2:
                    stack.append(item[1])
    return visited


class LeakageCheckResult(BaseModel):
    """Outcome for one individual leakage diagnostic check."""

    check_id: str
    name: str
    taxonomy_id: str = "L1"
    taxonomy_category: str = "Target & Proxy Column Leakage"
    status: Literal["pass", "warn", "fail", "not_evaluated"]
    severity: Literal["low", "medium", "high", "critical"]
    is_heuristic: bool = False
    suppressed: bool = False
    suppression_reason: str | None = None
    suppression_metadata: dict[str, Any] = Field(default_factory=dict)
    required_inputs: list[str] = Field(default_factory=list)
    missing_inputs: list[str] = Field(default_factory=list)
    evidence: dict[str, Any] = Field(default_factory=dict)
    plain_language_explanation: str
    remediation: str = ""


class LeakageAuditReport(BaseModel):
    """Structured audit summarizing all ML leakage checks without silent pass-by-omission."""

    passed: bool
    has_failures: bool = False
    overall_assessment: Literal["NO_KNOWN_ISSUES", "ISSUES_FOUND", "INSUFFICIENT_EVIDENCE"]
    risk_level: Literal["low", "medium", "high", "critical", "unknown"]
    checks_evaluated: int = 0
    checks_not_evaluated: int = 0
    evidence_coverage_pct: float = 0.0
    missing_inputs: list[str] = Field(default_factory=list)
    heuristic_checks: list[str] = Field(default_factory=list)
    suppressed_checks: list[dict[str, Any]] = Field(default_factory=list)
    has_suppressions: bool = False
    drift_assessment: dict[str, Any] = Field(default_factory=dict)
    inferred_group_candidates: list[str] = Field(default_factory=list)
    inferred_timestamp_candidates: list[str] = Field(default_factory=list)
    limitations_notice: str = (
        "LeakageAuditor runs deterministic and heuristic risk diagnostics; evaluated passing checks mean "
        "no known risk pattern was detected across supplied inputs, not mathematical proof that all leakage is absent."
    )
    checks: list[LeakageCheckResult] = Field(default_factory=list)
    flagged_columns: list[str] = Field(default_factory=list)
    overlap_metrics: dict[str, float] = Field(default_factory=dict)
    summary: str

    def _repr_html_(self) -> str:
        """Render rich Jupyter HTML representation for notebook inspection."""
        cls = "ok" if self.overall_assessment == "NO_KNOWN_ISSUES" else ("fail" if self.has_failures else "not_evaluated")

        def _bg(status: str) -> str:
            if status in ("ok", "pass"):
                return "#166534"
            if status == "warn":
                return "#854d0e"
            if status == "fail":
                return "#991b1b"
            return "#334155"

        rows = "".join(
            f"<tr><td><code>{html.escape(c.taxonomy_id)}</code></td>"
            f"<td><code>{html.escape(c.check_id)}</code></td>"
            f"<td>{html.escape(c.name)}</td>"
            f"<td><span style='padding:2px 8px;border-radius:10px;background:{'#475569' if c.suppressed else _bg(c.status)};color:#fff;font-size:11px;'>"
            f"{html.escape('SUPPRESSED' if c.suppressed else c.status.upper())}</span></td>"
            f"<td>{html.escape(c.plain_language_explanation)}</td></tr>"
            for c in self.checks
        )
        return (
            f"<div style='font-family:system-ui,sans-serif;border:1px solid #334155;border-radius:8px;padding:12px;background:#0f172a;color:#e2e8f0;'>"
            f"<div style='font-weight:700;font-size:15px;margin-bottom:6px;'>VeriPattern Leakage Audit "
            f"<span style='padding:2px 8px;border-radius:10px;background:{_bg(cls)};color:#fff;font-size:12px;'>"
            f"{html.escape(self.overall_assessment)}</span> ({self.checks_evaluated}/{len(self.checks)} evaluated, {self.evidence_coverage_pct:.0f}% coverage)</div>"
            f"<div style='font-size:13px;color:#cbd5e1;margin-bottom:8px;'>{html.escape(self.summary)}</div>"
            f"<table style='width:100%;border-collapse:collapse;font-size:12px;'>"
            f"<thead><tr><th align='left'>Tax</th><th align='left'>Check</th><th align='left'>Name</th><th align='left'>Status</th><th align='left'>Detail</th></tr></thead>"
            f"<tbody>{rows}</tbody></table></div>"
        )


def _to_dataframe(data: Any) -> pd.DataFrame:
    if isinstance(data, pd.DataFrame):
        return data.copy()
    if hasattr(data, "to_pandas") and callable(data.to_pandas):
        converted = data.to_pandas()
        if isinstance(converted, pd.DataFrame):
            return converted.copy()
    arr = np.asarray(data)
    if arr.ndim == 1:
        arr = arr.reshape(-1, 1)
    return pd.DataFrame(arr, columns=[f"f_{i}" for i in range(arr.shape[1])])


def _row_hashes(df: pd.DataFrame) -> list[str]:
    hashes: list[str] = []
    for row in df.itertuples(index=False, name=None):
        norm = tuple(
            round(float(v), 6) if isinstance(v, (int, float, np.floating, np.integer)) and np.isfinite(float(v)) else str(v)
            for v in row
        )
        hashes.append(hashlib.sha256(repr(norm).encode("utf-8")).hexdigest())
    return hashes


def _sample_rows(arr: np.ndarray, max_rows: int = 1000) -> np.ndarray:
    if len(arr) <= max_rows:
        return arr
    idx = np.linspace(0, len(arr) - 1, num=max_rows, dtype=int)
    return arr[idx]


def _sample_indices(n_rows: int, max_rows: int = 1500) -> np.ndarray:
    if n_rows <= max_rows:
        return np.arange(n_rows, dtype=int)
    return np.linspace(0, n_rows - 1, num=max_rows, dtype=int)


def _infer_target_kind(y_np: np.ndarray) -> tuple[bool, bool, np.ndarray]:
    """Return (is_classification, is_binary, numeric_y)."""
    if y_np.dtype.kind in ("U", "S", "O", "b"):
        y_enc, uniq_raw = pd.factorize(y_np, sort=True)
        return True, len(uniq_raw) == 2, y_enc.astype(float)
    y_float = np.asarray(y_np, dtype=float).ravel()
    finite = y_float[np.isfinite(y_float)]
    uniq = np.unique(finite)
    is_discrete = len(uniq) <= 20 and np.all(np.equal(np.mod(uniq, 1.0), 0.0))
    if is_discrete:
        return True, len(uniq) == 2, y_float
    return False, False, y_float


def _single_feature_nonlinear_score(
    vals: np.ndarray,
    y_arr: np.ndarray,
    *,
    is_clf: bool,
    is_binary: bool,
) -> tuple[str, float]:
    """Evaluate single-feature non-linear predictability via rank AUC / CV depth-2 tree."""
    mask = np.isfinite(vals) & np.isfinite(y_arr)
    if mask.sum() < 25:
        return "insufficient", 0.0
    v = vals[mask]
    y = y_arr[mask]
    if np.std(v) <= 1e-12 or np.std(y) <= 1e-12:
        return "constant", 0.0

    if len(v) > 800:
        idx = _sample_indices(len(v), 800)
        v = v[idx]
        y = y[idx]

    if is_clf and is_binary:
        _, y_idx = np.unique(y, return_inverse=True)
        min_cls = int(np.bincount(y_idx).min())
        if min_cls < 8:
            return "insufficient_class_count", 0.0
        auc_1d = float(roc_auc_score(y, v))
        sym_auc = max(auc_1d, 1.0 - auc_1d)
        best_score = sym_auc
        method = "single_feature_auc"
        if sym_auc < 0.99 and len(np.unique(v)) >= 4 and min_cls >= 8:
            v2 = v.reshape(-1, 1)
            try:
                # Quick 1-fit capacity upper bound (~0.3ms); run 3-fold CV only if signal is plausibly high
                dt_probe = DecisionTreeClassifier(max_depth=4, random_state=42).fit(v2, y_idx)
                in_auc = float(roc_auc_score(y_idx, dt_probe.predict_proba(v2)[:, 1]))
                if in_auc >= 0.85:
                    cv = StratifiedKFold(n_splits=min(3, min_cls), shuffle=True, random_state=42)
                    fold_aucs: list[float] = []
                    for tr_i, te_i in cv.split(v2, y_idx):
                        dt = DecisionTreeClassifier(max_depth=4, random_state=42).fit(v2[tr_i], y_idx[tr_i])
                        probs = dt.predict_proba(v2[te_i])[:, 1]
                        fold_aucs.append(float(roc_auc_score(y_idx[te_i], probs)))
                    t_auc = float(np.mean(fold_aucs)) if fold_aucs else 0.0
                    if np.isfinite(t_auc) and t_auc > best_score:
                        best_score = t_auc
                        method = "depth4_tree_cv_auc"
            except (ValueError, TypeError):
                return method, best_score
        return method, best_score

    if is_clf:
        classes, y_idx = np.unique(y, return_inverse=True)
        counts = np.bincount(y_idx)
        n_cls = len(classes)
        if counts.min() >= 3 and n_cls >= 2:
            v2 = v.reshape(-1, 1)
            cv = StratifiedKFold(n_splits=min(3, int(counts.min())), shuffle=True, random_state=42)
            fold_bals: list[float] = []
            try:
                for tr_i, te_i in cv.split(v2, y_idx):
                    dt = DecisionTreeClassifier(max_depth=2, random_state=42).fit(v2[tr_i], y_idx[tr_i])
                    fold_bals.append(float(balanced_accuracy_score(y_idx[te_i], dt.predict(v2[te_i]))))
                raw_bal = float(np.mean(fold_bals))
                chance = 1.0 / max(2, n_cls)
                norm = max(0.0, (raw_bal - chance) / max(1e-9, 1.0 - chance))
                return "depth2_tree_norm_bal_acc", norm
            except (ValueError, TypeError):
                return "multiclass_skipped", 0.0
        return "multiclass_skipped", 0.0

    rho_raw = abs(float(spearmanr(v, y).statistic))
    best_r = rho_raw if np.isfinite(rho_raw) else 0.0
    best_method = "spearman_rho"
    if len(v) >= 25:
        v2 = v.reshape(-1, 1)
        cv_r = KFold(n_splits=3, shuffle=True, random_state=42)
        fold_r2s: list[float] = []
        try:
            for tr_i, te_i in cv_r.split(v2):
                dt = DecisionTreeRegressor(max_depth=2, random_state=42).fit(v2[tr_i], y[tr_i])
                fold_r2s.append(float(r2_score(y[te_i], dt.predict(v2[te_i]))))
            r2_cv = float(np.mean(fold_r2s))
            if np.isfinite(r2_cv) and r2_cv > best_r:
                best_r = r2_cv
                best_method = "depth2_tree_cv_r2"
        except (ValueError, TypeError):
            return best_method, best_r
    return best_method, best_r


def _categorical_nonlinear_proxy_score(col_s: pd.Series, y_arr: np.ndarray) -> float:
    """Out-of-fold normalized predictive accuracy for a discrete/string feature predicting target `y`."""
    valid = col_s.notna().to_numpy() & np.isfinite(y_arr)
    if valid.sum() < 20:
        return 0.0
    cats = col_s.iloc[valid].astype(str).to_numpy()
    y_sub = y_arr[valid]
    if len(np.unique(cats)) < 2 or len(np.unique(cats)) > max(2, int(0.6 * len(cats))):
        return 0.0
    if len(np.unique(y_sub)) > 20:
        return 0.0

    idx = _sample_indices(len(cats), 1500)
    cats = cats[idx]
    y_sub = y_sub[idx]
    _, counts = np.unique(y_sub, return_counts=True)
    maj_acc = float(counts.max() / max(1, len(y_sub)))
    if 1.0 - maj_acc < 0.05:
        return 0.0

    kf = KFold(n_splits=3, shuffle=True, random_state=42)
    correct = 0
    total = 0
    global_maj = float(pd.Series(y_sub).mode().iloc[0])
    for tr_i, te_i in kf.split(cats):
        df_tr = pd.DataFrame({"c": cats[tr_i], "y": y_sub[tr_i]})
        mapping = df_tr.groupby("c")["y"].agg(lambda s: s.mode().iloc[0]).to_dict()
        preds = np.array([mapping.get(c, global_maj) for c in cats[te_i]])
        correct += int((preds == y_sub[te_i]).sum())
        total += len(te_i)
    oof_acc = correct / max(1, total)
    return max(0.0, (oof_acc - maj_acc) / max(1e-9, 1.0 - maj_acc))


def _infer_candidate_columns(df_features: pd.DataFrame) -> tuple[list[str], list[str]]:
    """Infer candidate entity/group ID columns and datetime/timestamp columns without mutating inputs."""
    group_cands: list[str] = []
    ts_cands: list[str] = []
    n = len(df_features)
    for col in df_features.columns:
        cname = str(col)
        s = df_features[col]
        if pd.api.types.is_datetime64_any_dtype(s):
            ts_cands.append(cname)
            continue
        if _TS_CANDIDATE_PATTERNS.search(cname):
            ts_cands.append(cname)
            continue
        if s.dtype == object or pd.api.types.is_string_dtype(s):
            sample = s.dropna().astype(str).head(25)
            if len(sample) >= 5 and sample.str.match(r"^\d{4}-\d{2}-\d{2}").mean() >= 0.8:
                ts_cands.append(cname)
                continue

        if _GROUP_CANDIDATE_PATTERNS.search(cname):
            if n >= 6 and s.nunique(dropna=True) < max(2, int(0.9 * n)):
                group_cands.append(cname)
        elif (s.dtype == object or pd.api.types.is_string_dtype(s) or pd.api.types.is_integer_dtype(s)) and n >= 10:
            nunq = int(s.nunique(dropna=True))
            if (
                2 <= nunq <= max(2, int(0.5 * n))
                and (n / max(1, nunq)) >= 2.0
                and not pd.api.types.is_bool_dtype(s)
                and (nunq >= 3 or s.dtype == object or pd.api.types.is_string_dtype(s))
            ):
                group_cands.append(cname)
    return group_cands, ts_cands


class LeakageAuditor:
    """
    Runs 12 deterministic & heuristic leakage diagnostics before model training or validation,
    mapped across the L1-L8 ML Leakage Taxonomy with honest `not_evaluated` semantics.
    """

    def _finalize_check(self, check: LeakageCheckResult, sup_map: dict[str, SuppressionRule]) -> LeakageCheckResult:
        tax = get_taxonomy_for_check(check.check_id)
        sup = sup_map.get(check.check_id)
        upd: dict[str, Any] = {
            "taxonomy_id": tax.taxonomy_id,
            "taxonomy_category": tax.name,
        }
        if sup is not None and check.status in ("fail", "warn"):
            active = True
            reject_reason: str | None = None
            if not str(sup.reason or "").strip():
                active = False
                reject_reason = "missing suppression reason"
            elif not all(str(value or "").strip() for value in (sup.owner, sup.issue_ref, sup.expires)):
                active = False
                reject_reason = "missing suppression owner, issue reference, or expiry"
            elif sup.expires:
                try:
                    if date.fromisoformat(sup.expires) < date.today():
                        active = False
                        reject_reason = f"suppression expired on {sup.expires}"
                except ValueError:
                    # Fail CLOSED on invalid expiry date: never treat unparseable expiry as active
                    active = False
                    reject_reason = f"invalid expiry date '{sup.expires}' (fail-closed)"
            if active:
                meta = {
                    "reason": sup.reason,
                    "owner": sup.owner,
                    "issue_ref": sup.issue_ref,
                    "approved_by": sup.approved_by,
                    "expires": sup.expires,
                    "original_status": check.status,
                }
                gov_ok = bool(sup.owner and sup.expires and sup.issue_ref)
                upd["suppressed"] = True
                upd["suppression_reason"] = sup.reason
                upd["suppression_metadata"] = meta
                upd["evidence"] = {
                    **check.evidence,
                    "suppressed_original_status": check.status,
                    "suppression_reason": sup.reason,
                    "suppression_owner": sup.owner,
                    "suppression_issue_ref": sup.issue_ref,
                    "suppression_expires": sup.expires,
                    "governance_complete": gov_ok,
                }
                upd["status"] = "warn"  # Suppressed checks downgrade to governed warn so they are never indistinguishable from clean PASS
                upd["severity"] = "low"
                gov_tag = f"owner={sup.owner or 'UNSPECIFIED'}, expires={sup.expires or 'UNSPECIFIED'}, issue={sup.issue_ref or 'NONE'}"
                upd["plain_language_explanation"] = (
                    f"[SUPPRESSED ({gov_tag}): {sup.reason}] Original finding ({check.status}): {check.plain_language_explanation}"
                )
            elif reject_reason:
                upd["plain_language_explanation"] = (
                    f"[SUPPRESSION REJECTED: {reject_reason}] {check.plain_language_explanation}"
                )
        return check.model_copy(update=upd)

    def audit(
        self,
        X: Any,
        y: Any | None = None,
        *,
        X_test: Any | None = None,
        y_test: Any | None = None,
        timestamps: Any | None = None,
        timestamp_column: str | None = None,
        target_column: str | None = None,
        groups: Any | None = None,
        groups_test: Any | None = None,
        cv_strategy: str = "auto",
        forecast_horizon: int | None = None,
        preprocessors: list[Any] | None = None,
        feature_selectors: list[Any] | None = None,
        preselected_on_full_data: bool = False,
        independent_entities: bool = False,
        allow_shared_entities: bool = False,
        non_temporal: bool = False,
        run_adversarial_check: bool = True,
        check_target_encoding: bool = True,
        holdout_reuse_count: int | None = None,
        additional_checks: list[LeakageCheckResult] | None = None,
        config: VeriPatternConfig | str | Path | None = None,
        target_corr_threshold: float | None = None,
        target_warn_threshold: float | None = None,
        stump_auc_fail_threshold: float | None = None,
        stump_auc_warn_threshold: float | None = None,
        duplicate_warn_threshold: float | None = None,
        duplicate_fail_threshold: float | None = None,
        adversarial_auc_warn_threshold: float | None = None,
        adversarial_auc_fail_threshold: float | None = None,
    ) -> LeakageAuditReport:
        cfg = (
            config
            if isinstance(config, VeriPatternConfig)
            else load_veripattern_config(config)
        )
        th = cfg.thresholds
        eff_corr_fail = float(target_corr_threshold if target_corr_threshold is not None else th.target_corr_threshold)
        eff_corr_warn = float(target_warn_threshold if target_warn_threshold is not None else th.target_warn_threshold)
        eff_auc_fail = float(stump_auc_fail_threshold if stump_auc_fail_threshold is not None else th.stump_auc_fail_threshold)
        eff_auc_warn = float(stump_auc_warn_threshold if stump_auc_warn_threshold is not None else th.stump_auc_warn_threshold)
        eff_r2_fail = float(th.tree_r2_fail_threshold)
        eff_r2_warn = float(th.tree_r2_warn_threshold)
        eff_dup_warn = float(duplicate_warn_threshold if duplicate_warn_threshold is not None else th.duplicate_warn_threshold)
        eff_dup_fail = float(duplicate_fail_threshold if duplicate_fail_threshold is not None else th.duplicate_fail_threshold)
        eff_adv_warn = float(adversarial_auc_warn_threshold if adversarial_auc_warn_threshold is not None else th.adversarial_auc_warn_threshold)
        eff_adv_fail = float(adversarial_auc_fail_threshold if adversarial_auc_fail_threshold is not None else th.adversarial_auc_fail_threshold)
        sup_map = {s.check_id: s for s in cfg.suppressions}

        df = _to_dataframe(X)
        flagged_cols: set[str] = set()
        raw_checks: list[LeakageCheckResult] = []
        overlap_metrics: dict[str, float] = {}

        ts_series: pd.Series | None = None
        if timestamps is not None:
            ts_series = pd.Series(timestamps)
        elif timestamp_column and timestamp_column in df.columns:
            ts_series = df[timestamp_column]
            df = df.drop(columns=[timestamp_column])

        if target_column and target_column in df.columns:
            if y is None:
                y = df[target_column].to_numpy()
            flagged_cols.add(target_column)
            df_features = df.drop(columns=[target_column])
        else:
            df_features = df

        df_test_clean: pd.DataFrame | None = None
        if X_test is not None:
            df_test_clean = _to_dataframe(X_test)
            drop_te = [c for c in (target_column, timestamp_column) if c and c in df_test_clean.columns]
            if drop_te:
                df_test_clean = df_test_clean.drop(columns=drop_te)

        num_df = df_features.select_dtypes(include=[np.number, "bool"])
        inferred_groups, inferred_ts = _infer_candidate_columns(df_features)

        # ------------------------------------------------------------------
        # 1. Target & Non-Linear Single-Feature Proxy Leakage [L1, heuristic]
        # ------------------------------------------------------------------
        suspicious_target_cols: list[str] = []
        extreme_corr_cols: list[dict[str, Any]] = []
        warn_corr_cols: list[dict[str, Any]] = []
        nonlinear_fail_cols: list[dict[str, Any]] = []
        nonlinear_warn_cols: list[dict[str, Any]] = []

        for col in df_features.columns:
            if _TARGET_NAME_PATTERNS.search(str(col)):
                suspicious_target_cols.append(str(col))
                flagged_cols.add(str(col))

        corr_evaluated = False
        if y is not None:
            y_np = np.asarray(y)
            is_clf, is_binary, y_arr = _infer_target_kind(y_np)
            if len(y_arr) == len(df_features) and np.std(y_arr) > 1e-12:
                corr_evaluated = True
                for col in num_df.columns:
                    vals = num_df[col].to_numpy(dtype=float)
                    mask = np.isfinite(vals) & np.isfinite(y_arr)
                    if mask.sum() < 5 or np.std(vals[mask]) <= 1e-12 or np.std(y_arr[mask]) <= 1e-12:
                        continue
                    corr = float(abs(np.corrcoef(vals[mask], y_arr[mask])[0, 1]))
                    if np.isfinite(corr):
                        if corr >= eff_corr_fail:
                            extreme_corr_cols.append({"column": str(col), "abs_corr": round(corr, 5)})
                            flagged_cols.add(str(col))
                        elif corr >= eff_corr_warn:
                            warn_corr_cols.append({"column": str(col), "abs_corr": round(corr, 5)})
                            flagged_cols.add(str(col))

                    method, nl_score = _single_feature_nonlinear_score(vals, y_arr, is_clf=is_clf, is_binary=is_binary)
                    fail_lim = eff_auc_fail if is_clf else eff_r2_fail
                    warn_lim = eff_auc_warn if is_clf else eff_r2_warn
                    if nl_score >= fail_lim:
                        nonlinear_fail_cols.append({"column": str(col), "method": method, "score": round(nl_score, 5), "abs_corr": round(corr if np.isfinite(corr) else 0.0, 5)})
                        flagged_cols.add(str(col))
                    elif nl_score >= warn_lim:
                        nonlinear_warn_cols.append({"column": str(col), "method": method, "score": round(nl_score, 5), "abs_corr": round(corr if np.isfinite(corr) else 0.0, 5)})
                        flagged_cols.add(str(col))

                cat_cols = [c for c in df_features.columns if c not in num_df.columns and str(c) not in inferred_ts]
                for col in cat_cols:
                    cat_score = _categorical_nonlinear_proxy_score(df_features[col], y_arr)
                    if cat_score >= eff_auc_fail:
                        nonlinear_fail_cols.append({"column": str(col), "method": "categorical_oof_norm_acc", "score": round(cat_score, 5)})
                        flagged_cols.add(str(col))
                    elif cat_score >= eff_auc_warn:
                        nonlinear_warn_cols.append({"column": str(col), "method": "categorical_oof_norm_acc", "score": round(cat_score, 5)})
                        flagged_cols.add(str(col))

        if suspicious_target_cols or extreme_corr_cols or nonlinear_fail_cols:
            hit_cols = suspicious_target_cols or [c["column"] for c in (extreme_corr_cols + nonlinear_fail_cols)]
            raw_checks.append(
                LeakageCheckResult(
                    check_id="target_leakage",
                    name="Target / Proxy Column Leakage",
                    status="fail",
                    severity="critical",
                    is_heuristic=True,
                    required_inputs=["X", "y"],
                    evidence={
                        "name_hits": suspicious_target_cols,
                        "extreme_correlations": extreme_corr_cols,
                        "nonlinear_single_feature_proxies": nonlinear_fail_cols,
                        "corr_evaluated": corr_evaluated,
                    },
                    plain_language_explanation=(
                        f"Detected probable target proxy columns ({hit_cols}) via column naming, linear correlation, "
                        "or single-feature non-linear separation (ROC-AUC / depth-2 tree). A single feature separating the outcome this cleanly often leaks post-event information."
                    ),
                    remediation="Remove post-outcome proxies/thresholded labels and audit provenance before splitting.",
                )
            )
        elif not corr_evaluated:
            raw_checks.append(
                LeakageCheckResult(
                    check_id="target_leakage",
                    name="Target / Proxy Column Leakage",
                    status="not_evaluated",
                    severity="medium",
                    is_heuristic=True,
                    required_inputs=["X", "y"],
                    missing_inputs=["y"] if y is None else ["features_with_target_variance"],
                    evidence={"name_hits": [], "corr_evaluated": False},
                    plain_language_explanation="Scanned feature names, but statistical/non-linear proxy detection requires target `y` with non-zero variance.",
                    remediation="Supply target vector `y` (or `target='...'`) to enable feature-target proxy detection.",
                )
            )
        elif warn_corr_cols or nonlinear_warn_cols:
            raw_checks.append(
                LeakageCheckResult(
                    check_id="target_leakage",
                    name="Target / Proxy Column Leakage",
                    status="warn",
                    severity="high",
                    is_heuristic=True,
                    required_inputs=["X", "y"],
                    evidence={
                        "high_correlations": warn_corr_cols,
                        "nonlinear_high_predictors": nonlinear_warn_cols,
                        "corr_evaluated": True,
                    },
                    plain_language_explanation=(
                        f"Features {[c['column'] for c in (warn_corr_cols + nonlinear_warn_cols)]} carry very strong standalone predictive signal "
                        f"(high linear |r| or single-feature AUC >= {eff_auc_warn}). Verify they are strictly available at prediction time."
                    ),
                    remediation="Audit data collection timestamp of strong predictors to confirm pre-outcome availability.",
                )
            )
        else:
            raw_checks.append(
                LeakageCheckResult(
                    check_id="target_leakage",
                    name="Target / Proxy Column Leakage",
                    status="pass",
                    severity="low",
                    is_heuristic=True,
                    required_inputs=["X", "y"],
                    evidence={"corr_evaluated": True, "nonlinear_checked": True},
                    plain_language_explanation="No target-named columns, linear near-identities, or single-feature non-linear proxies detected.",
                )
            )

        # ------------------------------------------------------------------
        # 2. Future information / reverse causality & candidate timestamps [L2]
        # ------------------------------------------------------------------
        future_name_hits = [str(c) for c in df_features.columns if _FUTURE_NAME_PATTERNS.search(str(c))]
        ts_issues: list[str] = []
        if ts_series is not None:
            parsed = pd.to_datetime(ts_series, errors="coerce")
            if parsed.isna().any():
                ts_issues.append("unparseable_or_missing_timestamps")
            elif not parsed.is_monotonic_increasing:
                ts_issues.append("non_monotonic_timestamps")
        for c in future_name_hits:
            flagged_cols.add(c)
        if future_name_hits or ts_issues:
            raw_checks.append(
                LeakageCheckResult(
                    check_id="future_leakage",
                    name="Future Information & Temporal Ordering",
                    status="fail",
                    severity="critical",
                    required_inputs=["X", "timestamps"],
                    evidence={"future_columns": future_name_hits, "timestamp_issues": ts_issues, "timestamps_supplied": ts_series is not None},
                    plain_language_explanation="Detected future-named attributes or non-monotonic timestamps risking reverse-causality leakage.",
                    remediation="Sort chronologically by timestamp, drop future/lead fields, and use forward-only imputation.",
                )
            )
        elif ts_series is None and not non_temporal:
            cand_msg = (
                f" Detected candidate timestamp column(s) {inferred_ts}; pass `timestamp='{inferred_ts[0]}'`."
                if inferred_ts
                else ""
            )
            raw_checks.append(
                LeakageCheckResult(
                    check_id="future_leakage",
                    name="Future Information & Temporal Ordering",
                    status="not_evaluated",
                    severity="medium",
                    required_inputs=["timestamps"],
                    missing_inputs=["timestamps"],
                    evidence={"future_columns": [], "timestamps_supplied": False, "inferred_timestamp_candidates": inferred_ts},
                    plain_language_explanation=(
                        "Chronological ordering could not be verified because `timestamps` were not supplied "
                        f"(pass `non_temporal=True` for static snapshots).{cand_msg}"
                    ),
                    remediation=(
                        f"Pass `timestamp='{inferred_ts[0]}'` or `non_temporal=True`."
                        if inferred_ts
                        else "Supply explicit `timestamps=...` (or pass `non_temporal=True` if dataset has no time dimension)."
                    ),
                )
            )
        else:
            raw_checks.append(
                LeakageCheckResult(
                    check_id="future_leakage",
                    name="Future Information & Temporal Ordering",
                    status="pass",
                    severity="low",
                    required_inputs=["timestamps"] if not non_temporal else ["X"],
                    evidence={"timestamps_verified": ts_series is not None, "non_temporal": non_temporal},
                    plain_language_explanation=(
                        "Chronological timestamps verified monotonic and no future-named fields detected."
                        if ts_series is not None
                        else "Static non-temporal snapshot verified free of future-named attributes."
                    ),
                )
            )

        # ------------------------------------------------------------------
        # 3. Train/test exact & near-duplicate row overlap [L6]
        # ------------------------------------------------------------------
        if df_test_clean is not None:
            h_tr = _row_hashes(df_features)
            h_te = set(_row_hashes(df_test_clean))
            shared = sum(1 for h in h_tr if h in h_te)
            overlap_ratio = shared / max(1, len(h_tr))
            overlap_metrics["train_test_row_overlap"] = round(overlap_ratio, 4)

            near_cross = 0
            if shared == 0 and not num_df.empty and df_features.shape[1] >= 2:
                num_te = df_test_clean.select_dtypes(include=[np.number, "bool"])
                if num_te.shape[1] == num_df.shape[1] and len(num_te) > 0:
                    a_s = _sample_rows(num_df.to_numpy(dtype=float), 500)
                    b_s = _sample_rows(num_te.to_numpy(dtype=float), 500)
                    stds = np.nanstd(a_s, axis=0)
                    stds = np.where(stds > 1e-12, stds, 1.0)
                    a_n, b_n = a_s / stds, b_s / stds
                    if np.isfinite(a_n).all() and np.isfinite(b_n).all():
                        rms_d = np.linalg.norm(a_n[:, None, :] - b_n[None, :, :], axis=2) / np.sqrt(max(1, a_n.shape[1]))
                        min_d = rms_d.min(axis=0)
                        near_cross = int(((min_d >= 1e-7) & (min_d < 2.5e-2)).sum())
            overlap_metrics["train_test_near_duplicate_rows"] = float(near_cross)

            if shared > 0:
                raw_checks.append(
                    LeakageCheckResult(
                        check_id="train_test_overlap",
                        name="Train / Test Row Overlap",
                        status="fail",
                        severity="critical",
                        required_inputs=["X", "X_test"],
                        evidence={"overlapping_rows": shared, "overlap_ratio": round(overlap_ratio, 4)},
                        plain_language_explanation=f"Found {shared} identical rows shared between training and test splits ({overlap_ratio:.1%}).",
                        remediation="Deduplicate rows prior to splitting or partition strictly by entity/time.",
                    )
                )
            elif near_cross > 0:
                near_ratio = near_cross / max(1, len(df_test_clean))
                is_severe_near = near_cross >= 3 and near_ratio >= 0.08
                raw_checks.append(
                    LeakageCheckResult(
                        check_id="train_test_overlap",
                        name="Train / Test Row Overlap",
                        status="fail" if is_severe_near else "warn",
                        severity="critical" if is_severe_near else "high",
                        required_inputs=["X", "X_test"],
                        evidence={"overlapping_rows": 0, "near_duplicate_rows": near_cross, "near_duplicate_ratio": round(near_ratio, 4)},
                        plain_language_explanation=f"Detected {near_cross} sampled test rows ({near_ratio:.1%}) that are near-duplicates (RMS standardized distance < 2.5e-2) of training rows.",
                        remediation="Check for noisy re-recordings or duplicated records split across train and test.",
                    )
                )
            else:
                raw_checks.append(
                    LeakageCheckResult(
                        check_id="train_test_overlap",
                        name="Train / Test Row Overlap",
                        status="pass",
                        severity="low",
                        required_inputs=["X", "X_test"],
                        evidence={"overlapping_rows": 0, "near_duplicate_rows": 0, "overlap_ratio": 0.0},
                        plain_language_explanation="Zero exact or near-duplicate rows shared between training and test data.",
                    )
                )
        else:
            raw_checks.append(
                LeakageCheckResult(
                    check_id="train_test_overlap",
                    name="Train / Test Row Overlap",
                    status="not_evaluated",
                    severity="medium",
                    required_inputs=["X_test"],
                    missing_inputs=["X_test"],
                    plain_language_explanation="Not evaluated: `X_test` was not supplied, so inter-split exact and near-duplicate overlap could not be checked.",
                    remediation="Pass holdout/test features via `X_test=` or `test_data=` to verify train/test separation.",
                )
            )

        # ------------------------------------------------------------------
        # 4. Entity / group overlap + candidate group ID inference [L7]
        # ------------------------------------------------------------------
        if groups is not None and groups_test is not None:
            g_tr = set(np.asarray(groups).tolist())
            g_te = set(np.asarray(groups_test).tolist())
            shared_g = g_tr & g_te
            grp_ratio = len(shared_g) / max(1, len(g_te))
            overlap_metrics["group_overlap_ratio"] = round(grp_ratio, 4)
            if shared_g:
                raw_checks.append(
                    LeakageCheckResult(
                        check_id="group_overlap",
                        name="Entity / Group Split Overlap",
                        status="warn" if allow_shared_entities else "fail",
                        severity="medium" if allow_shared_entities else "high",
                        required_inputs=["groups", "groups_test"],
                        evidence={"shared_groups_count": len(shared_g), "shared_entities_allowed": allow_shared_entities},
                        plain_language_explanation=(
                            f"{len(shared_g)} entities recur across the split; the policy evaluates known entities, not unseen entities."
                            if allow_shared_entities else
                            f"{len(shared_g)} entity/group identifiers appear in both train and test sets, enabling entity memorization."
                        ),
                        remediation="Use a group-disjoint holdout if deployment targets unseen entities.",
                    )
                )
            else:
                raw_checks.append(
                    LeakageCheckResult(
                        check_id="group_overlap",
                        name="Entity / Group Split Overlap",
                        status="pass",
                        severity="low",
                        required_inputs=["groups", "groups_test"],
                        plain_language_explanation="Train and test entities/groups are completely disjoint.",
                    )
                )
        elif independent_entities:
            raw_checks.append(
                LeakageCheckResult(
                    check_id="group_overlap",
                    name="Entity / Group Split Overlap",
                    status="pass",
                    severity="low",
                    required_inputs=["groups", "groups_test"],
                    evidence={"independent_entities_attested": True},
                    plain_language_explanation="Caller explicitly declared observations correspond to independent entities with no grouping key.",
                )
            )
        else:
            inferred_overlap_hits: list[dict[str, Any]] = []
            if df_test_clean is not None and inferred_groups:
                for gcol in inferred_groups:
                    if gcol in df_features.columns and gcol in df_test_clean.columns:
                        vals_tr = set(df_features[gcol].dropna().tolist())
                        vals_te = set(df_test_clean[gcol].dropna().tolist())
                        ov = vals_tr & vals_te
                        if ov:
                            inferred_overlap_hits.append(
                                {
                                    "column": gcol,
                                    "shared_values": len(ov),
                                    "ratio_of_test_entities": round(len(ov) / max(1, len(vals_te)), 4),
                                }
                            )
                            flagged_cols.add(gcol)

            if inferred_overlap_hits:
                first_col = inferred_overlap_hits[0]["column"]
                is_id_named = bool(_GROUP_CANDIDATE_PATTERNS.search(first_col))
                raw_checks.append(
                    LeakageCheckResult(
                        check_id="group_overlap",
                        name="Entity / Group Split Overlap",
                        status="fail" if is_id_named else "warn",
                        severity="high",
                        is_heuristic=True,
                        required_inputs=["groups", "groups_test"],
                        evidence={"inferred_group_overlap": inferred_overlap_hits},
                        plain_language_explanation=(
                            f"Inferred entity/group column '{first_col}' shares {inferred_overlap_hits[0]['shared_values']} values across train and test "
                            f"even though `groups=` was omitted ({inferred_overlap_hits[0]['ratio_of_test_entities']:.1%} of test entities)."
                        ),
                        remediation=f"Switch to GroupKFold / group split and pass `groups='{first_col}'`.",
                    )
                )
            else:
                missing_grp = [name for name, val in (("groups", groups), ("groups_test", groups_test)) if val is None]
                sug = f" Detected candidate entity column(s) {inferred_groups}; pass `groups='{inferred_groups[0]}'`." if inferred_groups else ""
                raw_checks.append(
                    LeakageCheckResult(
                        check_id="group_overlap",
                        name="Entity / Group Split Overlap",
                        status="not_evaluated",
                        severity="medium",
                        required_inputs=["groups", "groups_test"],
                        missing_inputs=missing_grp,
                        evidence={"inferred_group_candidates": inferred_groups},
                        plain_language_explanation=(
                            f"Not evaluated: entity/group partition IDs were not supplied (entity leakage cannot be ruled out).{sug}"
                        ),
                        remediation=(
                            f"Pass `groups='{inferred_groups[0]}'` or `independent_entities=True`."
                            if inferred_groups
                            else "Supply `groups` and `groups_test` (or set `independent_entities=True` for independent subjects)."
                        ),
                    )
                )

        # ------------------------------------------------------------------
        # 5. Duplicate row inflation check [L6]
        # ------------------------------------------------------------------
        if len(df_features) == 0:
            raw_checks.append(
                LeakageCheckResult(
                    check_id="duplicate_rows",
                    name="Duplicate Row Inflation",
                    status="not_evaluated",
                    severity="medium",
                    required_inputs=["X"],
                    missing_inputs=["non_empty_X"],
                    plain_language_explanation="Not evaluated: input dataset contains zero rows.",
                )
            )
        else:
            dup_count = int(df_features.duplicated().sum())
            dup_ratio = dup_count / max(1, len(df_features))
            overlap_metrics["duplicate_row_ratio"] = round(dup_ratio, 4)
            if dup_ratio >= eff_dup_fail:
                raw_checks.append(
                    LeakageCheckResult(
                        check_id="duplicate_rows",
                        name="Duplicate Row Inflation",
                        status="fail",
                        severity="high",
                        required_inputs=["X"],
                        evidence={"duplicate_rows": dup_count, "duplicate_ratio": round(dup_ratio, 4)},
                        plain_language_explanation=f"{dup_ratio:.1%} of rows ({dup_count}) are exact duplicates, leaking copies across K-Fold splits.",
                        remediation="Deduplicate rows or group identical records before splitting.",
                    )
                )
            elif dup_ratio >= eff_dup_warn:
                raw_checks.append(
                    LeakageCheckResult(
                        check_id="duplicate_rows",
                        name="Duplicate Row Inflation",
                        status="warn",
                        severity="medium",
                        required_inputs=["X"],
                        evidence={"duplicate_rows": dup_count, "duplicate_ratio": round(dup_ratio, 4)},
                        plain_language_explanation=f"{dup_ratio:.1%} duplicate rows detected; review repeated measurements.",
                        remediation="Consider deduplication or GroupKFold.",
                    )
                )
            else:
                raw_checks.append(
                    LeakageCheckResult(
                        check_id="duplicate_rows",
                        name="Duplicate Row Inflation",
                        status="pass",
                        severity="low",
                        required_inputs=["X"],
                        evidence={"duplicate_rows": dup_count, "duplicate_ratio": round(dup_ratio, 4)},
                        plain_language_explanation="Duplicate row rate is within safe bounds.",
                    )
                )

        # ------------------------------------------------------------------
        # 6. Pre-Split Global Scaling / Imputation check [L3, heuristic]
        # ------------------------------------------------------------------
        expanded_preprocs = _walk_sklearn_estimators(preprocessors)
        prefit_preprocs = [
            type(p).__name__
            for p in expanded_preprocs
            if any(
                hasattr(p, attr)
                for attr in ("mean_", "scale_", "statistics_", "n_samples_seen_", "data_min_", "categories_", "idf_", "encodings_")
            )
        ]
        global_scaled_suspect = False
        prescaled_array_suspect = False
        if df_test_clean is not None and not num_df.empty:
            num_te = df_test_clean.select_dtypes(include=[np.number, "bool"])
            if num_te.shape[1] == num_df.shape[1] and len(num_df) >= 10 and len(num_te) >= 10:
                combined = np.vstack([num_df.to_numpy(dtype=float), num_te.to_numpy(dtype=float)])
                if np.isfinite(combined).all():
                    col_means_comb = np.mean(combined, axis=0)
                    col_stds_comb = np.std(combined, axis=0)
                    col_means_tr = np.mean(num_df.to_numpy(dtype=float), axis=0)
                    if (
                        np.all(np.abs(col_means_comb) < 1e-6)
                        and np.all(np.abs(col_stds_comb - 1.0) < 1e-3)
                        and np.any(np.abs(col_means_tr) > 0.03)
                    ):
                        global_scaled_suspect = True

        if not prefit_preprocs and not global_scaled_suspect and num_df.shape[1] >= 2 and len(num_df) >= 20:
            arr_num = num_df.to_numpy(dtype=float)
            if np.isfinite(arr_num).all():
                m_tr = np.mean(arr_num, axis=0)
                s_tr = np.std(arr_num, axis=0)
                lo_tr = np.min(arr_num, axis=0)
                hi_tr = np.max(arr_num, axis=0)
                is_exact_z = np.all(np.abs(m_tr) < 1e-6) and np.all(np.abs(s_tr - 1.0) < 1e-3)
                is_split_z = (
                    num_df.shape[1] >= 4
                    and np.all(np.abs(m_tr) < 0.25)
                    and np.all((s_tr >= 0.75) & (s_tr <= 1.35))
                    and float(np.std(s_tr)) < 0.08
                )
                is_minmax = np.all(np.abs(lo_tr) < 1e-6) and np.all(np.abs(hi_tr - 1.0) < 1e-6)
                if is_exact_z or is_split_z or is_minmax:
                    prescaled_array_suspect = True

        if prefit_preprocs or global_scaled_suspect:
            raw_checks.append(
                LeakageCheckResult(
                    check_id="global_preprocessing_leakage",
                    name="Pre-Split Global Scaling / Imputation",
                    status="fail",
                    severity="high",
                    is_heuristic=True,
                    required_inputs=["preprocessors", "X_test"],
                    evidence={"prefitted_transformers": prefit_preprocs, "global_standardization_signature": global_scaled_suspect},
                    plain_language_explanation=(
                        "Detected a pre-fitted transformer (including nested Pipeline/ColumnTransformer steps) or combined train+test global standardization."
                    ),
                    remediation="Fit transformers strictly inside each training fold (unfitted sklearn Pipeline or VeriPatternTabularPreprocessor).",
                )
            )
        elif prescaled_array_suspect and preprocessors is None:
            raw_checks.append(
                LeakageCheckResult(
                    check_id="global_preprocessing_leakage",
                    name="Pre-Split Global Scaling / Imputation",
                    status="warn",
                    severity="high",
                    is_heuristic=True,
                    required_inputs=["preprocessors", "X_test"],
                    evidence={"prescaled_input_signature": True},
                    plain_language_explanation=(
                        "Numeric inputs appear already globally standardized (mean≈0, std≈1) or min-max scaled [0,1] before pipeline execution; "
                        "verify normalization was NOT fitted across full data prior to splitting."
                    ),
                    remediation="Pass raw unscaled features and wrap StandardScaler/MinMaxScaler inside an unfitted CV Pipeline.",
                )
            )
        elif preprocessors is not None or df_test_clean is not None:
            raw_checks.append(
                LeakageCheckResult(
                    check_id="global_preprocessing_leakage",
                    name="Pre-Split Global Scaling / Imputation",
                    status="pass",
                    severity="low",
                    is_heuristic=True,
                    required_inputs=["preprocessors", "X_test"],
                    evidence={"inspected_transformers": len(expanded_preprocs), "x_test_checked": df_test_clean is not None},
                    plain_language_explanation="No pre-fitted transformers or combined train+test standardization signatures detected.",
                )
            )
        else:
            raw_checks.append(
                LeakageCheckResult(
                    check_id="global_preprocessing_leakage",
                    name="Pre-Split Global Scaling / Imputation",
                    status="not_evaluated",
                    severity="medium",
                    is_heuristic=True,
                    required_inputs=["preprocessors", "X_test"],
                    missing_inputs=["preprocessors", "X_test"],
                    plain_language_explanation="Not evaluated: neither fitted/unfitted `preprocessors` nor `X_test` were provided to inspect pre-split scaling.",
                    remediation="Pass pipeline `preprocessors=` and `X_test=` to audit preprocessing isolation.",
                )
            )

        # ------------------------------------------------------------------
        # 7. Feature selection before split check [L4, heuristic]
        # ------------------------------------------------------------------
        expanded_selectors = _walk_sklearn_estimators(feature_selectors)
        prefit_selectors = [
            type(s).__name__
            for s in expanded_selectors
            if any(hasattr(s, attr) for attr in ("support_", "scores_", "pvalues_", "ranking_"))
        ]
        if preselected_on_full_data or prefit_selectors:
            raw_checks.append(
                LeakageCheckResult(
                    check_id="feature_selection_leakage",
                    name="Pre-Split Feature Selection",
                    status="fail",
                    severity="high",
                    is_heuristic=True,
                    required_inputs=["feature_selectors"],
                    evidence={"preselected_on_full_data": preselected_on_full_data, "prefitted_selectors": prefit_selectors},
                    plain_language_explanation="Supervised feature selection was executed or fitted outside cross-validation folds.",
                    remediation="Perform feature selection inside CV folds or via VeriPattern's fold-local discovery loop.",
                )
            )
        elif feature_selectors is not None:
            raw_checks.append(
                LeakageCheckResult(
                    check_id="feature_selection_leakage",
                    name="Pre-Split Feature Selection",
                    status="pass",
                    severity="low",
                    is_heuristic=True,
                    required_inputs=["feature_selectors"],
                    evidence={"inspected_selectors": len(expanded_selectors)},
                    plain_language_explanation="Inspected selectors show no pre-split fitted selection state.",
                )
            )
        else:
            raw_checks.append(
                LeakageCheckResult(
                    check_id="feature_selection_leakage",
                    name="Pre-Split Feature Selection",
                    status="not_evaluated",
                    severity="medium",
                    is_heuristic=True,
                    required_inputs=["feature_selectors"],
                    missing_inputs=["feature_selectors"],
                    plain_language_explanation="Not evaluated: no selector objects were supplied, so external pre-filtering before splitting cannot be ruled out.",
                    remediation="Supply pipeline selectors via `feature_selectors=` (pass `[]` if no external selection occurred).",
                )
            )

        # ------------------------------------------------------------------
        # 8. Target Encoding & Full-Data Aggregation Leakage [L5, heuristic]
        # ------------------------------------------------------------------
        if check_target_encoding:
            te_prefitted = [
                type(p).__name__
                for p in expanded_preprocs
                if "TargetEncoder" in type(p).__name__ and any(hasattr(p, a) for a in ("encodings_", "target_mean_"))
            ]
            te_hits: list[dict[str, Any]] = []
            te_name_hits = [str(c) for c in df_features.columns if _TE_NAME_PATTERNS.search(str(c))]
            for nc in te_name_hits:
                flagged_cols.add(nc)

            if y is not None and not num_df.empty:
                _, _, y_num = _infer_target_kind(np.asarray(y))
                if len(y_num) == len(df_features):
                    cat_like_cols = [
                        c for c in df_features.columns
                        if (c not in num_df.columns or str(c) in inferred_groups)
                        and 2 <= df_features[c].nunique(dropna=True) <= max(2, len(df_features) // 3)
                    ]
                    for cat_col in cat_like_cols:
                        for num_col in num_df.columns:
                            if str(num_col) == str(cat_col):
                                continue
                            s_num = pd.to_numeric(num_df[num_col], errors="coerce")
                            if s_num.nunique(dropna=True) < 2 or s_num.std(skipna=True) <= 1e-12:
                                continue
                            tmp = pd.DataFrame({"c": df_features[cat_col].astype(str), "v": s_num, "y": y_num}).dropna()
                            if len(tmp) < 12:
                                continue
                            grp_std = float(tmp.groupby("c")["v"].std(ddof=0).fillna(0.0).mean())
                            if grp_std <= 1e-5:
                                grp_agg = tmp.groupby("c")[["v", "y"]].mean()
                                if len(grp_agg) >= 2 and grp_agg["v"].std() > 1e-9 and grp_agg["y"].std() > 1e-9:
                                    r_val = float(abs(np.corrcoef(grp_agg["v"], grp_agg["y"])[0, 1]))
                                    mae_val = float(np.abs(grp_agg["v"] - grp_agg["y"]).mean())
                                    if (np.isfinite(r_val) and r_val >= 0.90) or mae_val <= 0.05:
                                        te_hits.append(
                                            {
                                                "column": str(num_col),
                                                "source_category": str(cat_col),
                                                "within_group_std": round(grp_std, 7),
                                                "group_target_corr": round(r_val if np.isfinite(r_val) else 0.0, 4),
                                            }
                                        )
                                        flagged_cols.add(str(num_col))

                    already_hit = {h["column"] for h in te_hits}
                    for num_col in num_df.columns:
                        if str(num_col) in already_hit:
                            continue
                        vals = num_df[num_col].to_numpy(dtype=float)
                        mask = np.isfinite(vals) & np.isfinite(y_num)
                        if mask.sum() < 15:
                            continue
                        v_m, y_m = vals[mask], y_num[mask]
                        u_vals = np.unique(np.round(v_m, 7))
                        has_fraction = bool(np.any(np.abs(u_vals - np.round(u_vals)) > 1e-6))
                        in_target_range = bool(np.min(u_vals) >= np.min(y_m) - 1e-6 and np.max(u_vals) <= np.max(y_m) + 1e-6)
                        if in_target_range and has_fraction and 3 <= len(u_vals) <= max(3, min(80, len(v_m) // 3)):
                            df_tmp = pd.DataFrame({"u": np.round(v_m, 7), "y": y_m})
                            grp = df_tmp.groupby("u").agg(cnt=("y", "size"), ymean=("y", "mean")).reset_index()
                            if grp["cnt"].mean() >= 2.0:
                                w_mae = float(np.average(np.abs(grp["u"] - grp["ymean"]), weights=grp["cnt"]))
                                pooled_closer = False
                                pool_mae = w_mae
                                if df_test_clean is not None and y_test is not None and num_col in df_test_clean.columns:
                                    _, _, y_te_num = _infer_target_kind(np.asarray(y_test))
                                    v_te = df_test_clean[num_col].to_numpy(dtype=float)
                                    m_te = np.isfinite(v_te) & np.isfinite(y_te_num)
                                    if m_te.sum() >= 5 and len(y_te_num) == len(df_test_clean):
                                        df_pool = pd.DataFrame(
                                            {
                                                "u": np.round(np.concatenate([v_m, v_te[m_te]]), 7),
                                                "y": np.concatenate([y_m, y_te_num[m_te]]),
                                            }
                                        )
                                        grp_pool = df_pool.groupby("u").agg(cnt=("y", "size"), ymean=("y", "mean")).reset_index()
                                        pool_mae = float(np.average(np.abs(grp_pool["u"] - grp_pool["ymean"]), weights=grp_pool["cnt"]))
                                        if pool_mae < w_mae and pool_mae <= 0.06:
                                            pooled_closer = True
                                            w_mae = pool_mae
                                if w_mae <= 0.03 or (pooled_closer and pool_mae <= 0.06):
                                    te_hits.append(
                                        {
                                            "column": str(num_col),
                                            "method": "direct_empirical_target_rate_signature",
                                            "weighted_rate_mae": round(w_mae, 5),
                                            "pooled_match": pooled_closer,
                                        }
                                    )
                                    flagged_cols.add(str(num_col))

            if te_prefitted or te_hits:
                raw_checks.append(
                    LeakageCheckResult(
                        check_id="target_encoding_leakage",
                        name="Target Encoding & Aggregate Leakage",
                        status="fail",
                        severity="critical",
                        is_heuristic=True,
                        required_inputs=["X", "y"],
                        evidence={"prefitted_target_encoders": te_prefitted, "detected_te_features": te_hits, "te_name_hits": te_name_hits},
                        plain_language_explanation=(
                            f"Detected full-data target-encoding or aggregate label leakage ({te_prefitted or [h['column'] for h in te_hits]}). "
                            "Features map discrete groups deterministically to target rates without out-of-fold isolation."
                        ),
                        remediation="Compute TargetEncoder exclusively inside CV folds using out-of-fold / expanding estimation.",
                    )
                )
            elif te_name_hits:
                raw_checks.append(
                    LeakageCheckResult(
                        check_id="target_encoding_leakage",
                        name="Target Encoding & Aggregate Leakage",
                        status="warn",
                        severity="medium",
                        is_heuristic=True,
                        required_inputs=["X", "y"],
                        evidence={"te_name_hits": te_name_hits},
                        plain_language_explanation=f"Detected aggregate/target-encoding style column name(s) {te_name_hits}; verify fold-local computation.",
                        remediation="Wrap target/aggregate encodings inside sklearn Pipeline / cross-validation folds.",
                    )
                )
            elif y is None:
                raw_checks.append(
                    LeakageCheckResult(
                        check_id="target_encoding_leakage",
                        name="Target Encoding & Aggregate Leakage",
                        status="not_evaluated",
                        severity="medium",
                        is_heuristic=True,
                        required_inputs=["X", "y"],
                        missing_inputs=["y"],
                        plain_language_explanation="Not evaluated: target `y` is required to detect deterministic target-encoded aggregate features.",
                        remediation="Pass target `y` (or `y_test`) to audit full-data target encoding.",
                    )
                )
            else:
                raw_checks.append(
                    LeakageCheckResult(
                        check_id="target_encoding_leakage",
                        name="Target Encoding & Aggregate Leakage",
                        status="pass",
                        severity="low",
                        is_heuristic=True,
                        required_inputs=["X", "y"],
                        plain_language_explanation="No full-data target encoding or zero-noise group-to-target aggregates detected.",
                    )
                )

        # ------------------------------------------------------------------
        # 9. Oversampling / SMOTE leakage across splits [L6, heuristic]
        # ------------------------------------------------------------------
        if df_test_clean is None or num_df.empty:
            raw_checks.append(
                LeakageCheckResult(
                    check_id="oversampling_leakage",
                    name="Cross-Split Synthetic / Cloned Samples",
                    status="not_evaluated",
                    severity="medium",
                    is_heuristic=True,
                    required_inputs=["X_test"],
                    missing_inputs=["X_test"] if df_test_clean is None else ["numeric_features"],
                    plain_language_explanation="Not evaluated: `X_test` with numeric features is required to check cross-split cloned or oversampled points.",
                    remediation="Provide `X_test` to check nearest-neighbor proximity across splits.",
                )
            )
        else:
            num_te = df_test_clean.select_dtypes(include=[np.number, "bool"])
            if num_te.shape[1] != num_df.shape[1] or len(num_te) == 0:
                raw_checks.append(
                    LeakageCheckResult(
                        check_id="oversampling_leakage",
                        name="Cross-Split Synthetic / Cloned Samples",
                        status="not_evaluated",
                        severity="medium",
                        is_heuristic=True,
                        required_inputs=["X_test"],
                        missing_inputs=["aligned_numeric_X_test"],
                        plain_language_explanation="Not evaluated: `X_test` numeric column count does not match training numeric columns.",
                    )
                )
            else:
                a_full = num_df.to_numpy(dtype=float)
                b_full = num_te.to_numpy(dtype=float)
                a = _sample_rows(a_full, 500)
                b = _sample_rows(b_full, 500)
                col_stds = np.nanstd(a, axis=0)
                col_stds = np.where(col_stds > 1e-12, col_stds, 1.0)
                a_norm = a / col_stds
                b_norm = b / col_stds
                cross_near_dups = 0
                if np.isfinite(a_norm).all() and np.isfinite(b_norm).all():
                    dists = np.linalg.norm(a_norm[:, None, :] - b_norm[None, :, :], axis=2)
                    cross_near_dups = int((dists.min(axis=0) < 1e-7).sum())
                if cross_near_dups > 0:
                    raw_checks.append(
                        LeakageCheckResult(
                            check_id="oversampling_leakage",
                            name="Cross-Split Synthetic / Cloned Samples",
                            status="fail",
                            severity="high",
                            is_heuristic=True,
                            required_inputs=["X", "X_test"],
                            evidence={"cross_split_near_zero_distance": cross_near_dups, "sampled_train": len(a), "sampled_test": len(b)},
                            plain_language_explanation=f"{cross_near_dups} sampled test points lie within standardized distance 1e-7 of training points.",
                            remediation="Apply oversampling/SMOTE exclusively inside the training fold after train/test separation.",
                        )
                    )
                else:
                    raw_checks.append(
                        LeakageCheckResult(
                            check_id="oversampling_leakage",
                            name="Cross-Split Synthetic / Cloned Samples",
                            status="pass",
                            severity="low",
                            is_heuristic=True,
                            required_inputs=["X", "X_test"],
                            evidence={"sampled_train": len(a), "sampled_test": len(b)},
                            plain_language_explanation="No near-identical cloned sample overlap found between sampled train and test splits.",
                        )
                    )

        # ------------------------------------------------------------------
        # 10. Rolling-window temporal overlap under non-chronological CV [L7]
        # ------------------------------------------------------------------
        if num_df.empty or num_df.shape[1] < 2 or len(num_df) < 6:
            raw_checks.append(
                LeakageCheckResult(
                    check_id="rolling_window_leakage",
                    name="Overlapping Sliding-Window Split Risk",
                    status="not_evaluated",
                    severity="low",
                    is_heuristic=True,
                    required_inputs=["X (numeric >= 2 cols, >= 6 rows)"],
                    missing_inputs=["sufficient_numeric_features"],
                    plain_language_explanation="Not evaluated: too few numeric columns or rows to test shifted rolling-window structure.",
                )
            )
        else:
            rolling_overlap_detected = False
            rolling_name_cols = [str(c) for c in df_features.columns if _ROLLING_COL_PATTERNS.search(str(c))]
            if num_df.shape[1] >= 4:
                arr_raw = num_df.to_numpy(dtype=float)
                if np.isfinite(arr_raw).all() and np.allclose(arr_raw[1:, :-1], arr_raw[:-1, 1:], atol=1e-6):
                    rolling_overlap_detected = True
            non_temporal_cv = cv_strategy not in (
                "walk_forward",
                "purged_walk_forward",
                "sliding_walk_forward",
                "panel_walk_forward",
                "grouped_walk_forward",
            )
            if rolling_overlap_detected and non_temporal_cv:
                raw_checks.append(
                    LeakageCheckResult(
                        check_id="rolling_window_leakage",
                        name="Overlapping Sliding-Window Split Risk",
                        status="fail",
                        severity="high",
                        is_heuristic=True,
                        required_inputs=["X", "cv_strategy"],
                        evidence={"shifted_window_match": True, "cv_strategy": cv_strategy},
                        plain_language_explanation=f"Consecutive rows form an overlapping shifted window alongside `{cv_strategy}` CV.",
                        remediation="Use `purged_walk_forward` with purge_samples >= window_size.",
                    )
                )
            elif rolling_name_cols and non_temporal_cv:
                raw_checks.append(
                    LeakageCheckResult(
                        check_id="rolling_window_leakage",
                        name="Overlapping Sliding-Window Split Risk",
                        status="warn",
                        severity="medium",
                        is_heuristic=True,
                        required_inputs=["X", "cv_strategy"],
                        evidence={"rolling_or_lag_columns": rolling_name_cols, "cv_strategy": cv_strategy},
                        plain_language_explanation=f"Rolling/lag columns {rolling_name_cols} detected under `{cv_strategy}`; verify independence.",
                        remediation="Switch to chronological `walk_forward` or `purged_walk_forward` splitting.",
                    )
                )
            else:
                raw_checks.append(
                    LeakageCheckResult(
                        check_id="rolling_window_leakage",
                        name="Overlapping Sliding-Window Split Risk",
                        status="pass",
                        severity="low",
                        is_heuristic=True,
                        required_inputs=["X", "cv_strategy"],
                        plain_language_explanation="No unpurged overlapping sliding-window row shifts detected for the configured CV strategy.",
                    )
                )

        # ------------------------------------------------------------------
        # 11. Forecast horizon contamination [L2, heuristic]
        # ------------------------------------------------------------------
        if non_temporal and ts_series is None:
            raw_checks.append(
                LeakageCheckResult(
                    check_id="horizon_contamination",
                    name="Forecast Horizon Alignment",
                    status="pass",
                    severity="low",
                    is_heuristic=True,
                    required_inputs=["non_temporal"],
                    evidence={"non_temporal": True},
                    plain_language_explanation="Static non-temporal snapshot does not require a multi-step forecast horizon shift.",
                )
            )
        elif ts_series is None or forecast_horizon is None:
            missing_h = [n for n, v in (("timestamps", ts_series), ("forecast_horizon", forecast_horizon)) if v is None]
            raw_checks.append(
                LeakageCheckResult(
                    check_id="horizon_contamination",
                    name="Forecast Horizon Alignment",
                    status="not_evaluated",
                    severity="medium",
                    is_heuristic=True,
                    required_inputs=["timestamps", "forecast_horizon"],
                    missing_inputs=missing_h,
                    plain_language_explanation=f"Not evaluated: missing {', '.join(missing_h)} so forward target horizon alignment could not be verified.",
                    remediation="Provide `timestamps` and explicit `forecast_horizon >= 1` for time-series forecasting workflows.",
                )
            )
        elif forecast_horizon <= 0:
            raw_checks.append(
                LeakageCheckResult(
                    check_id="horizon_contamination",
                    name="Forecast Horizon Alignment",
                    status="warn",
                    severity="medium",
                    is_heuristic=True,
                    required_inputs=["timestamps", "forecast_horizon"],
                    evidence={"forecast_horizon": forecast_horizon},
                    plain_language_explanation="Temporal dataset evaluated with forecast_horizon <= 0; verify contemporaneous observability.",
                    remediation="Set forecast_horizon >= 1 to align features at time t with targets at t + horizon.",
                )
            )
        elif forecast_horizon >= 2 and cv_strategy not in (
            "purged_walk_forward",
            "panel_walk_forward",
            "grouped_walk_forward",
        ):
            raw_checks.append(
                LeakageCheckResult(
                    check_id="horizon_contamination",
                    name="Forecast Horizon Alignment",
                    status="fail",
                    severity="high",
                    is_heuristic=True,
                    required_inputs=["timestamps", "forecast_horizon", "cv_strategy"],
                    evidence={"forecast_horizon": forecast_horizon, "cv_strategy": cv_strategy},
                    plain_language_explanation=(
                        f"Multi-step forecast_horizon={forecast_horizon} paired with unpurged '{cv_strategy}' CV leaks "
                        "overlapping forward label windows across split boundaries."
                    ),
                    remediation="Switch to cv_strategy='purged_walk_forward' (or 'panel_walk_forward') with purge_samples >= forecast_horizon.",
                )
            )
        else:
            raw_checks.append(
                LeakageCheckResult(
                    check_id="horizon_contamination",
                    name="Forecast Horizon Alignment",
                    status="pass",
                    severity="low",
                    is_heuristic=True,
                    required_inputs=["timestamps", "forecast_horizon"],
                    evidence={"forecast_horizon": forecast_horizon, "cv_strategy": cv_strategy},
                    plain_language_explanation=f"Configured forecast_horizon={forecast_horizon} (>= 1) with boundary-safe CV='{cv_strategy}'.",
                )
            )

        # ------------------------------------------------------------------
        # 12. Train-vs-Test / Deployment Adversarial Covariate Drift [L8]
        # ------------------------------------------------------------------
        if not run_adversarial_check:
            pass
        elif df_test_clean is None or num_df.empty:
            raw_checks.append(
                LeakageCheckResult(
                    check_id="adversarial_drift",
                    name="Adversarial Validation (Train vs Test Drift)",
                    status="not_evaluated",
                    severity="low",
                    is_heuristic=True,
                    required_inputs=["X_test"],
                    missing_inputs=["X_test"] if df_test_clean is None else ["numeric_features"],
                    plain_language_explanation="Not evaluated: `X_test` with aligned features is required for train-vs-deployment adversarial validation.",
                    remediation="Pass `X_test=` or `test_data=` to measure covariate shift between training and evaluation data.",
                )
            )
        else:
            shared_cols = [c for c in num_df.columns if c in df_test_clean.columns]
            if len(shared_cols) == 0 or len(num_df) < 12 or len(df_test_clean) < 12:
                raw_checks.append(
                    LeakageCheckResult(
                        check_id="adversarial_drift",
                        name="Adversarial Validation (Train vs Test Drift)",
                        status="not_evaluated",
                        severity="low",
                        is_heuristic=True,
                        required_inputs=["X_test (min 12 aligned rows)"],
                        missing_inputs=["sufficient_X_test_rows"],
                        plain_language_explanation="Not evaluated: insufficient shared numeric columns or test rows for reliable adversarial CV.",
                    )
                )
            else:
                tr_sub = num_df[shared_cols].to_numpy(dtype=float)
                te_sub = df_test_clean[shared_cols].select_dtypes(include=[np.number, "bool"]).to_numpy(dtype=float)
                tr_sub = _sample_rows(tr_sub, 1000)
                te_sub = _sample_rows(te_sub, 1000)
                medians = np.nanmedian(tr_sub, axis=0)
                medians = np.where(np.isfinite(medians), medians, 0.0)
                tr_imp = np.where(np.isfinite(tr_sub), tr_sub, medians)
                te_imp = np.where(np.isfinite(te_sub), te_sub, medians)
                X_adv = np.vstack([tr_imp, te_imp])
                y_adv = np.concatenate([np.zeros(len(tr_imp), dtype=int), np.ones(len(te_imp), dtype=int)])
                adv_clf = (
                    RandomForestClassifier(n_estimators=25, max_depth=4, random_state=42, n_jobs=1)
                    if len(X_adv) >= 40
                    else LogisticRegression(max_iter=200, random_state=42)
                )
                cv_adv = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)
                adv_aucs: list[float] = []
                from sklearn.base import clone

                for tr_i, te_i in cv_adv.split(X_adv, y_adv):
                    m = clone(adv_clf).fit(X_adv[tr_i], y_adv[tr_i])
                    adv_aucs.append(float(roc_auc_score(y_adv[te_i], m.predict_proba(X_adv[te_i])[:, 1])))
                adv_auc = float(np.mean(adv_aucs)) if adv_aucs else 0.5
                overlap_metrics["adversarial_drift_auc"] = round(adv_auc, 4)

                top_drift: list[dict[str, Any]] = []
                if hasattr(adv_clf, "n_estimators"):
                    adv_clf.fit(X_adv, y_adv)
                    imps = adv_clf.feature_importances_
                    order = np.argsort(imps)[::-1][:3]
                    top_drift = [{"feature": str(shared_cols[i]), "importance": round(float(imps[i]), 4)} for i in order]

                if adv_auc >= eff_adv_fail:
                    drift_status: Literal["warn", "fail"] = "fail" if th.strict_drift_as_fail else "warn"
                    drift_sev: Literal["medium", "high"] = "high" if th.strict_drift_as_fail else "medium"
                    raw_checks.append(
                        LeakageCheckResult(
                            check_id="adversarial_drift",
                            name="Adversarial Validation (Train vs Test Drift)",
                            status=drift_status,
                            severity=drift_sev,
                            is_heuristic=True,
                            required_inputs=["X", "X_test"],
                            evidence={
                                "adversarial_auc": round(adv_auc, 4),
                                "top_drifting_features": top_drift,
                                "finding_class": "distribution_shift",
                                "strict_drift_as_fail": th.strict_drift_as_fail,
                            },
                            plain_language_explanation=(
                                f"Severe train-vs-test covariate shift detected (Adversarial CV ROC-AUC={adv_auc:.3f} >= {eff_adv_fail}). "
                                "Distribution shift does not automatically imply train-into-test leakage; verify whether splits span different time periods/populations or contain split artifacts."
                            ),
                            remediation="Inspect top drifting columns for genuine population/temporal shift vs non-random split artifacts.",
                        )
                    )
                elif adv_auc >= eff_adv_warn:
                    raw_checks.append(
                        LeakageCheckResult(
                            check_id="adversarial_drift",
                            name="Adversarial Validation (Train vs Test Drift)",
                            status="warn",
                            severity="medium",
                            is_heuristic=True,
                            required_inputs=["X", "X_test"],
                            evidence={"adversarial_auc": round(adv_auc, 4), "top_drifting_features": top_drift},
                            plain_language_explanation=f"Moderate covariate shift detected between train and test splits (Adversarial CV ROC-AUC={adv_auc:.3f}).",
                            remediation="Review top shifting features to ensure distribution shift matches production deployment.",
                        )
                    )
                else:
                    raw_checks.append(
                        LeakageCheckResult(
                            check_id="adversarial_drift",
                            name="Adversarial Validation (Train vs Test Drift)",
                            status="pass",
                            severity="low",
                            is_heuristic=True,
                            required_inputs=["X", "X_test"],
                            evidence={"adversarial_auc": round(adv_auc, 4)},
                            plain_language_explanation=f"Train and test feature distributions align closely (Adversarial ROC-AUC={adv_auc:.3f}).",
                        )
                    )

        # Optional: Holdout reuse / adaptive tuning check [L8]
        if holdout_reuse_count is not None and holdout_reuse_count > 0:
            if holdout_reuse_count >= th.holdout_reuse_fail_limit:
                raw_checks.append(
                    LeakageCheckResult(
                        check_id="holdout_reuse_leakage",
                        name="Repeated Holdout Reuse / Adaptive Overfitting",
                        status="fail",
                        severity="high",
                        required_inputs=["holdout_dataset_hash"],
                        evidence={"holdout_reuse_count": holdout_reuse_count, "fail_limit": th.holdout_reuse_fail_limit},
                        plain_language_explanation=(
                            f"Untouched holdout dataset has already been evaluated {holdout_reuse_count} times across logged experiments, "
                            "compromising strict holdout independence via adaptive tuning."
                        ),
                        remediation="Collect a fresh held-out split or apply Bonferroni/reusable-holdout budget controls.",
                    )
                )
            elif holdout_reuse_count >= th.holdout_reuse_warn_limit:
                raw_checks.append(
                    LeakageCheckResult(
                        check_id="holdout_reuse_leakage",
                        name="Repeated Holdout Reuse / Adaptive Overfitting",
                        status="warn",
                        severity="medium",
                        required_inputs=["holdout_dataset_hash"],
                        evidence={"holdout_reuse_count": holdout_reuse_count, "warn_limit": th.holdout_reuse_warn_limit},
                        plain_language_explanation=(
                            f"Holdout dataset evaluated {holdout_reuse_count} times across experiments; avoid tuning hyperparameters on test metrics."
                        ),
                        remediation="Freeze tuning decisions on CV before touching the test split.",
                    )
                )

        # Apply taxonomy metadata and audited config suppressions
        checks = [self._finalize_check(c, sup_map) for c in [*raw_checks, *(additional_checks or [])]]
        suppressed_records = [
            {
                "check_id": c.check_id,
                "reason": c.suppression_reason,
                "original_status": c.evidence.get("suppressed_original_status"),
                "owner": c.suppression_metadata.get("owner", ""),
                "issue_ref": c.suppression_metadata.get("issue_ref", ""),
                "approved_by": c.suppression_metadata.get("approved_by", ""),
                "expires": c.suppression_metadata.get("expires"),
            }
            for c in checks
            if c.suppressed
        ]

        n_fail = sum(1 for c in checks if c.status == "fail")
        n_warn = sum(1 for c in checks if c.status == "warn")
        n_pass = sum(1 for c in checks if c.status == "pass")
        n_not_eval = sum(1 for c in checks if c.status == "not_evaluated")
        n_eval = len(checks) - n_not_eval
        cov_pct = round(100.0 * n_eval / max(1, len(checks)), 1)
        all_missing = sorted({m for c in checks for m in c.missing_inputs})
        heuristics = [c.check_id for c in checks if c.is_heuristic]

        if n_fail > 0:
            assessment: Literal["NO_KNOWN_ISSUES", "ISSUES_FOUND", "INSUFFICIENT_EVIDENCE"] = "ISSUES_FOUND"
        elif n_not_eval > 0:
            assessment = "INSUFFICIENT_EVIDENCE"
        else:
            assessment = "NO_KNOWN_ISSUES"

        if any(c.status == "fail" and c.severity == "critical" for c in checks):
            risk: Literal["low", "medium", "high", "critical", "unknown"] = "critical"
        elif n_fail > 0:
            risk = "high"
        elif n_warn > 0:
            risk = "medium"
        elif n_not_eval > 0:
            risk = "unknown"
        else:
            risk = "low"

        passed = assessment == "NO_KNOWN_ISSUES" and not suppressed_records
        adv_val = overlap_metrics.get("adversarial_drift_auc")
        drift_assess = {
            "contamination_leakage_risk": risk if not any(c.check_id == "adversarial_drift" and c.status == "fail" for c in checks) else "low",
            "distribution_shift": {
                "status": ("severe" if (adv_val is not None and adv_val >= eff_adv_fail) else ("moderate" if (adv_val is not None and adv_val >= eff_adv_warn) else ("low" if adv_val is not None else "not_evaluated"))),
                "adversarial_auc": adv_val,
            },
            "applicability_risk": "high" if (adv_val is not None and adv_val >= eff_adv_fail) else ("moderate" if (adv_val is not None and adv_val >= eff_adv_warn) else "low"),
        }
        summary = (
            f"Leakage audit {assessment} (risk={risk}, evaluated {n_eval}/{len(checks)} checks = {cov_pct:.0f}% coverage): "
            f"{n_pass} passed, {n_warn} warnings, {n_fail} failures, {n_not_eval} not_evaluated"
            + (f", {len(suppressed_records)} suppressed." if suppressed_records else ".")
        )
        return LeakageAuditReport(
            passed=passed,
            has_failures=n_fail > 0,
            overall_assessment=assessment,
            risk_level=risk,
            checks_evaluated=n_eval,
            checks_not_evaluated=n_not_eval,
            evidence_coverage_pct=cov_pct,
            missing_inputs=all_missing,
            heuristic_checks=heuristics,
            suppressed_checks=suppressed_records,
            has_suppressions=bool(suppressed_records),
            drift_assessment=drift_assess,
            inferred_group_candidates=inferred_groups,
            inferred_timestamp_candidates=inferred_ts,
            checks=checks,
            flagged_columns=sorted(flagged_cols),
            overlap_metrics=overlap_metrics,
            summary=summary,
        )


def audit_leakage(X: Any, y: Any | None = None, **kwargs: Any) -> LeakageAuditReport:
    """Convenience function running all 12 VeriPattern leakage diagnostics."""
    return LeakageAuditor().audit(X, y, **kwargs)
