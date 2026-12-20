"""Fast, standalone VeriPattern audit engine for datasets and live scikit-learn Pipelines."""

from __future__ import annotations

import copy
import html
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from pydantic import BaseModel, Field
from sklearn.base import clone
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import make_scorer, r2_score, roc_auc_score
from sklearn.model_selection import GroupKFold, KFold, StratifiedKFold, TimeSeriesSplit, cross_val_score
from sklearn.pipeline import Pipeline

from veripattern.adapters.integrations import VeriPatternTabularPreprocessor
from veripattern.audit.checks import FoldContract, audit_fold_boundaries, check_point_in_time, screen_interactions
from veripattern.audit.sarif import export_sarif
from veripattern.config import VeriPatternConfig, load_veripattern_config
from veripattern.leakage.auditor import (
    LeakageAuditor,
    LeakageAuditReport,
    _infer_target_kind,
    _to_dataframe,
    _walk_sklearn_estimators,
)


class LabelPermutationReport(BaseModel):
    """Empirical structure-preserving label-permutation sanity check across CV folds."""

    enabled: bool = True
    permutation_strategy: str = "unrestricted"
    null_methodology: str = ""
    metric_name: str
    chance_level: float
    observed_cv_score: float
    permuted_cv_mean: float
    permuted_cv_std: float
    p_value: float
    attainable_min_p_value: float = 0.05
    n_permutations: int
    n_successful_permutations: int = 0
    n_failed_permutations: int = 0
    stopped_early: bool = False
    evidence_tier: Literal["screening", "confirmatory"] = "screening"
    is_confirmatory: bool = False
    null_distribution_scores: list[float] = Field(default_factory=list)
    seed: int = 42
    n_jobs: int
    passed_pipeline_score: float | None = None
    prefit_optimism_gap: float | None = None
    uncloned_perm_score: float | None = None
    leak_suspected: bool = False
    contamination_suspected: bool = False
    signal_beyond_null: bool = False
    passed: bool = True
    warnings: list[str] = Field(default_factory=list)


class AuditSuiteReport(BaseModel):
    """Unified, fast audit result for data tables and scikit-learn Pipelines."""

    summary: str
    overall_assessment: Literal["NO_KNOWN_ISSUES", "ISSUES_FOUND", "INSUFFICIENT_EVIDENCE"]
    passed: bool
    has_failures: bool
    elapsed_ms: float
    profile: str = "fast"
    cv_strategy_used: str = "auto"
    purge_verified: bool = False
    purge_samples: int = 0
    embargo_samples: int = 0
    purge_rationale: str | None = None
    timestamp_manifest: dict[str, Any] = Field(default_factory=dict)
    sample_count: int
    feature_count: int
    pipeline_inspected: str | None = None
    pipeline_findings: list[str] = Field(default_factory=list)
    leakage_report: LeakageAuditReport
    drift_assessment: dict[str, Any] = Field(default_factory=dict)
    permutation_report: LabelPermutationReport | None = None
    holdout_reuse_report: dict[str, Any] | None = None
    recommendations: list[str] = Field(default_factory=list)

    def to_json(self, output_path: str | Path | None = None) -> str:
        text = self.model_dump_json(indent=2)
        if output_path is not None:
            Path(output_path).write_text(text, encoding="utf-8")
        return text

    def to_sarif(self, output_path: str | Path | None = None, *, artifact_uri: str = "dataset") -> dict[str, Any]:
        return export_sarif(self, output_path=output_path, artifact_uri=artifact_uri)

    def to_html(self, output_path: str | Path | None = None) -> str:
        body = self._repr_html_()
        doc = (
            "<!DOCTYPE html><html lang='en'><head><meta charset='utf-8'/>"
            "<title>VeriPattern Fast Audit Report</title></head>"
            f"<body style='background:#020617;color:#e2e8f0;padding:24px;'>{body}</body></html>"
        )
        if output_path is not None:
            Path(output_path).write_text(doc, encoding="utf-8")
        return doc

    def to_model_info_sheet(self, output_path: str | Path | None = None, *, fmt: Literal["markdown", "json"] = "markdown") -> str:
        from veripattern.firewall.engine import export_model_info_sheet

        return export_model_info_sheet(self, output_path=output_path, fmt=fmt)

    def _repr_html_(self) -> str:
        perm_html = ""
        if self.permutation_report is not None:
            pr = self.permutation_report
            perm_html = (
                f"<div style='margin-top:8px;padding:8px;border-radius:6px;background:#1e293b;font-size:12px;'>"
                f"<strong>Empirical Label-Permutation Backstop ({pr.metric_name}, strategy={html.escape(pr.permutation_strategy)}):</strong> "
                f"observed={pr.observed_cv_score:.4f}, shuffled_mean={pr.permuted_cv_mean:.4f} ± {pr.permuted_cv_std:.4f}, "
                f"p={pr.p_value:.4g} (p_min={pr.attainable_min_p_value:.4f}, ok={pr.n_successful_permutations}/{pr.n_permutations})"
                + (f", prefit_gap={pr.prefit_optimism_gap:+.4f}" if pr.prefit_optimism_gap is not None else "")
                + f" | leak_suspected=<code>{pr.leak_suspected}</code></div>"
            )
        recs_html = "".join(f"<li>{html.escape(r)}</li>" for r in self.recommendations)
        return (
            f"<div>{self.leakage_report._repr_html_()}{perm_html}"
            f"<div style='margin-top:8px;font-family:system-ui,sans-serif;font-size:12px;'>"
            f"<strong>Audit runtime:</strong> {self.elapsed_ms:.1f} ms | <strong>Recommendations:</strong><ul>{recs_html}</ul></div></div>"
        )


def _is_sklearn_like(obj: Any) -> bool:
    return callable(getattr(obj, "fit", None)) and (
        callable(getattr(obj, "predict", None))
        or callable(getattr(obj, "predict_proba", None))
        or callable(getattr(obj, "transform", None))
    )


def _load_audit_input(source: Any) -> Any:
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
        raise ValueError(f"Unsupported file format '{suf}'.")
    return source


def _resolve_cv_strategy_name(
    cv: Any,
    *,
    is_clf: bool,
    groups: Any | None,
    timestamps: Any | None,
    purge_samples: int = 0,
    embargo_samples: int = 0,
) -> str:
    if isinstance(cv, str):
        if cv != "auto":
            return cv
        if timestamps is not None and groups is not None:
            return "panel_walk_forward"
        if timestamps is not None:
            return "purged_walk_forward" if (purge_samples > 0 or embargo_samples > 0) else "walk_forward"
        if groups is not None:
            return "group"
        return "stratified" if is_clf else "kfold"
    if isinstance(cv, TimeSeriesSplit):
        return "walk_forward"
    if isinstance(cv, GroupKFold):
        return "group"
    if isinstance(cv, (int, KFold, StratifiedKFold)):
        return "kfold"
    cls_name = type(cv).__name__
    if "Panel" in cls_name:
        return "panel_walk_forward"
    if "Purged" in cls_name:
        return "purged_walk_forward"
    return "custom"


def _build_cv_splitter(
    cv: Any,
    y_arr: np.ndarray,
    *,
    is_clf: bool,
    groups: Any | None,
    timestamps: Any | None,
    purge_samples: int = 0,
    embargo_samples: int = 0,
    label_end_times: Any | None = None,
    sort_timestamps: bool = False,
    seed: int,
) -> Any:
    if not isinstance(cv, (int, str)):
        return cv
    n_splits = int(cv) if isinstance(cv, int) else 5
    n_splits = max(2, min(n_splits, max(2, len(y_arr) // 4)))
    if cv in ("panel_walk_forward", "grouped_walk_forward") or (
        cv == "auto" and timestamps is not None and groups is not None
    ):
        from veripattern.transfer.engine import PanelTimeSeriesSplit

        if timestamps is not None:
            return PanelTimeSeriesSplit(
                n_splits=n_splits,
                purge_samples=purge_samples,
                embargo_samples=embargo_samples,
                sort_timestamps=sort_timestamps,
                group_isolation=(cv == "grouped_walk_forward"),
                timestamps=timestamps,
                label_end_times=label_end_times,
            )
    if cv == "purged_walk_forward" or (
        cv == "auto" and timestamps is not None and (purge_samples > 0 or embargo_samples > 0 or label_end_times is not None)
    ):
        from veripattern.transfer.engine import PurgedEmbargoedSplit

        return PurgedEmbargoedSplit(
            n_splits=n_splits,
            purge_samples=purge_samples,
            embargo_samples=embargo_samples,
            timestamps=timestamps,
            label_end_times=label_end_times,
        )
    if cv == "walk_forward" or (cv == "auto" and timestamps is not None):
        return TimeSeriesSplit(n_splits=n_splits)
    if (cv == "group" or (cv == "auto" and groups is not None)) and groups is not None:
        uniq_g = len(np.unique(groups))
        return GroupKFold(n_splits=max(2, min(n_splits, uniq_g)))
    if is_clf:
        _, y_idx = np.unique(y_arr, return_inverse=True)
        min_cls = int(np.bincount(y_idx).min())
        if min_cls >= 2:
            return StratifiedKFold(n_splits=min(n_splits, min_cls), shuffle=True, random_state=seed)
    return KFold(n_splits=n_splits, shuffle=True, random_state=seed)


def _score_estimator_cv(
    estimator: Any,
    X_in: Any,
    y_in: np.ndarray,
    cv_splitter: Any,
    *,
    is_clf: bool,
    is_binary: bool,
    metric: str,
    groups: Any | None,
    do_clone: bool = True,
) -> tuple[float, str]:
    if is_clf and is_binary:
        mname = "roc_auc" if metric in ("auto", "roc_auc") else "balanced_accuracy"
        scoring = "roc_auc" if mname == "roc_auc" else "balanced_accuracy"
    elif is_clf:
        mname = "balanced_accuracy"
        scoring = "balanced_accuracy"
    else:
        mname = "r2"
        scoring = make_scorer(r2_score)

    from veripattern.transfer.engine import PanelTimeSeriesSplit, PurgedEmbargoedSplit

    needs_manual_loop = (not do_clone) or isinstance(cv_splitter, (PanelTimeSeriesSplit, PurgedEmbargoedSplit))
    if needs_manual_loop:
        # Evaluate across CV splits safely (handles already-fitted leak probing and unequal/single-class panel slices).
        vals: list[float] = []
        split_iter = cv_splitter.split(X_in, y_in, groups) if groups is not None else cv_splitter.split(X_in, y_in)
        for tr_idx, te_idx in split_iter:
            X_te = X_in.iloc[te_idx] if isinstance(X_in, pd.DataFrame) else X_in[te_idx]
            y_te = y_in[te_idx]
            if len(np.unique(y_te)) < 2 and is_clf:
                continue
            if do_clone:
                X_tr = X_in.iloc[tr_idx] if isinstance(X_in, pd.DataFrame) else X_in[tr_idx]
                y_tr = y_in[tr_idx]
                if is_clf and len(np.unique(y_tr)) < 2:
                    continue
                mdl = clone(estimator)
                mdl.fit(X_tr, y_tr)
            else:
                mdl = estimator
            if scoring == "roc_auc" and hasattr(mdl, "predict_proba"):
                probs = mdl.predict_proba(X_te)[:, 1]
                vals.append(float(roc_auc_score(y_te, probs)))
            elif is_clf:
                preds = mdl.predict(X_te)
                from sklearn.metrics import balanced_accuracy_score

                vals.append(float(balanced_accuracy_score(y_te, preds)))
            else:
                preds = mdl.predict(X_te)
                vals.append(float(r2_score(y_te, preds)))
        return float(np.mean(vals)) if vals else 0.0, mname

    scores = cross_val_score(
        clone(estimator),
        X_in,
        y_in,
        cv=cv_splitter,
        groups=groups if isinstance(cv_splitter, GroupKFold) else None,
        scoring=scoring,
        n_jobs=1,
    )
    return float(np.mean(scores)), mname


def _generate_structure_preserving_permutations(
    y_model: np.ndarray,
    *,
    n_permutations: int,
    strategy: str,
    groups: Any | None,
    timestamps: Any | None,
    seed: int,
) -> tuple[list[np.ndarray], str, str]:
    """Generate structure-preserving null label permutations matched to tabular, grouped, time-series, or panel data."""
    n = len(y_model)
    rng = np.random.default_rng(seed)
    eff_strat = strategy
    if eff_strat == "auto":
        if timestamps is not None and groups is not None:
            eff_strat = "panel_block_permutation"
        elif timestamps is not None:
            eff_strat = "circular_shift"
        elif groups is not None:
            g_arr = np.asarray(groups)
            _, g_inv = np.unique(g_arr, return_inverse=True)
            within_varies = any(len(np.unique(y_model[g_inv == gi])) > 1 for gi in np.unique(g_inv))
            eff_strat = "within_group" if within_varies else "cluster_shuffle"
        else:
            eff_strat = "unrestricted"

    perms: list[np.ndarray] = []
    if eff_strat == "within_group" and groups is not None:
        g_arr = np.asarray(groups)
        grp_indices = [np.where(g_arr == g)[0] for g in np.unique(g_arr)]
        for _ in range(n_permutations):
            yp = y_model.copy()
            for idxs in grp_indices:
                if len(idxs) > 1:
                    yp[idxs] = yp[rng.permutation(idxs)]
            perms.append(yp)
        desc = "Within-group permutation preserving group sample structure and per-entity label balance."
    elif eff_strat == "cluster_shuffle" and groups is not None:
        g_arr = np.asarray(groups)
        u_groups = np.unique(g_arr)
        grp_indices = [np.where(g_arr == g)[0] for g in u_groups]
        grp_modes = [y_model[idxs[0]] for idxs in grp_indices]
        for _ in range(n_permutations):
            yp = y_model.copy()
            shuffled_vals = rng.permutation(grp_modes)
            for idxs, val in zip(grp_indices, shuffled_vals):
                yp[idxs] = val
            perms.append(yp)
        desc = "Cluster-level label permutation shuffling cluster outcomes across whole entity clusters."
    elif eff_strat in ("circular_shift", "block_permutation"):
        blk = max(3, min(max(3, n // 4), round(n ** (1.0 / 3.0)) + 2))
        if eff_strat == "circular_shift" and n > 6:
            min_shift = max(2, n // 10)
            max_shift = max(min_shift + 1, n - min_shift)
            for _ in range(n_permutations):
                shift = int(rng.integers(min_shift, max_shift))
                perms.append(np.roll(y_model, shift))
            desc = "Circular time-shift null preserving sequential autocorrelation while breaking time-aligned target mapping."
        else:
            blocks = [np.arange(start, min(n, start + blk)) for start in range(0, n, blk)]
            for _ in range(n_permutations):
                perm_blks = [blocks[i] for i in rng.permutation(len(blocks))]
                order = np.concatenate(perm_blks)
                perms.append(y_model[order])
            desc = f"Contiguous block permutation (block_size={blk}) preserving short-range temporal dependence."
    elif eff_strat == "panel_block_permutation" and groups is not None:
        g_arr = np.asarray(groups)
        grp_indices = [np.where(g_arr == g)[0] for g in np.unique(g_arr)]
        for _ in range(n_permutations):
            yp = y_model.copy()
            for idxs in grp_indices:
                if len(idxs) > 4:
                    shift = int(rng.integers(1, max(2, len(idxs) - 1)))
                    yp[idxs] = np.roll(yp[idxs], shift)
                elif len(idxs) > 1:
                    yp[idxs] = yp[rng.permutation(idxs)]
            perms.append(yp)
        desc = "Panel group-aware circular/block temporal permutation preserving per-entity temporal autocorrelation."
    else:
        for _ in range(n_permutations):
            perms.append(rng.permutation(y_model))
        eff_strat = "unrestricted"
        desc = "Unrestricted IID label permutation assuming exchangeability across observations."

    return perms, eff_strat, desc


def _run_permutation_backstop(
    estimator: Any,
    X_in: Any,
    y_raw: Any,
    *,
    cv: Any,
    groups: Any | None,
    timestamps: Any | None,
    purge_samples: int = 0,
    embargo_samples: int = 0,
    label_end_times: Any | None = None,
    sort_timestamps: bool = False,
    metric: str,
    n_permutations: int,
    permutation_strategy: str = "auto",
    adaptive_stop: bool = False,
    confirmatory: bool = False,
    n_jobs: int,
    seed: int,
) -> LabelPermutationReport:
    y_np = np.asarray(y_raw)
    is_clf, is_binary, y_num = _infer_target_kind(y_np)
    if is_clf:
        _, y_model = np.unique(y_np, return_inverse=True)
        n_cls = len(np.unique(y_model))
        chance = 0.5 if is_binary else 1.0 / max(2, n_cls)
    else:
        y_model = y_num
        chance = 0.0

    X_eval = X_in
    est = estimator
    if est is None:
        if isinstance(X_in, pd.DataFrame):
            X_eval = X_in
            core_est = (
                LogisticRegression(max_iter=300, random_state=seed)
                if (is_clf and len(X_in) <= 2000)
                else (
                    RandomForestClassifier(n_estimators=25, max_depth=5, random_state=seed, n_jobs=1)
                    if is_clf
                    else Ridge(random_state=seed)
                )
            )
            est = Pipeline([("prep", VeriPatternTabularPreprocessor(scale=True)), ("est", core_est)])
        else:
            est = (
                LogisticRegression(max_iter=300, random_state=seed)
                if is_clf
                else Ridge(random_state=seed)
            )

    splitter = _build_cv_splitter(
        cv,
        y_model,
        is_clf=is_clf,
        groups=groups,
        timestamps=timestamps,
        purge_samples=purge_samples,
        embargo_samples=embargo_samples,
        label_end_times=label_end_times,
        sort_timestamps=sort_timestamps,
        seed=seed,
    )
    obs_score, metric_name = _score_estimator_cv(
        est, X_eval, y_model, splitter, is_clf=is_clf, is_binary=is_binary, metric=metric, groups=groups, do_clone=True
    )

    passed_score: float | None = None
    prefit_gap: float | None = None
    all_steps = _walk_sklearn_estimators([estimator]) if estimator is not None else []
    is_already_fitted = any(
        hasattr(s, attr) for s in all_steps for attr in ("coef_", "feature_importances_", "classes_", "mean_", "n_iter_")
    )
    if estimator is not None and is_already_fitted:
        try:
            passed_score, _ = _score_estimator_cv(
                estimator, X_eval, y_model, splitter, is_clf=is_clf, is_binary=is_binary, metric=metric, groups=groups, do_clone=False
            )
            prefit_gap = round(float(passed_score - obs_score), 4)
        except (ValueError, TypeError, AttributeError, RuntimeError):
            passed_score = None

    req_n = max(1, int(n_permutations))
    perms, used_strategy, null_desc = _generate_structure_preserving_permutations(
        y_model,
        n_permutations=req_n,
        strategy=permutation_strategy,
        groups=groups,
        timestamps=timestamps,
        seed=seed,
    )

    def _eval_one(y_p: np.ndarray) -> float | None:
        try:
            sc, _ = _score_estimator_cv(
                est, X_eval, y_p, splitter, is_clf=is_clf, is_binary=is_binary, metric=metric, groups=groups, do_clone=True
            )
            return sc if np.isfinite(sc) else None
        except (ValueError, TypeError, AttributeError, RuntimeError):
            return None

    eff_adaptive = False if confirmatory else adaptive_stop
    raw_scores: list[float | None] = []
    stopped_early = False
    if eff_adaptive and req_n > 19:
        batch_sz = 19
        for start in range(0, len(perms), batch_sz):
            chunk = perms[start : start + batch_sz]
            if n_jobs == 1 or len(chunk) <= 4:
                chunk_res = [_eval_one(yp) for yp in chunk]
            else:
                chunk_res = Parallel(n_jobs=n_jobs, prefer="threads")(delayed(_eval_one)(yp) for yp in chunk)
            raw_scores.extend(chunk_res)
            ok_so_far = [s for s in raw_scores if s is not None]
            if len(ok_so_far) >= 19 and start + batch_sz < len(perms):
                k_ge = int(np.sum(np.asarray(ok_so_far) >= obs_score - 1e-12))
                cur_p = (1 + k_ge) / (len(ok_so_far) + 1)
                if cur_p > 0.30 and float(np.mean(ok_so_far)) <= chance + 0.05:
                    stopped_early = True
                    break
    else:
        if n_jobs == 1 or len(perms) <= 4:
            raw_scores = [_eval_one(yp) for yp in perms]
        else:
            raw_scores = Parallel(n_jobs=n_jobs, prefer="threads")(delayed(_eval_one)(yp) for yp in perms)

    ok_scores = [float(s) for s in raw_scores if s is not None]
    n_failed = len(raw_scores) - len(ok_scores)
    warns: list[str] = []

    if n_failed > 0:
        warns.append(
            f"{n_failed}/{len(raw_scores)} permutation evaluation(s) failed; failed runs were omitted (no synthetic chance substitution)."
        )

    if not ok_scores:
        return LabelPermutationReport(
            permutation_strategy=used_strategy,
            null_methodology=null_desc,
            metric_name=metric_name,
            chance_level=round(chance, 4),
            observed_cv_score=round(obs_score, 4),
            permuted_cv_mean=round(chance, 4),
            permuted_cv_std=0.0,
            p_value=1.0,
            attainable_min_p_value=1.0,
            n_permutations=len(raw_scores),
            n_successful_permutations=0,
            n_failed_permutations=n_failed,
            stopped_early=stopped_early,
            evidence_tier="screening",
            is_confirmatory=False,
            null_distribution_scores=[],
            seed=seed,
            n_jobs=n_jobs,
            passed_pipeline_score=round(passed_score, 4) if passed_score is not None else None,
            prefit_optimism_gap=prefit_gap,
            uncloned_perm_score=None,
            leak_suspected=False,
            contamination_suspected=False,
            signal_beyond_null=False,
            passed=False,
            warnings=warns + ["All permutation runs failed; permutation validity check could not complete."],
        )

    perm_arr = np.asarray(ok_scores, dtype=float)
    perm_mean = float(np.mean(perm_arr))
    perm_std = float(np.std(perm_arr))
    min_p = float(1.0 / (len(perm_arr) + 1))
    p_val = float((1 + np.sum(perm_arr >= obs_score - 1e-12)) / (len(perm_arr) + 1))

    if min_p > 0.05 + 1e-9:
        warns.append(
            f"Attainable add-one p-value resolution is p_min={min_p:.4f} with {len(perm_arr)} successful permutations (> 0.05); pass n_permutations>=19 for 5% significance resolution."
        )

    # Also test uncloned deep copy on one shuffle to detect custom non-resetting caches
    uncloned_perm: float | None = None
    if estimator is not None:
        try:
            dc = copy.deepcopy(estimator)
            split0_tr, split0_te = next(splitter.split(X_eval, perms[0], groups) if groups is not None else splitter.split(X_eval, perms[0]))
            X_tr0 = X_eval.iloc[split0_tr] if isinstance(X_eval, pd.DataFrame) else X_eval[split0_tr]
            X_te0 = X_eval.iloc[split0_te] if isinstance(X_eval, pd.DataFrame) else X_eval[split0_te]
            dc.fit(X_tr0, perms[0][split0_tr])
            if is_clf and is_binary and hasattr(dc, "predict_proba"):
                uncloned_perm = float(roc_auc_score(perms[0][split0_te], dc.predict_proba(X_te0)[:, 1]))
            elif is_clf:
                from sklearn.metrics import balanced_accuracy_score

                uncloned_perm = float(balanced_accuracy_score(perms[0][split0_te], dc.predict(X_te0)))
            else:
                uncloned_perm = float(r2_score(perms[0][split0_te], dc.predict(X_te0)))
        except (ValueError, TypeError, AttributeError, RuntimeError):
            uncloned_perm = None

    leak_suspected = False
    if perm_mean > chance + 0.12:
        leak_suspected = True
        warns.append(
            f"Label-permutation test ({used_strategy}) scored {perm_mean:.3f} vs random chance {chance:.3f}; model learns above chance on permuted labels."
        )
    if prefit_gap is not None and prefit_gap > 0.04:
        leak_suspected = True
        warns.append(
            f"Pre-fitted pipeline optimism gap={prefit_gap:+.4f} (passed_score={passed_score:.4f} vs clean CV={obs_score:.4f})."
        )
    if uncloned_perm is not None and uncloned_perm > chance + 0.15 and perm_mean <= chance + 0.10:
        leak_suspected = True
        warns.append(
            f"Stateful transformer carry-over detected: uncloned pipeline scored {uncloned_perm:.3f} on permuted labels."
        )
    if p_val > 0.15 and obs_score > chance + 0.02:
        warns.append(f"Observed CV score {obs_score:.3f} is not statistically distinguishable from null noise (p={p_val:.3f}).")
    if stopped_early:
        warns.append(
            "Adaptive early stopping halted permutations early; result is screening evidence rather than a fixed-sample confirmatory p-value."
        )

    is_conf = bool(confirmatory and not stopped_early and len(ok_scores) >= 199)
    ev_tier: Literal["screening", "confirmatory"] = "confirmatory" if is_conf else "screening"
    sig_beyond_null = bool((not leak_suspected) and (p_val <= 0.05) and (obs_score > chance + 0.02))

    _ = DummyClassifier
    return LabelPermutationReport(
        permutation_strategy=used_strategy,
        null_methodology=null_desc,
        metric_name=metric_name,
        chance_level=round(chance, 4),
        observed_cv_score=round(obs_score, 4),
        permuted_cv_mean=round(perm_mean, 4),
        permuted_cv_std=round(perm_std, 4),
        p_value=round(p_val, 6),
        attainable_min_p_value=round(min_p, 6),
        n_permutations=len(raw_scores),
        n_successful_permutations=len(ok_scores),
        n_failed_permutations=n_failed,
        stopped_early=stopped_early,
        evidence_tier=ev_tier,
        is_confirmatory=is_conf,
        null_distribution_scores=[round(s, 4) for s in ok_scores],
        seed=seed,
        n_jobs=n_jobs,
        passed_pipeline_score=round(passed_score, 4) if passed_score is not None else None,
        prefit_optimism_gap=prefit_gap,
        uncloned_perm_score=round(uncloned_perm, 4) if uncloned_perm is not None else None,
        leak_suspected=leak_suspected,
        contamination_suspected=leak_suspected,
        signal_beyond_null=sig_beyond_null,
        passed=not leak_suspected,
        warnings=warns,
    )


def audit(
    data_or_estimator: Any,
    X: Any | None = None,
    y: Any | None = None,
    *,
    target: str | None = None,
    test_data: Any | None = None,
    X_test: Any | None = None,
    y_test: Any | None = None,
    timestamp: str | Any | None = None,
    timestamps: Any | None = None,
    sort_timestamps: bool = False,
    strict_timestamps: bool = False,
    groups: str | Any | None = None,
    groups_test: Any | None = None,
    cv: Any = "auto",
    forecast_horizon: int | None = None,
    purge_samples: int = 0,
    embargo_samples: int = 0,
    label_end_times: str | Any | None = None,
    split: tuple[Any, Any] | None = None,
    feature_available_at: Mapping[str, str] | None = None,
    fold_contract: FoldContract | None = None,
    interaction_features: Sequence[str] | None = None,
    preprocessors: list[Any] | None = None,
    feature_selectors: list[Any] | None = None,
    non_temporal: bool = False,
    independent_entities: bool = False,
    metric: str = "auto",
    adversarial_check: bool = True,
    profile: Literal["fast", "standard", "permutation", "confirmatory", "strict"] = "fast",
    run_permutation_test: bool | None = None,
    n_permutations: int = 19,
    permutation_strategy: str = "auto",
    adaptive_stop: bool = False,
    n_jobs: int = -1,
    config: VeriPatternConfig | str | Path | None = None,
    registry: Any | None = None,
    experiment_name: str | None = None,
    output_html: str | Path | None = None,
    output_json: str | Path | None = None,
    output_sarif: str | Path | None = None,
    seed: int = 42,
) -> AuditSuiteReport:
    """
    Fast, zero-boilerplate VeriPattern audit entrypoint supporting both:
      1. `veripattern.audit(df, target="y", test_data=df_test, ...)`
      2. `veripattern.audit(sklearn_pipeline, X, y, cv=5, run_permutation_test=True, n_jobs=-1)`
    """
    t0 = time.perf_counter()
    cfg = config if isinstance(config, VeriPatternConfig) else load_veripattern_config(config)

    estimator_obj: Any | None = None
    pipeline_findings: list[str] = []
    if _is_sklearn_like(data_or_estimator):
        estimator_obj = data_or_estimator
        if X is None:
            raise ValueError("When auditing a scikit-learn Pipeline/estimator, provide `X` (and `y` or `target=`).")
        raw_input = _load_audit_input(X)
        y_input = y
        if y_input is None and isinstance(raw_input, pd.DataFrame) and target and target in raw_input.columns:
            y_input = raw_input[target].to_numpy()
    else:
        raw_input = _load_audit_input(data_or_estimator)
        if X is not None and y is None:
            # Support `audit(X_array, y_array)` as well
            y_input = X
        else:
            y_input = y

    if split is not None:
        if test_data is not None or X_test is not None:
            raise ValueError("Pass either `split=(train_idx, test_idx)` or `test_data`/`X_test`, not both.")
        full = _to_dataframe(raw_input)
        train_idx, test_idx = (np.asarray(part, dtype=int) for part in split)
        if len(train_idx) == 0 or len(test_idx) == 0:
            raise ValueError("`split` needs non-empty train and test indices.")
        if min(train_idx.min(), test_idx.min()) < 0 or max(train_idx.max(), test_idx.max()) >= len(full):
            raise ValueError("`split` indices must be valid row positions of the supplied data.")

        def _take(values: Any, idx: np.ndarray) -> Any:
            if values is None or isinstance(values, str):
                return values
            if isinstance(values, (pd.Series, pd.Index)):
                return values.iloc[idx].reset_index(drop=True) if isinstance(values, pd.Series) else values[idx]
            return np.asarray(values)[idx]

        test_data = full.iloc[test_idx].reset_index(drop=True)
        y_test = _take(y_input, test_idx) if y_test is None else y_test
        groups_test = _take(groups, test_idx) if groups_test is None else groups_test
        raw_input = full.iloc[train_idx].reset_index(drop=True)
        y_input = _take(y_input, train_idx)
        groups = _take(groups, train_idx)
        timestamps = _take(timestamps, train_idx)
        timestamp = _take(timestamp, train_idx)
        label_end_times = _take(label_end_times, train_idx)
    df = _to_dataframe(raw_input)
    if fold_contract is not None:
        if feature_available_at is not None or label_end_times is not None:
            raise ValueError("A fold contract owns feature availability and label-end settings; do not specify them twice.")
        feature_available_at = fold_contract.feature_available_at or None
        label_end_times = fold_contract.label_end_column
    original_rows = df
    for argument, column in (("target", target), ("timestamp", timestamp), ("groups", groups), ("label_end_times", label_end_times)):
        if isinstance(column, str) and column not in df.columns:
            raise ValueError(f"{argument} column {column!r} does not exist in the training data.")
    ts_col = timestamp if isinstance(timestamp, str) and timestamp in df.columns else None
    grp_col = groups if isinstance(groups, str) and groups in df.columns else None
    tgt_col = target if isinstance(target, str) and target in df.columns else None
    end_col = label_end_times if isinstance(label_end_times, str) and label_end_times in df.columns else None

    if tgt_col and y_input is None:
        y_input = df[tgt_col].to_numpy()
    y_vec = np.asarray(y_input) if y_input is not None else None

    ts_vec = (
        pd.Series(timestamps)
        if timestamps is not None
        else (pd.Series(timestamp) if timestamp is not None and ts_col is None else (df[ts_col] if ts_col else None))
    )
    grp_vec = df[grp_col].to_numpy() if grp_col else (np.asarray(groups) if groups is not None else None)
    end_vec = (
        df[end_col]
        if end_col
        else (pd.Series(label_end_times) if label_end_times is not None and not isinstance(label_end_times, str) else None)
    )

    timestamp_manifest: dict[str, Any] = {
        "timestamps_supplied": ts_vec is not None,
        "monotonic": None,
        "sorted_by_veripattern": False,
        "original_row_ids_preserved": False,
    }
    if ts_vec is not None:
        ts_parsed = pd.to_datetime(ts_vec, errors="coerce")
        has_bad_ts = bool(ts_parsed.isna().any())
        is_mono = bool((not has_bad_ts) and ts_parsed.is_monotonic_increasing)
        timestamp_manifest["monotonic"] = is_mono
        if sort_timestamps and not has_bad_ts and not is_mono:
            order = np.argsort(ts_parsed.to_numpy(), kind="mergesort")
            df = df.iloc[order].reset_index(drop=True)
            ts_vec = ts_vec.iloc[order].reset_index(drop=True)
            if y_vec is not None:
                y_vec = y_vec[order]
            if grp_vec is not None:
                grp_vec = grp_vec[order]
            if end_vec is not None:
                end_vec = end_vec.iloc[order].reset_index(drop=True)
            timestamp_manifest["monotonic"] = True
            timestamp_manifest["sorted_by_veripattern"] = True
            timestamp_manifest["original_row_ids_preserved"] = True
            timestamp_manifest["sample_row_mapping_preview"] = [int(i) for i in order[:10]]
            pipeline_findings.append("Sorted records chronologically by timestamp while preserving original row index mapping.")
        elif not is_mono:
            if strict_timestamps or profile == "strict":
                raise ValueError(
                    "Temporal audit blocked in strict mode: timestamps are not monotonically sorted. "
                    "Pass `sort_timestamps=True` or pre-sort records chronologically."
                )
            pipeline_findings.append(
                "Non-monotonic timestamps supplied with `sort_timestamps=False`; chronological ordering is unverified."
            )

    availability_cols = set(feature_available_at.values()) if feature_available_at is not None else set()
    if tgt_col is not None and feature_available_at is not None and tgt_col in (set(feature_available_at) | availability_cols):
        raise ValueError("The target cannot be part of a feature availability contract.")
    drop_cols = [c for c in df.columns if c in {tgt_col, ts_col, grp_col, end_col} | availability_cols]
    X_features = df.drop(columns=drop_cols) if drop_cols else df

    split_source = test_data if test_data is not None else X_test
    df_test_raw = None
    df_test_features: pd.DataFrame | None = None
    groups_te_vec = np.asarray(groups_test) if groups_test is not None else None
    y_test_vec = np.asarray(y_test) if y_test is not None else None
    if split_source is not None:
        df_test_raw = _to_dataframe(_load_audit_input(split_source))
        if tgt_col and tgt_col in df_test_raw.columns and y_test_vec is None:
            y_test_vec = df_test_raw[tgt_col].to_numpy()
        if grp_col and grp_col in df_test_raw.columns and groups_te_vec is None:
            groups_te_vec = df_test_raw[grp_col].to_numpy()
        drop_te = [c for c in df_test_raw.columns if c in {tgt_col, ts_col, grp_col, end_col} | availability_cols]
        df_test_features = df_test_raw.drop(columns=drop_te) if drop_te else df_test_raw

    pipe_preprocs = list(preprocessors) if preprocessors is not None else []
    pipe_selectors = list(feature_selectors) if feature_selectors is not None else []
    if estimator_obj is not None:
        walked = _walk_sklearn_estimators([estimator_obj])
        for step in walked:
            if any(hasattr(step, a) for a in ("support_", "scores_", "pvalues_", "ranking_")):
                pipe_selectors.append(step)
                pipeline_findings.append(f"Pre-fitted feature selector inside pipeline: {type(step).__name__}")
            elif any(
                hasattr(step, a)
                for a in ("mean_", "scale_", "statistics_", "n_samples_seen_", "data_min_", "categories_", "idf_", "encodings_")
            ):
                pipe_preprocs.append(step)
                pipeline_findings.append(f"Pre-fitted transformer inside pipeline: {type(step).__name__}")
            elif any(hasattr(step, a) for a in ("coef_", "feature_importances_", "classes_")):
                pipeline_findings.append(f"Already-fitted final estimator passed: {type(step).__name__}")

        eff_preprocs: list[Any] | None = pipe_preprocs if pipe_preprocs else walked
        eff_selectors: list[Any] | None = pipe_selectors if pipe_selectors else []
    else:
        eff_preprocs = preprocessors
        eff_selectors = feature_selectors

    holdout_reuse_info: dict[str, Any] | None = None
    holdout_reuse_cnt: int | None = None
    if registry is not None and df_test_features is not None and hasattr(registry, "get_holdout_reuse_report"):
        from veripattern.registry.experiments import compute_holdout_hash

        h_hash = compute_holdout_hash(df_test_features)
        hr = registry.get_holdout_reuse_report(h_hash)
        holdout_reuse_cnt = int(hr.get("reuse_count", 0))
        holdout_reuse_info = hr

    eff_purge = int(purge_samples)
    if cv == "purged_walk_forward" and eff_purge == 0 and forecast_horizon is not None and forecast_horizon > 0:
        eff_purge = int(forecast_horizon)
    eff_embargo = int(embargo_samples)
    purge_verified = bool(end_vec is not None or eff_purge > 0 or eff_embargo > 0)
    purge_rationale = (
        f"label_end_times={'supplied' if end_vec is not None else 'none'}, "
        f"purge_samples={eff_purge}, embargo_samples={eff_embargo}"
    )
    if cv == "purged_walk_forward" and not purge_verified:
        pipeline_findings.append(
            "Purging not verified: `cv='purged_walk_forward'` selected without `label_end_times`, `purge_samples`, or `forecast_horizon`."
        )

    inferred_is_clf = bool(y_vec is not None and _infer_target_kind(y_vec)[0])
    cv_label = _resolve_cv_strategy_name(
        cv,
        is_clf=inferred_is_clf,
        groups=grp_vec,
        timestamps=ts_vec,
        purge_samples=eff_purge,
        embargo_samples=eff_embargo,
    )

    additional_checks = []
    if fold_contract is not None:
        if (timestamps is not None or (timestamp is not None and ts_col is None)
            or (groups is not None and grp_col is None)):
            raise ValueError("Fold contracts use named prediction and entity columns, not metadata arrays.")
        additional_checks.append(audit_fold_boundaries(
            original_rows, fold_contract.folds, prediction_time=ts_col,
            feature_available_at=fold_contract.feature_available_at, label_end_column=end_col,
            entity_column=grp_col, allow_known_entities=fold_contract.allow_known_entities, target_column=tgt_col,
        ))
    if feature_available_at is not None:
        if ts_col is None or timestamps is not None:
            raise ValueError("Point-in-time contracts require a named prediction timestamp column and no timestamp override.")
        if label_end_times is not None and end_col is None:
            raise ValueError("Point-in-time contracts require a named label-end column if label windows are declared.")
        splits = {"train": df}
        if df_test_raw is not None:
            splits["holdout"] = df_test_raw
        additional_checks.append(check_point_in_time(
            splits, prediction_time=ts_col, feature_available_at=feature_available_at,
            label_end_column=end_col, entity_column=grp_col,
        ))
    if interaction_features is not None:
        additional_checks.append(screen_interactions(
            X_features, y_vec, interaction_features,
            iid_declared=non_temporal and independent_entities and ts_vec is None and grp_vec is None,
            seed=seed,
        ))

    leakage_rep = LeakageAuditor().audit(
        X_features,
        y_vec,
        X_test=df_test_features,
        y_test=y_test_vec,
        timestamps=ts_vec,
        groups=grp_vec,
        groups_test=groups_te_vec,
        cv_strategy=cv_label,
        forecast_horizon=forecast_horizon,
        preprocessors=eff_preprocs,
        feature_selectors=eff_selectors,
        non_temporal=non_temporal and ts_vec is None,
        independent_entities=independent_entities,
        run_adversarial_check=adversarial_check,
        holdout_reuse_count=holdout_reuse_cnt,
        additional_checks=additional_checks,
        config=cfg,
    )

    perm_rep: LabelPermutationReport | None = None
    is_conf_profile = profile == "confirmatory"
    eff_perm_enabled = (
        bool(run_permutation_test)
        if run_permutation_test is not None
        else (estimator_obj is not None or profile in ("permutation", "confirmatory", "strict"))
    )
    eff_n_perms = (
        max(n_permutations, 199)
        if is_conf_profile
        else (max(n_permutations, 49) if profile == "strict" else n_permutations)
    )
    if eff_perm_enabled and y_vec is not None and len(X_features) >= 12:
        eff_jobs = n_jobs if n_jobs != -1 else cfg.thresholds.n_jobs
        perm_rep = _run_permutation_backstop(
            estimator_obj,
            X_features,
            y_vec,
            cv=cv,
            groups=grp_vec,
            timestamps=ts_vec,
            purge_samples=eff_purge,
            embargo_samples=eff_embargo,
            label_end_times=end_vec,
            sort_timestamps=sort_timestamps,
            metric=metric,
            n_permutations=eff_n_perms,
            permutation_strategy=permutation_strategy,
            adaptive_stop=adaptive_stop,
            confirmatory=is_conf_profile,
            n_jobs=eff_jobs,
            seed=seed,
        )
        if perm_rep.warnings:
            pipeline_findings.extend(perm_rep.warnings)

    has_fail = leakage_rep.has_failures or bool(perm_rep and perm_rep.leak_suspected)
    assessment = "ISSUES_FOUND" if has_fail else leakage_rep.overall_assessment
    passed = assessment == "NO_KNOWN_ISSUES" and not leakage_rep.has_suppressions

    recs: list[str] = []
    if leakage_rep.has_failures:
        failed_ids = [c.check_id for c in leakage_rep.checks if c.status == "fail"]
        recs.append(f"Resolve failed check(s): {', '.join(failed_ids)}.")
    if leakage_rep.inferred_group_candidates and grp_vec is None and not independent_entities:
        recs.append(
            f"Detected entity/group candidate(s) {leakage_rep.inferred_group_candidates}; pass `groups='{leakage_rep.inferred_group_candidates[0]}'` or `independent_entities=True`."
        )
    if leakage_rep.inferred_timestamp_candidates and ts_vec is None and not non_temporal:
        recs.append(
            f"Detected datetime/timestamp candidate(s) {leakage_rep.inferred_timestamp_candidates}; pass `timestamp='{leakage_rep.inferred_timestamp_candidates[0]}'` or `non_temporal=True`."
        )
    if perm_rep and perm_rep.leak_suspected:
        recs.append("Empirical label-permutation backstop detected suspicious leakage or pre-fit pipeline state carry-over.")
    if not recs:
        recs.append(
            f"Evaluated {leakage_rep.checks_evaluated}/{len(leakage_rep.checks)} checks ({leakage_rep.evidence_coverage_pct:.0f}% coverage)."
        )

    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    summary = (
        f"[{assessment}] {leakage_rep.summary} ({elapsed_ms:.1f} ms)"
        + (f" | Permutation test: obs={perm_rep.observed_cv_score:.3f}, perm={perm_rep.permuted_cv_mean:.3f} (p={perm_rep.p_value:.3g})." if perm_rep else "")
    )

    if registry is not None and df_test_features is not None and hasattr(registry, "log_experiment"):
        from veripattern.registry.experiments import ExperimentRecord, compute_holdout_hash

        tr_hash = compute_holdout_hash(X_features)
        ho_hash = compute_holdout_hash(df_test_features)
        registry.log_experiment(
            ExperimentRecord(
                name=experiment_name or "veripattern-audit",
                dataset_id="audit-table",
                dataset_hash=tr_hash,
                holdout_dataset_hash=ho_hash,
                holdout_metric_value=perm_rep.observed_cv_score if perm_rep else None,
                target_column=tgt_col,
                cv_strategy=cv_label,
                leakage_passed=not has_fail,
                seed=seed,
            )
        )

    out = AuditSuiteReport(
        summary=summary,
        overall_assessment=assessment,  # type: ignore[arg-type]
        passed=passed,
        has_failures=has_fail,
        elapsed_ms=elapsed_ms,
        profile=profile,
        cv_strategy_used=cv_label,
        purge_verified=purge_verified,
        purge_samples=eff_purge,
        embargo_samples=eff_embargo,
        purge_rationale=purge_rationale,
        timestamp_manifest=timestamp_manifest,
        sample_count=len(X_features),
        feature_count=int(X_features.shape[1]),
        pipeline_inspected=type(estimator_obj).__name__ if estimator_obj is not None else None,
        pipeline_findings=pipeline_findings,
        leakage_report=leakage_rep,
        drift_assessment=leakage_rep.drift_assessment,
        permutation_report=perm_rep,
        holdout_reuse_report=holdout_reuse_info,
        recommendations=recs,
    )
    if output_html is not None:
        out.to_html(output_html)
    if output_json is not None:
        out.to_json(output_json)
    if output_sarif is not None:
        out.to_sarif(output_sarif)
    return out
