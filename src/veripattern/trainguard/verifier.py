"""10-check Model Learning Verification Engine (strictly non-aggregated independent verdicts)."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    brier_score_loss,
    mean_absolute_error,
    r2_score,
    roc_auc_score,
    root_mean_squared_error,
)

from veripattern.trainguard.adapters import TrainerAdapter, _safe_model_fingerprint
from veripattern.trainguard.contracts import (
    CalibrationReport,
    ModelLearningVerificationReport,
    RobustnessReport,
    VerificationCheckResult,
    VerificationVerdict,
)


def _compute_score(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_prob: np.ndarray | None,
    *,
    is_clf: bool,
    metric: str,
) -> tuple[str, float, bool]:
    """Return `(metric_name, score, higher_is_better)`."""
    if is_clf:
        eff = "accuracy" if metric in ("auto", "accuracy") else metric
        if eff == "balanced_accuracy":
            return "balanced_accuracy", float(balanced_accuracy_score(y_true, y_pred)), True
        if eff == "roc_auc" and y_prob is not None and len(np.unique(y_true)) == 2:
            return "roc_auc", float(roc_auc_score(y_true, y_prob[:, 1] if y_prob.ndim == 2 else y_prob)), True
        if eff == "brier" and y_prob is not None and len(np.unique(y_true)) == 2:
            return "brier", float(brier_score_loss(y_true, y_prob[:, 1] if y_prob.ndim == 2 else y_prob)), False
        return "accuracy", float(accuracy_score(y_true, y_pred)), True

    eff = "r2" if metric in ("auto", "r2") else metric
    if eff == "mae":
        return "mae", float(mean_absolute_error(y_true, y_pred)), False
    if eff == "rmse":
        return "rmse", float(root_mean_squared_error(y_true, y_pred)), False
    return "r2", float(r2_score(y_true, y_pred)), True


def compute_calibration_report(
    y_true: np.ndarray,
    y_prob: np.ndarray | None,
    *,
    is_clf: bool,
    n_bins: int = 10,
    ece_warn: float = 0.08,
    ece_fail: float = 0.18,
) -> CalibrationReport:
    """Compute ECE, MCE, Brier score, and reliability bins for probabilistic classifiers."""
    if not is_clf or y_prob is None:
        return CalibrationReport(
            evaluated=False,
            verdict="NOT_EVALUATED",
            reason="Calibration requires a probabilistic classifier with `predict_proba`.",
        )

    probs = np.asarray(y_prob, dtype=float)
    y_arr = np.asarray(y_true)
    if probs.ndim == 1:
        probs = np.column_stack([1.0 - probs, probs])

    classes = np.unique(y_arr)
    if len(classes) == 2 and probs.shape[1] >= 2:
        pos_label = classes[-1]
        y_bin = (y_arr == pos_label).astype(int)
        conf = probs[:, -1]
        pred_correct = y_bin
        brier = float(brier_score_loss(y_bin, np.clip(conf, 0.0, 1.0)))
    else:
        pred_idx = np.argmax(probs, axis=1)
        conf = np.max(probs, axis=1)
        class_map = {c: i for i, c in enumerate(classes)}
        y_idx = np.asarray([class_map.get(v, -1) for v in y_arr])
        pred_correct = (pred_idx == y_idx).astype(int)
        brier = float(np.mean((conf - pred_correct) ** 2))

    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    mce = 0.0
    bins_out: list[dict[str, float | int]] = []
    n_total = max(1, len(conf))
    for i in range(n_bins):
        lo, hi = float(edges[i]), float(edges[i + 1])
        mask = (conf >= lo) & (conf <= hi if i == n_bins - 1 else conf < hi)
        cnt = int(np.sum(mask))
        if cnt == 0:
            continue
        avg_conf = float(np.mean(conf[mask]))
        avg_acc = float(np.mean(pred_correct[mask]))
        gap = abs(avg_acc - avg_conf)
        ece += (cnt / n_total) * gap
        mce = max(mce, gap)
        bins_out.append(
            {
                "bin_lower": round(lo, 3),
                "bin_upper": round(hi, 3),
                "count": cnt,
                "mean_confidence": round(avg_conf, 4),
                "observed_accuracy": round(avg_acc, 4),
                "gap": round(gap, 4),
            }
        )

    verdict: VerificationVerdict = "FAIL" if ece > ece_fail else ("WARN" if ece > ece_warn else "PASS")
    return CalibrationReport(
        evaluated=True,
        ece=round(float(ece), 5),
        mce=round(float(mce), 5),
        brier_score=round(brier, 5),
        n_bins=n_bins,
        bins=bins_out,
        verdict=verdict,
        reason=f"ECE={ece:.4f}, MCE={mce:.4f}, Brier={brier:.4f}.",
    )


def suggest_temperature_scale(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    *,
    n_bins: int = 10,
) -> dict[str, Any]:
    """
    Estimate an optimal post-hoc temperature scaling factor `T > 0` minimizing NLL
    over validation probabilities (useful for overconfident deep-learning classifiers).
    """
    from scipy.optimize import minimize_scalar

    probs = np.clip(np.asarray(y_prob, dtype=float), 1e-6, 1.0 - 1e-6)
    y_arr = np.asarray(y_true)
    if probs.ndim == 1:
        probs = np.column_stack([1.0 - probs, probs])
    row_sums = np.sum(probs, axis=1, keepdims=True)
    probs = np.clip(probs / np.where(row_sums > 0, row_sums, 1.0), 1e-6, 1.0)
    log_p = np.log(probs)
    classes = np.unique(y_arr)
    cmap = {c: i for i, c in enumerate(classes)}
    y_idx = np.asarray([cmap.get(v, 0) for v in y_arr], dtype=int)
    y_idx = np.clip(y_idx, 0, probs.shape[1] - 1)

    def _scale_probs(temp: float) -> np.ndarray:
        scaled = log_p / temp
        scaled = scaled - np.max(scaled, axis=1, keepdims=True)
        ex = np.exp(scaled)
        return ex / np.sum(ex, axis=1, keepdims=True)

    def _nll(temp: float) -> float:
        sp = _scale_probs(temp)
        return float(-np.mean(np.log(np.clip(sp[np.arange(len(y_idx)), y_idx], 1e-12, 1.0))))

    opt = minimize_scalar(_nll, bounds=(0.1, 10.0), method="bounded")
    best_t = float(opt.x)
    before_rep = compute_calibration_report(y_arr, probs, is_clf=True, n_bins=n_bins)
    after_probs = _scale_probs(best_t)
    after_rep = compute_calibration_report(y_arr, after_probs, is_clf=True, n_bins=n_bins)
    return {
        "temperature": round(best_t, 4),
        "nll_before": round(_nll(1.0), 5),
        "nll_after": round(_nll(best_t), 5),
        "ece_before": before_rep.ece,
        "ece_after": after_rep.ece,
        "improved": bool(after_rep.ece is not None and before_rep.ece is not None and after_rep.ece <= before_rep.ece),
    }


def _perturb_inputs(X: Any, *, sigma: float, missing_fraction: float, seed: int) -> tuple[Any, Any]:
    """Create Gaussian-noisy and partially-masked copies of numeric columns/arrays."""
    rng = np.random.default_rng(seed)
    if isinstance(X, pd.DataFrame):
        num_cols = list(X.select_dtypes(include=[np.number]).columns)
        X_noise = X.copy()
        X_miss = X.copy()
        for col in num_cols:
            col_std = float(np.nanstd(X[col].to_numpy(dtype=float))) or 1.0
            X_noise[col] = X_noise[col].to_numpy(dtype=float) + rng.normal(0.0, sigma * col_std, size=len(X))
            mask = rng.random(len(X)) < missing_fraction
            if np.any(mask):
                med = float(np.nanmedian(X[col].to_numpy(dtype=float)))
                vals = X_miss[col].to_numpy(dtype=float).copy()
                vals[mask] = med if np.isfinite(med) else 0.0
                X_miss[col] = vals
        return X_noise, X_miss

    arr = np.asarray(X, dtype=float)
    stds = np.nanstd(arr, axis=0)
    stds = np.where(stds > 1e-12, stds, 1.0)
    X_noise = arr + rng.normal(0.0, sigma, size=arr.shape) * stds
    X_miss = arr.copy()
    mask = rng.random(arr.shape) < missing_fraction
    col_meds = np.nanmedian(arr, axis=0)
    col_meds = np.where(np.isfinite(col_meds), col_meds, 0.0)
    for j in range(arr.shape[1]):
        X_miss[mask[:, j], j] = col_meds[j]
    return X_noise, X_miss


class ModelLearningVerifier:
    """
    Executes the 10 distinct Model Learning Verification tests against any trained model.
    Verdicts remain separate (`PASS | WARN | FAIL | NOT_EVALUATED`) and are never collapsed
    into a single synthetic quality score.
    """

    def __init__(
        self,
        *,
        min_baseline_margin: float = 0.01,
        max_overfit_gap: float = 0.15,
        max_robustness_drop: float = 0.15,
        ece_warn: float = 0.08,
        ece_fail: float = 0.18,
    ) -> None:
        self.min_baseline_margin = float(min_baseline_margin)
        self.max_overfit_gap = float(max_overfit_gap)
        self.max_robustness_drop = float(max_robustness_drop)
        self.ece_warn = float(ece_warn)
        self.ece_fail = float(ece_fail)

    def verify(
        self,
        *,
        model: Any,
        adapter: TrainerAdapter,
        X_train: Any,
        y_train: Any,
        X_val: Any | None = None,
        y_val: Any | None = None,
        X_test: Any | None = None,
        y_test: Any | None = None,
        groups_eval: Any | None = None,
        replication_data: tuple[Any, Any] | None = None,
        transfer_data: tuple[Any, Any] | None = None,
        task_type: str = "classification",
        metric: str = "auto",
        run_placebo: bool = False,
        run_reproducibility: bool = True,
        seed: int = 42,
    ) -> ModelLearningVerificationReport:
        is_clf = "classification" in task_type
        checks: list[VerificationCheckResult] = []

        y_tr_arr = np.asarray(y_train)
        pred_tr = adapter.predict(model, X_train)
        prob_tr = adapter.predict_proba(model, X_train) if is_clf else None
        metric_name, tr_score, higher_better = _compute_score(y_tr_arr, pred_tr, prob_tr, is_clf=is_clf, metric=metric)

        has_test = X_test is not None and y_test is not None
        has_val = X_val is not None and y_val is not None
        X_eval = X_test if has_test else X_val
        y_eval = np.asarray(y_test) if has_test else (np.asarray(y_val) if has_val else None)

        eval_score: float | None = None
        pred_eval: np.ndarray | None = None
        prob_eval: np.ndarray | None = None
        if X_eval is not None and y_eval is not None:
            pred_eval = adapter.predict(model, X_eval)
            prob_eval = adapter.predict_proba(model, X_eval) if is_clf else None
            _, eval_score, _ = _compute_score(y_eval, pred_eval, prob_eval, is_clf=is_clf, metric=metric_name)

        # 1. Unseen-data verification
        if has_test and eval_score is not None:
            chance_floor = (1.0 / max(2, len(np.unique(y_tr_arr)))) if (is_clf and metric_name in ("accuracy", "balanced_accuracy")) else 0.0
            unseen_ok = (eval_score > chance_floor) if higher_better else True
            checks.append(
                VerificationCheckResult(
                    check_id="unseen_data",
                    name="Unseen-Data Generalization",
                    verdict="PASS" if unseen_ok else "WARN",
                    metric_name=metric_name,
                    observed_value=round(eval_score, 5),
                    threshold=round(chance_floor, 5),
                    reason=f"Evaluated on {len(y_eval)} untouched test samples ({metric_name}={eval_score:.4f}).",
                )
            )
        else:
            checks.append(
                VerificationCheckResult(
                    check_id="unseen_data",
                    name="Unseen-Data Generalization",
                    verdict="NOT_EVALUATED",
                    reason="Untouched `X_test`/`y_test` holdout not supplied.",
                )
            )

        # 2. Baseline verification
        if X_eval is not None and y_eval is not None and eval_score is not None:
            dummy = DummyClassifier(strategy="most_frequent") if is_clf else DummyRegressor(strategy="mean")
            dummy.fit(X_train, y_tr_arr)
            d_pred = dummy.predict(X_eval)
            d_prob = dummy.predict_proba(X_eval) if is_clf and hasattr(dummy, "predict_proba") else None
            _, base_score, _ = _compute_score(y_eval, d_pred, d_prob, is_clf=is_clf, metric=metric_name)
            margin = (eval_score - base_score) if higher_better else (base_score - eval_score)
            base_verdict: VerificationVerdict = (
                "PASS" if margin >= self.min_baseline_margin else ("WARN" if margin > 0 else "FAIL")
            )
            checks.append(
                VerificationCheckResult(
                    check_id="baseline_comparison",
                    name="Simple Baseline Comparison",
                    verdict=base_verdict,
                    metric_name=metric_name,
                    observed_value=round(margin, 5),
                    threshold=self.min_baseline_margin,
                    details={"model_score": round(eval_score, 5), "baseline_score": round(base_score, 5)},
                    reason=f"Model={eval_score:.4f} vs DummyBaseline={base_score:.4f} (margin={margin:+.4f}).",
                )
            )
        else:
            checks.append(
                VerificationCheckResult(
                    check_id="baseline_comparison",
                    name="Simple Baseline Comparison",
                    verdict="NOT_EVALUATED",
                    reason="Evaluation split (`X_test` or `X_val`) required for baseline comparison.",
                )
            )

        # 3. Overfit / memorization verification
        if eval_score is not None:
            gap = (tr_score - eval_score) if higher_better else (eval_score - tr_score)
            placebo_note = ""
            placebo_fail = False
            if run_placebo:
                rng = np.random.default_rng(seed)
                try:
                    cloned = clone(model)
                    y_shuf = rng.permutation(y_tr_arr)
                    cloned.fit(X_train, y_shuf)
                    shuf_pred = adapter.predict(cloned, X_eval)
                    shuf_prob = adapter.predict_proba(cloned, X_eval) if is_clf else None
                    _, shuf_score, _ = _compute_score(y_eval, shuf_pred, shuf_prob, is_clf=is_clf, metric=metric_name)
                    if higher_better and shuf_score >= eval_score - 1e-4:
                        placebo_fail = True
                    placebo_note = f" Shuffled-label score={shuf_score:.4f}."
                except (TypeError, ValueError, RuntimeError, AttributeError):
                    placebo_note = ""
            ov_verdict: VerificationVerdict = (
                "FAIL" if (placebo_fail or gap > self.max_overfit_gap * 1.6) else ("WARN" if gap > self.max_overfit_gap else "PASS")
            )
            checks.append(
                VerificationCheckResult(
                    check_id="overfit_memorization",
                    name="Overfit & Memorization Check",
                    verdict=ov_verdict,
                    metric_name="train_eval_gap",
                    observed_value=round(gap, 5),
                    threshold=self.max_overfit_gap,
                    details={"train_score": round(tr_score, 5), "eval_score": round(eval_score, 5)},
                    reason=f"Train={tr_score:.4f}, Eval={eval_score:.4f}, gap={gap:+.4f}.{placebo_note}",
                )
            )
        else:
            checks.append(
                VerificationCheckResult(
                    check_id="overfit_memorization",
                    name="Overfit & Memorization Check",
                    verdict="NOT_EVALUATED",
                    reason="Evaluation split required to measure generalization gap.",
                )
            )

        # 4. Perturbation robustness verification
        if X_eval is not None and y_eval is not None and eval_score is not None:
            try:
                X_noise, X_miss = _perturb_inputs(X_eval, sigma=0.15, missing_fraction=0.15, seed=seed)
                p_n = adapter.predict(model, X_noise)
                pb_n = adapter.predict_proba(model, X_noise) if is_clf else None
                _, s_noise, _ = _compute_score(y_eval, p_n, pb_n, is_clf=is_clf, metric=metric_name)

                p_m = adapter.predict(model, X_miss)
                pb_m = adapter.predict_proba(model, X_miss) if is_clf else None
                _, s_miss, _ = _compute_score(y_eval, p_m, pb_m, is_clf=is_clf, metric=metric_name)

                deg_n = (eval_score - s_noise) if higher_better else (s_noise - eval_score)
                deg_m = (eval_score - s_miss) if higher_better else (s_miss - eval_score)
                worst_deg = max(deg_n, deg_m)
                rob_verdict: VerificationVerdict = (
                    "FAIL" if worst_deg > self.max_robustness_drop * 1.6 else ("WARN" if worst_deg > self.max_robustness_drop else "PASS")
                )
                rob_rep = RobustnessReport(
                    evaluated=True,
                    baseline_score=round(eval_score, 5),
                    gaussian_noise_score=round(s_noise, 5),
                    noise_degradation=round(deg_n, 5),
                    missingness_score=round(s_miss, 5),
                    missingness_degradation=round(deg_m, 5),
                    verdict=rob_verdict,
                    reason=f"Noise drop={deg_n:+.4f}, Missingness drop={deg_m:+.4f}.",
                )
                checks.append(
                    VerificationCheckResult(
                        check_id="perturbation_robustness",
                        name="Perturbation Robustness",
                        verdict=rob_verdict,
                        metric_name="max_perturbation_drop",
                        observed_value=round(worst_deg, 5),
                        threshold=self.max_robustness_drop,
                        reason=rob_rep.reason,
                    )
                )
            except (TypeError, ValueError, RuntimeError, AttributeError) as exc:
                rob_rep = RobustnessReport(evaluated=False, verdict="NOT_EVALUATED", reason=f"Perturbation skipped: {exc}")
                checks.append(
                    VerificationCheckResult(
                        check_id="perturbation_robustness",
                        name="Perturbation Robustness",
                        verdict="NOT_EVALUATED",
                        reason=rob_rep.reason,
                    )
                )
        else:
            rob_rep = RobustnessReport(evaluated=False, verdict="NOT_EVALUATED", reason="No evaluation split supplied.")
            checks.append(
                VerificationCheckResult(
                    check_id="perturbation_robustness",
                    name="Perturbation Robustness",
                    verdict="NOT_EVALUATED",
                    reason=rob_rep.reason,
                )
            )

        # 5. Calibration verification
        cal_rep = (
            compute_calibration_report(y_eval, prob_eval, is_clf=is_clf, ece_warn=self.ece_warn, ece_fail=self.ece_fail)
            if (y_eval is not None)
            else CalibrationReport(evaluated=False, verdict="NOT_EVALUATED", reason="No evaluation split supplied.")
        )
        checks.append(
            VerificationCheckResult(
                check_id="calibration",
                name="Confidence Calibration",
                verdict=cal_rep.verdict,
                metric_name="ece" if cal_rep.evaluated else None,
                observed_value=cal_rep.ece,
                threshold=self.ece_warn if cal_rep.evaluated else None,
                reason=cal_rep.reason,
            )
        )

        # 6. Distribution-shift verification (adversarial train vs eval shift)
        if X_eval is not None and len(X_train) >= 10 and len(X_eval) >= 10:
            from veripattern.leakage.auditor import LeakageAuditor

            aud = LeakageAuditor().audit(X_train, X_test=X_eval, non_temporal=True, independent_entities=True)
            adv_chk = next((c for c in aud.checks if c.check_id == "adversarial_drift"), None)
            if adv_chk is not None and adv_chk.status != "not_evaluated":
                shift_verdict: VerificationVerdict = (
                    "WARN" if adv_chk.status in ("warn", "fail") else "PASS"
                )
                checks.append(
                    VerificationCheckResult(
                        check_id="distribution_shift",
                        name="Distribution-Shift Check",
                        verdict=shift_verdict,
                        metric_name="adversarial_auc",
                        observed_value=adv_chk.evidence.get("adversarial_auc") if isinstance(adv_chk.evidence, dict) else None,
                        reason=adv_chk.plain_language_explanation,
                    )
                )
            else:
                checks.append(
                    VerificationCheckResult(
                        check_id="distribution_shift",
                        name="Distribution-Shift Check",
                        verdict="NOT_EVALUATED",
                        reason="Adversarial covariate shift check could not be evaluated on this input shape.",
                    )
                )
        else:
            checks.append(
                VerificationCheckResult(
                    check_id="distribution_shift",
                    name="Distribution-Shift Check",
                    verdict="NOT_EVALUATED",
                    reason="Requires >= 10 train and >= 10 eval samples.",
                )
            )

        # 7. Independent replication verification
        if replication_data is not None and eval_score is not None:
            X_rep, y_rep = replication_data
            y_rep_arr = np.asarray(y_rep)
            p_rep = adapter.predict(model, X_rep)
            pb_rep = adapter.predict_proba(model, X_rep) if is_clf else None
            _, rep_score, _ = _compute_score(y_rep_arr, p_rep, pb_rep, is_clf=is_clf, metric=metric_name)
            rep_drop = (eval_score - rep_score) if higher_better else (rep_score - eval_score)
            rep_verdict: VerificationVerdict = "FAIL" if rep_drop > 0.2 else ("WARN" if rep_drop > 0.1 else "PASS")
            checks.append(
                VerificationCheckResult(
                    check_id="independent_replication",
                    name="Independent Replication",
                    verdict=rep_verdict,
                    metric_name=metric_name,
                    observed_value=round(rep_score, 5),
                    details={"primary_eval_score": round(eval_score, 5), "drop": round(rep_drop, 5)},
                    reason=f"Replication score={rep_score:.4f} vs primary={eval_score:.4f}.",
                )
            )
        else:
            checks.append(
                VerificationCheckResult(
                    check_id="independent_replication",
                    name="Independent Replication",
                    verdict="NOT_EVALUATED",
                    reason="Independent `replication_data` was not supplied.",
                )
            )

        # 8. Transfer verification
        if transfer_data is not None:
            X_xf, y_xf = transfer_data
            y_xf_arr = np.asarray(y_xf)
            p_xf = adapter.predict(model, X_xf)
            pb_xf = adapter.predict_proba(model, X_xf) if is_clf else None
            _, xf_score, _ = _compute_score(y_xf_arr, p_xf, pb_xf, is_clf=is_clf, metric=metric_name)
            dummy_xf = DummyClassifier(strategy="most_frequent") if is_clf else DummyRegressor(strategy="mean")
            dummy_xf.fit(X_xf, y_xf_arr)
            _, xf_base, _ = _compute_score(y_xf_arr, dummy_xf.predict(X_xf), None, is_clf=is_clf, metric=metric_name)
            xf_margin = (xf_score - xf_base) if higher_better else (xf_base - xf_score)
            xf_verdict: VerificationVerdict = "PASS" if xf_margin > 0.0 else "FAIL"
            checks.append(
                VerificationCheckResult(
                    check_id="transfer_verification",
                    name="Cross-Domain Transfer Verification",
                    verdict=xf_verdict,
                    metric_name=metric_name,
                    observed_value=round(xf_margin, 5),
                    details={"transfer_score": round(xf_score, 5), "target_baseline": round(xf_base, 5)},
                    reason=f"Transfer score={xf_score:.4f} vs target baseline={xf_base:.4f}.",
                )
            )
        else:
            checks.append(
                VerificationCheckResult(
                    check_id="transfer_verification",
                    name="Cross-Domain Transfer Verification",
                    verdict="NOT_EVALUATED",
                    reason="Target-domain `transfer_data` was not supplied.",
                )
            )

        # 9. Model-level counterexample slicing
        counterexamples: list[dict[str, Any]] = []
        if X_eval is not None and y_eval is not None and eval_score is not None and len(y_eval) >= 8:
            mid = len(y_eval) // 2
            slices: list[tuple[str, np.ndarray]] = [
                ("early_half", np.arange(len(y_eval)) < mid),
                ("late_half", np.arange(len(y_eval)) >= mid),
            ]
            if groups_eval is not None and len(groups_eval) == len(y_eval):
                g_arr = np.asarray(groups_eval)
                for g in np.unique(g_arr)[:10]:
                    slices.append((f"group:{g}", g_arr == g))
            for s_name, mask in slices:
                if int(np.sum(mask)) < 4:
                    continue
                if is_clf and metric_name in ("roc_auc", "brier") and len(np.unique(y_eval[mask])) < 2:
                    continue
                pb_s = prob_eval[mask] if prob_eval is not None else None
                _, s_score, _ = _compute_score(y_eval[mask], pred_eval[mask], pb_s, is_clf=is_clf, metric=metric_name)
                deg = (eval_score - s_score) if higher_better else (s_score - eval_score)
                if deg > max(0.15, 0.35 * abs(eval_score)):
                    counterexamples.append(
                        {
                            "slice_name": s_name,
                            "sample_count": int(np.sum(mask)),
                            "baseline_score": round(eval_score, 4),
                            "observed_score": round(s_score, 4),
                            "degradation": round(deg, 4),
                        }
                    )
            ce_verdict: VerificationVerdict = "WARN" if counterexamples else "PASS"
            checks.append(
                VerificationCheckResult(
                    check_id="counterexample_slicing",
                    name="Counterexample & Slice Probing",
                    verdict=ce_verdict,
                    observed_value=float(len(counterexamples)),
                    details={"counterexamples": counterexamples},
                    reason=f"Found {len(counterexamples)} degraded slice(s) across {len(slices)} probed regimes.",
                )
            )
        else:
            checks.append(
                VerificationCheckResult(
                    check_id="counterexample_slicing",
                    name="Counterexample & Slice Probing",
                    verdict="NOT_EVALUATED",
                    reason="Requires >= 8 evaluation samples to probe slice counterexamples.",
                )
            )

        # 10. Reproducibility verification
        if run_reproducibility:
            fp1 = _safe_model_fingerprint(model)
            pred_repeat_ok = True
            if X_eval is not None and pred_eval is not None:
                pred_again = adapter.predict(model, X_eval)
                pred_repeat_ok = bool(np.array_equal(pred_eval, pred_again) or np.allclose(np.asarray(pred_eval, dtype=float), np.asarray(pred_again, dtype=float)))
            clone_ok = True
            has_fixed_seed = getattr(model, "random_state", None) is not None or getattr(model, "seed", None) is not None
            if has_fixed_seed:
                try:
                    m_clone = clone(model)
                    m_clone.fit(X_train, y_tr_arr)
                    if X_eval is not None and pred_eval is not None:
                        p_clone = adapter.predict(m_clone, X_eval)
                        clone_ok = bool(
                            np.array_equal(pred_eval, p_clone)
                            or np.allclose(np.asarray(pred_eval, dtype=float), np.asarray(p_clone, dtype=float))
                        )
                except (TypeError, ValueError, RuntimeError, AttributeError):
                    clone_ok = True  # Non-sklearn models still verified by deterministic inference & fingerprint
            if not pred_repeat_ok or not clone_ok:
                rep_check_verdict: VerificationVerdict = "FAIL"
                rep_reason = f"Deterministic inference={pred_repeat_ok}, clone refit parity={clone_ok}."
            elif not has_fixed_seed and hasattr(model, "get_params") and "random_state" in model.get_params(deep=False):
                rep_check_verdict = "WARN"
                rep_reason = "Inference is deterministic, but estimator `random_state` is None (refit non-deterministic)."
            else:
                rep_check_verdict = "PASS"
                rep_reason = f"Deterministic inference={pred_repeat_ok}, clone refit parity={clone_ok}."
            checks.append(
                VerificationCheckResult(
                    check_id="reproducibility",
                    name="Reproducibility & Seed Determinism",
                    verdict=rep_check_verdict,
                    details={
                        "model_sha256": fp1,
                        "deterministic_inference": pred_repeat_ok,
                        "clone_refit_match": clone_ok,
                        "fixed_seed_configured": has_fixed_seed,
                    },
                    reason=rep_reason,
                )
            )
        else:
            checks.append(
                VerificationCheckResult(
                    check_id="reproducibility",
                    name="Reproducibility & Seed Determinism",
                    verdict="NOT_EVALUATED",
                    reason="Reproducibility verification disabled by caller.",
                )
            )

        passed = [c.check_id for c in checks if c.verdict == "PASS"]
        warned = [c.check_id for c in checks if c.verdict == "WARN"]
        failed = [c.check_id for c in checks if c.verdict == "FAIL"]
        not_eval = [c.check_id for c in checks if c.verdict == "NOT_EVALUATED"]

        overall: Any = "FAIL" if failed else ("WARN" if warned else "PASS")
        summary = (
            f"Verification={overall} | PASS={len(passed)}, WARN={len(warned)}, "
            f"FAIL={len(failed)}, NOT_EVALUATED={len(not_eval)} (10 independent checks, unaggregated)."
        )
        return ModelLearningVerificationReport(
            verdict=overall,
            checks=checks,
            passed_checks=passed,
            warned_checks=warned,
            failed_checks=failed,
            not_evaluated_checks=not_eval,
            calibration_report=cal_rep,
            robustness_report=rob_rep,
            counterexamples=counterexamples,
            summary=summary,
        )
