"""Post-selection checks on an untouched holdout: robustness, calibration and uncertainty.

These are observed estimates on one holdout sample, not guarantees.
"""
from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np
import pandas as pd

CONFORMAL_ALPHA = 0.1
MIN_CONFORMAL_ROWS = 40


def _numeric_columns(frame: pd.DataFrame) -> list[str]:
    return [c for c in frame.columns if pd.to_numeric(frame[c], errors="coerce").notna().mean() > 0.9]


def robustness_check(model: Any, X: pd.DataFrame, y: np.ndarray, metric: Callable[[Any, Any], float],
                     *, higher_is_better: bool, seed: int, tolerance: float = 0.1) -> dict[str, Any]:
    """Score the model on perturbed copies of the holdout and report relative degradation."""
    rng = np.random.default_rng(seed)
    clean = float(metric(y, model.predict(X)))
    scenarios: dict[str, pd.DataFrame] = {}

    missing = X.copy().astype(object)
    mask = rng.random(missing.shape) < 0.1
    scenarios["10pct_values_missing"] = missing.mask(mask)

    numeric = _numeric_columns(X)
    if numeric:
        noisy = X.copy().astype(object)
        for col in numeric:
            values = pd.to_numeric(X[col], errors="coerce")
            scale = float(values.std(skipna=True) or 0.0)
            noisy[col] = values + rng.normal(0.0, 0.1 * scale, size=len(values))
        scenarios["numeric_noise_0.1_std"] = noisy

    results: dict[str, Any] = {}
    worst = 0.0
    for name, perturbed in scenarios.items():
        score = float(metric(y, model.predict(perturbed)))
        loss = (clean - score) if higher_is_better else (score - clean)
        relative = loss / abs(clean) if clean else float(loss)
        worst = max(worst, relative)
        results[name] = {"score": round(score, 4), "relative_degradation": round(relative, 4)}
    return {"clean_score": round(clean, 4), "scenarios": results, "worst_relative_degradation": round(worst, 4),
            "tolerance": tolerance, "passed": worst <= tolerance}


def expected_calibration_error(y_true: np.ndarray, prob: np.ndarray, bins: int = 10) -> float:
    edges = np.linspace(0.0, 1.0, bins + 1)
    idx = np.clip(np.digitize(prob, edges[1:-1]), 0, bins - 1)
    total = 0.0
    for b in range(bins):
        sel = idx == b
        if sel.any():
            total += sel.mean() * abs(float(y_true[sel].mean()) - float(prob[sel].mean()))
    return float(total)


def calibration_check(model: Any, X: pd.DataFrame, y: np.ndarray, *, threshold: float = 0.1) -> dict[str, Any] | None:
    """Binary-classification calibration (expected calibration error); None when not applicable."""
    classes = getattr(model, "classes_", None)
    if classes is None or len(classes) != 2 or not hasattr(model, "predict_proba"):
        return None
    prob = model.predict_proba(X)[:, 1]
    ece = expected_calibration_error((np.asarray(y) == classes[1]).astype(float), prob)
    return {"expected_calibration_error": round(ece, 4), "threshold": threshold, "passed": ece <= threshold,
            "bins": 10, "n": len(prob)}


def conformal_interval(model: Any, X: pd.DataFrame, y: np.ndarray, *, alpha: float = CONFORMAL_ALPHA,
                       seed: int = 0) -> dict[str, Any] | None:
    """Split-conformal absolute-residual interval; coverage is verified on rows not used for calibration."""
    if len(y) < MIN_CONFORMAL_ROWS:
        return None
    order = np.random.default_rng(seed).permutation(len(y))
    cal, ver = order[: len(y) // 2], order[len(y) // 2:]
    y_arr = np.asarray(y, dtype=float)
    pred = np.asarray(model.predict(X), dtype=float)
    residuals = np.abs(y_arr[cal] - pred[cal])
    rank = min(1.0, np.ceil((len(cal) + 1) * (1 - alpha)) / len(cal))
    q = float(np.quantile(residuals, rank, method="higher"))
    coverage = float(np.mean(np.abs(y_arr[ver] - pred[ver]) <= q))
    return {"method": "split_conformal_absolute_residual", "target_coverage": 1 - alpha, "half_width": q,
            "observed_coverage_on_verification_half": round(coverage, 4), "n_calibration": len(cal),
            "n_verification": len(ver)}
