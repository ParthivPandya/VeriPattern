"""Per-feature, per-day and rolling-window drift, plus drift in outcome rates (win rate and mean P&L)."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from pydantic import BaseModel, Field
from scipy import stats

from veripattern.validation.engine import benjamini_hochberg_adjust

MIN_SAMPLES = 5


class FeatureDrift(BaseModel):
    feature: str
    test: str
    statistic: float
    p_value: float
    adjusted_p: float
    drifted: bool


class FeatureDriftReport(BaseModel):
    n_reference: int
    n_current: int
    features: list[FeatureDrift] = Field(default_factory=list)
    drifted_features: list[str] = Field(default_factory=list)
    skipped: list[str] = Field(default_factory=list)


class OutcomeDriftReport(BaseModel):
    n_reference: int
    n_current: int
    win_rate_reference: float
    win_rate_current: float
    win_rate_p: float | None
    mean_reference: float
    mean_current: float
    mean_p: float | None
    win_rate_drifted: bool
    mean_drifted: bool
    drifted: bool


class WindowDrift(BaseModel):
    label: str
    n_rows: int
    feature_drift: FeatureDriftReport
    outcome_drift: OutcomeDriftReport | None = None
    drifted: bool


class SegmentedDriftReport(BaseModel):
    mode: str
    reference_rows: int
    windows: list[WindowDrift] = Field(default_factory=list)
    drifted_windows: list[str] = Field(default_factory=list)
    note: str = ("Each window is tested against one fixed reference with Benjamini-Hochberg control across "
                 "features inside the window only. Many windows means many tests; treat isolated flags as leads.")


def feature_drift(reference: pd.DataFrame, current: pd.DataFrame, *, alpha: float = 0.01) -> FeatureDriftReport:
    """Test each shared column: KS for numeric, chi-square for categorical, with BH control across columns."""
    rows: list[tuple[str, str, float, float]] = []
    skipped: list[str] = []
    for col in [c for c in reference.columns if c in current.columns]:
        ref, cur = reference[col].dropna(), current[col].dropna()
        if len(ref) < MIN_SAMPLES or len(cur) < MIN_SAMPLES:
            skipped.append(str(col))
            continue
        if pd.api.types.is_numeric_dtype(ref) and pd.api.types.is_numeric_dtype(cur) and not pd.api.types.is_bool_dtype(ref):
            res = stats.ks_2samp(ref.to_numpy(float), cur.to_numpy(float))
            rows.append((str(col), "ks", float(res.statistic), float(res.pvalue)))
        else:
            table = pd.crosstab(pd.concat([ref, cur], ignore_index=True).astype(str),
                                np.r_[np.zeros(len(ref)), np.ones(len(cur))])
            if table.shape[0] < 2:
                rows.append((str(col), "chi2", 0.0, 1.0))
                continue
            chi2, p, _, _ = stats.chi2_contingency(table)
            rows.append((str(col), "chi2", float(chi2), float(p)))
    adjusted = benjamini_hochberg_adjust([r[3] for r in rows]) if rows else []
    feats = [FeatureDrift(feature=n, test=t, statistic=round(s, 4), p_value=round(p, 6), adjusted_p=round(float(a), 6),
                          drifted=bool(a < alpha)) for (n, t, s, p), a in zip(rows, adjusted, strict=True)]
    return FeatureDriftReport(n_reference=len(reference), n_current=len(current), features=feats,
                              drifted_features=[f.feature for f in feats if f.drifted], skipped=skipped)


def outcome_rate_drift(reference: Any, current: Any, *, alpha: float = 0.01) -> OutcomeDriftReport:
    """Compare win rate (two-proportion z-test on outcome > 0) and mean outcome (Welch t-test)."""
    ref, cur = np.asarray(reference, float), np.asarray(current, float)
    ref, cur = ref[~np.isnan(ref)], cur[~np.isnan(cur)]
    if len(ref) < MIN_SAMPLES or len(cur) < MIN_SAMPLES:
        raise ValueError(f"Need at least {MIN_SAMPLES} outcomes in both periods.")
    w1, w2 = float((ref > 0).mean()), float((cur > 0).mean())
    pooled = ((ref > 0).sum() + (cur > 0).sum()) / (len(ref) + len(cur))
    se = np.sqrt(pooled * (1 - pooled) * (1 / len(ref) + 1 / len(cur)))
    win_p = None if se == 0 else float(2 * stats.norm.sf(abs(w2 - w1) / se))
    mean_p = None if ref.std() == 0 and cur.std() == 0 else float(stats.ttest_ind(ref, cur, equal_var=False).pvalue)
    win_d, mean_d = win_p is not None and win_p < alpha, mean_p is not None and mean_p < alpha
    return OutcomeDriftReport(n_reference=len(ref), n_current=len(cur), win_rate_reference=round(w1, 4),
                              win_rate_current=round(w2, 4), win_rate_p=None if win_p is None else round(win_p, 6),
                              mean_reference=round(float(ref.mean()), 6), mean_current=round(float(cur.mean()), 6),
                              mean_p=None if mean_p is None else round(mean_p, 6), win_rate_drifted=win_d,
                              mean_drifted=mean_d, drifted=win_d or mean_d)


def _window(label: str, ref: pd.DataFrame, cur: pd.DataFrame, ref_out: np.ndarray | None, cur_out: np.ndarray | None,
            alpha: float) -> WindowDrift:
    fd = feature_drift(ref, cur, alpha=alpha)
    od = None
    if ref_out is not None and cur_out is not None and len(cur_out) >= MIN_SAMPLES:
        od = outcome_rate_drift(ref_out, cur_out, alpha=alpha)
    return WindowDrift(label=label, n_rows=len(cur), feature_drift=fd, outcome_drift=od,
                       drifted=bool(fd.drifted_features) or bool(od and od.drifted))


def drift_by_day(data: pd.DataFrame, day: Any, outcome: Any = None, *, reference_days: int = 20,
                 alpha: float = 0.01) -> SegmentedDriftReport:
    """Use the first ``reference_days`` distinct days as the reference, then test every later day against it."""
    day_arr = pd.Series(np.asarray(day)).reset_index(drop=True)
    if len(day_arr) != len(data):
        raise ValueError("data and day must have the same length.")
    order = sorted(day_arr.unique())
    if len(order) <= reference_days:
        raise ValueError(f"Need more than reference_days={reference_days} distinct days; found {len(order)}.")
    frame = data.reset_index(drop=True)
    out = None if outcome is None else np.asarray(outcome, float)
    ref_mask = day_arr.isin(order[:reference_days]).to_numpy()
    windows = [_window(str(d), frame[ref_mask], frame[(day_arr == d).to_numpy()], None if out is None else out[ref_mask],
                       None if out is None else out[(day_arr == d).to_numpy()], alpha) for d in order[reference_days:]]
    return SegmentedDriftReport(mode="by_day", reference_rows=int(ref_mask.sum()), windows=windows,
                                drifted_windows=[w.label for w in windows if w.drifted])


def rolling_drift(data: pd.DataFrame, outcome: Any = None, *, window: int = 200, step: int | None = None,
                  alpha: float = 0.01) -> SegmentedDriftReport:
    """Use the first ``window`` rows as the reference, then test each later window of ``window`` rows."""
    step = step or window
    if window < MIN_SAMPLES or step < 1:
        raise ValueError("window must be at least 5 and step at least 1.")
    if len(data) < 2 * window:
        raise ValueError("Need at least two windows of data.")
    frame = data.reset_index(drop=True)
    out = None if outcome is None else np.asarray(outcome, float)
    if out is not None and len(out) != len(frame):
        raise ValueError("data and outcome must have the same length.")
    windows = []
    for start in range(window, len(frame) - window + 1, step):
        sl = slice(start, start + window)
        windows.append(_window(f"rows {start}-{start + window - 1}", frame.iloc[:window], frame.iloc[sl],
                               None if out is None else out[:window], None if out is None else out[sl], alpha))
    return SegmentedDriftReport(mode="rolling", reference_rows=window, windows=windows,
                                drifted_windows=[w.label for w in windows if w.drifted])
