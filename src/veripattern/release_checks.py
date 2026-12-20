"""Local dataset readiness and paired holdout release checks."""

from __future__ import annotations

from math import isfinite
from typing import Literal

import numpy as np
import pandas as pd
from pandas.api.types import is_bool_dtype, is_complex_dtype, is_numeric_dtype
from pydantic import BaseModel

Metric = Literal["accuracy", "mae"]
Verdict = Literal["PASS", "BLOCK", "INSUFFICIENT_EVIDENCE"]


class DatasetFinding(BaseModel):
    column: str
    check: Literal["missing_column", "added_column", "dtype_changed", "missingness_increased"]
    blocking: bool
    before: str | float | None = None
    after: str | float | None = None


class DatasetReadinessReport(BaseModel):
    verdict: Verdict
    baseline_rows: int
    current_rows: int
    max_missing_increase: float
    findings: list[DatasetFinding]
    missing_evidence: list[str]


def _validate_columns(frame: pd.DataFrame) -> None:
    if not frame.columns.is_unique or any(not isinstance(col, str) or not col for col in frame.columns):
        raise ValueError("Tables must have unique, non-empty string column names.")


def compare_dataset_snapshots(
    baseline: pd.DataFrame, current: pd.DataFrame, *, max_missing_increase: float = 0.05,
) -> DatasetReadinessReport:
    """Block removed columns, dtype changes and missingness above the allowed increase."""
    if not isfinite(max_missing_increase) or not 0 <= max_missing_increase <= 1:
        raise ValueError("max_missing_increase must be between 0 and 1.")
    for frame in (baseline, current):
        _validate_columns(frame)
    findings = []
    missing_evidence = [name for name, frame in (("baseline", baseline), ("current", current)) if frame.empty]
    for column in baseline.columns:
        before, after = baseline[column], current.get(column)
        if after is None:
            findings.append(DatasetFinding(column=column, check="missing_column", blocking=True))
            continue
        if before.dtype != after.dtype:
            findings.append(DatasetFinding(column=column, check="dtype_changed", blocking=True,
                                           before=str(before.dtype), after=str(after.dtype)))
        if not missing_evidence:
            old_missing, new_missing = float(before.isna().mean()), float(after.isna().mean())
            if new_missing > old_missing + max_missing_increase:
                findings.append(DatasetFinding(column=column, check="missingness_increased", blocking=True,
                                               before=old_missing, after=new_missing))
    for column in current.columns:
        if column not in baseline:
            findings.append(DatasetFinding(column=column, check="added_column", blocking=False))
    verdict: Verdict = "BLOCK" if any(f.blocking for f in findings) else "INSUFFICIENT_EVIDENCE" if missing_evidence else "PASS"
    return DatasetReadinessReport(verdict=verdict, baseline_rows=len(baseline), current_rows=len(current),
                                  max_missing_increase=max_missing_increase, findings=findings, missing_evidence=missing_evidence)


class HoldoutScore(BaseModel):
    segment_column: str | None = None
    segment: str | None = None
    rows: int
    baseline_score: float | None = None
    candidate_score: float | None = None
    improvement: float | None = None
    verdict: Verdict


class ModelComparisonReport(BaseModel):
    verdict: Verdict
    metric: Metric
    min_rows: int
    max_regression: float
    overall: HoldoutScore
    segments: list[HoldoutScore]


def compare_holdout_predictions(
    holdout: pd.DataFrame,
    *,
    target: str,
    baseline: str,
    candidate: str,
    metric: Metric,
    segment_by: str | None = None,
    min_rows: int = 20,
    max_regression: float = 0.0,
) -> ModelComparisonReport:
    """Compare two models on identical labeled rows; positive improvement is always better."""
    _validate_columns(holdout)
    if not isfinite(max_regression) or max_regression < 0 or min_rows < 1:
        raise ValueError("max_regression must be finite and non-negative, and min_rows must be positive.")
    if metric not in ("accuracy", "mae"):
        raise ValueError("metric must be accuracy or mae.")
    columns = [target, baseline, candidate] + ([] if segment_by is None else [segment_by])
    if len(set(columns)) != len(columns):
        raise ValueError("Target, predictions and segment must refer to distinct columns.")
    absent = [col for col in columns if col not in holdout]
    if absent:
        raise ValueError(f"Missing column(s): {', '.join(absent)}.")
    if holdout[columns].isna().any().any():
        raise ValueError("Target, predictions and segment values must not be missing.")

    def losses(column: str) -> np.ndarray:
        actual, predicted = holdout[target], holdout[column]
        if metric == "accuracy":
            for series in (actual, predicted):
                if is_numeric_dtype(series.dtype) and not np.isfinite(series.to_numpy(dtype=complex)).all():
                    raise ValueError("Numeric classification labels must be finite.")
            return (actual.to_numpy() != predicted.to_numpy()).astype(float)
        for series in (actual, predicted):
            if not is_numeric_dtype(series.dtype) or is_bool_dtype(series.dtype) or is_complex_dtype(series.dtype):
                raise ValueError("MAE requires finite real numeric targets and predictions.")
        with np.errstate(over="ignore", invalid="ignore"):
            result = np.abs(actual.to_numpy(dtype=float) - predicted.to_numpy(dtype=float))
        if not np.isfinite(result).all():
            raise ValueError("MAE requires finite numeric errors.")
        return result

    old_loss, new_loss = losses(baseline), losses(candidate)

    def score(positions: np.ndarray, name: str | None = None) -> HoldoutScore:
        rows = len(positions)
        if rows < min_rows:
            return HoldoutScore(segment_column=segment_by if name is not None else None, segment=name,
                                rows=rows, verdict="INSUFFICIENT_EVIDENCE")
        if metric == "accuracy":
            old_errors, new_errors = int(old_loss[positions].sum()), int(new_loss[positions].sum())
            old, new = old_errors / rows, new_errors / rows
            improvement = (old_errors - new_errors) / rows
        else:
            old, new = (_mean_error(errors[positions]) for errors in (old_loss, new_loss))
            improvement = old - new
        return HoldoutScore(segment_column=segment_by if name is not None else None, segment=name, rows=rows,
                            baseline_score=1 - old if metric == "accuracy" else old,
                            candidate_score=1 - new if metric == "accuracy" else new,
                            improvement=improvement, verdict="BLOCK" if improvement < -max_regression else "PASS")

    overall = score(np.arange(len(holdout)))
    segments = [] if segment_by is None else [
        score(positions, repr(value)) for value, positions in holdout.groupby(segment_by, sort=False, observed=True).indices.items()
    ]
    verdicts = {result.verdict for result in [overall, *segments]}
    verdict: Verdict = "BLOCK" if "BLOCK" in verdicts else "INSUFFICIENT_EVIDENCE" if "INSUFFICIENT_EVIDENCE" in verdicts else "PASS"
    return ModelComparisonReport(verdict=verdict, metric=metric, min_rows=min_rows, max_regression=max_regression,
                                 overall=overall, segments=segments)


def _mean_error(errors: np.ndarray) -> float:
    scale = float(errors.max())
    return float((errors / scale).mean() * scale) if scale else 0.0
