"""Automatic data understanding: column roles, target candidates, task inference, and questions that need a human."""

from __future__ import annotations

import re
from typing import Literal

import numpy as np
import pandas as pd
from pandas.api.types import is_bool_dtype, is_datetime64_any_dtype, is_numeric_dtype
from pydantic import BaseModel

Kind = Literal["numeric", "categorical", "boolean", "datetime", "text", "id_like", "constant", "mostly_missing"]
USED_KINDS = {"numeric", "categorical", "boolean"}
TARGET_HINTS = ("target", "label", "y", "class", "outcome", "churn", "fraud", "default", "response")
ENTITY_HINT = re.compile(r"(^|_)(id|user|customer|patient|account|device|store|entity|subject|session)(_|$)", re.IGNORECASE)


class ColumnProfile(BaseModel):
    name: str
    kind: Kind
    missing_fraction: float
    n_unique: int
    used_as_feature: bool


class DatasetProfile(BaseModel):
    rows: int
    columns: list[ColumnProfile]
    duplicate_rows: int
    target: str | None
    task: Literal["classification", "regression"] | None
    class_counts: dict[str, int] | None
    minority_fraction: float | None
    target_candidates: list[str]
    warnings: list[str]
    questions: list[str]


def _looks_like_dates(series: pd.Series) -> bool:
    sample = series.dropna().astype(str).head(50)
    if sample.empty or sample.str.fullmatch(r"-?\d+(\.\d+)?").any():
        return False
    return bool(pd.to_datetime(sample, errors="coerce", format="mixed").notna().all())


def _kind(series: pd.Series) -> Kind:
    rows = len(series)
    if series.isna().mean() > 0.95:
        return "mostly_missing"
    unique = series.nunique(dropna=True)
    if unique <= 1:
        return "constant"
    if is_datetime64_any_dtype(series):
        return "datetime"
    if is_bool_dtype(series):
        return "boolean"
    if is_numeric_dtype(series):
        integers = pd.api.types.is_integer_dtype(series)
        return "id_like" if integers and unique == rows and rows >= 20 and series.is_monotonic_increasing else "numeric"
    if _looks_like_dates(series):
        return "datetime"
    if unique == series.notna().sum() and rows >= 20:
        return "id_like"
    if series.dropna().astype(str).str.len().mean() > 40 and unique / max(rows, 1) > 0.5:
        return "text"
    return "categorical"


def infer_task(target: pd.Series) -> Literal["classification", "regression"]:
    if not is_numeric_dtype(target) or is_bool_dtype(target):
        return "classification"
    unique = target.nunique(dropna=True)
    integer_valued = bool(np.all(np.mod(target.dropna().to_numpy(dtype=float), 1) == 0))
    return "classification" if unique <= 2 or (integer_valued and unique <= 10) else "regression"


def profile_dataset(frame: pd.DataFrame, target: str | None = None, *, groups: str | None = None,
                    time: str | None = None) -> DatasetProfile:
    """Describe a table and list the decisions the data cannot settle on its own."""
    if not frame.columns.is_unique or any(not isinstance(c, str) for c in frame.columns):
        raise ValueError("Tables must have unique string column names.")
    for name, label in ((target, "target"), (groups, "group"), (time, "time")):
        if name is not None and name not in frame.columns:
            raise ValueError(f"The {label} column {name!r} is not in the table.")
    columns = []
    for name in frame.columns:
        kind = _kind(frame[name])
        used = kind in USED_KINDS and name not in (target, groups, time)
        columns.append(ColumnProfile(name=name, kind=kind, missing_fraction=round(float(frame[name].isna().mean()), 4),
                                     n_unique=int(frame[name].nunique(dropna=True)), used_as_feature=used))
    warnings: list[str] = []
    questions: list[str] = []
    if len(frame) < 100:
        warnings.append("Fewer than 100 rows: any model score will be very uncertain.")
    duplicates = int(frame.duplicated().sum())
    if duplicates:
        warnings.append(f"{duplicates} fully duplicated rows; duplicates across splits inflate scores.")
    candidates: list[str] = []
    task = counts = minority = None
    if target is None:
        candidates = [c for c in frame.columns if c.lower() in TARGET_HINTS]
        questions.append("Which column is the target?" + (f" Likely: {candidates}." if candidates else ""))
    else:
        series = frame[target].dropna()
        if series.empty:
            raise ValueError("The target column has no values.")
        task = infer_task(series)
        if task == "classification":
            vc = series.value_counts()
            counts = {str(k): int(v) for k, v in vc.items()}
            minority = round(float(vc.min() / vc.sum()), 4)
            if is_numeric_dtype(series) and series.nunique() > 2:
                warnings.append(f"Integer target with {series.nunique()} values treated as classification; override with task='regression'.")
            if minority < 0.1:
                warnings.append(f"Imbalanced target (minority {minority:.1%}); accuracy alone would be misleading.")
    by_name = {c.name: c for c in columns}
    for col in columns:
        if col.kind == "datetime" and time is None and col.name != target:
            questions.append(f"Column {col.name!r} looks like a date. If rows are time-ordered pass time={col.name!r}; "
                             "otherwise confirm that a random split is acceptable.")
        if (groups is None and col.name != target and ENTITY_HINT.search(col.name)
                and col.kind in ("categorical", "numeric", "id_like") and 1 < col.n_unique < len(frame) * 0.8):
            questions.append(f"Column {col.name!r} repeats across rows. If rows share an entity pass groups={col.name!r}; "
                             "otherwise confirm that a random split is acceptable.")
    for name, label in ((groups, "group"), (time, "time")):
        if name is not None and by_name[name].missing_fraction > 0:
            warnings.append(f"The {label} column {name!r} has missing values.")
    for col in columns:
        if col.kind in ("id_like", "constant", "text", "mostly_missing") and col.name not in (target, groups, time):
            warnings.append(f"Column {col.name!r} is not used as a feature ({col.kind}).")
        if col.kind == "datetime" and col.name not in (target, groups, time):
            warnings.append(f"Column {col.name!r} is a date and is not used as a feature.")
    return DatasetProfile(rows=len(frame), columns=columns, duplicate_rows=duplicates, target=target, task=task,
                          class_counts=counts, minority_fraction=minority, target_candidates=candidates,
                          warnings=warnings, questions=questions)
