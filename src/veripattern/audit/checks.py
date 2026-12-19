"""Opt-in point-in-time contracts and bounded interaction screening."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from itertools import combinations
from typing import Any

import numpy as np
import pandas as pd
from pandas.api.types import is_numeric_dtype
from pydantic import BaseModel, ConfigDict, Field
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import StratifiedKFold, StratifiedShuffleSplit
from sklearn.tree import DecisionTreeClassifier

from veripattern.leakage.auditor import LeakageCheckResult, _infer_target_kind


class AuditFold(BaseModel):
    """Actual fold row positions in the original input, not a proposed splitter."""

    model_config = ConfigDict(strict=True, extra="forbid")
    name: str
    train: list[int]
    validation: list[int]


class FoldContract(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid")
    folds: list[AuditFold]
    feature_available_at: dict[str, str] = Field(default_factory=dict)
    label_end_column: str | None = None
    allow_known_entities: bool = False


def audit_fold_boundaries(
    data: pd.DataFrame,
    folds: Sequence[AuditFold],
    *,
    prediction_time: str | None,
    feature_available_at: Mapping[str, str],
    label_end_column: str | None,
    entity_column: str | None,
    allow_known_entities: bool = False,
    target_column: str | None = None,
) -> LeakageCheckResult:
    if not folds or len({f.name for f in folds}) != len(folds) or any(not f.name.strip() for f in folds):
        raise ValueError("Provide at least one fold; fold names must be distinct and non-empty.")
    if prediction_time is None and (feature_available_at or label_end_column or allow_known_entities):
        raise ValueError("Temporal contracts and repeated known entities require a named prediction timestamp.")
    if target_column is not None and target_column in {
        prediction_time, label_end_column, entity_column, *feature_available_at, *feature_available_at.values()
    }:
        raise ValueError("The target column cannot be a fold feature or fold metadata.")
    details = []
    counts: dict[str, int] = {}
    missing: list[str] = []
    for fold in folds:
        if any(not part or len(set(part)) != len(part) or min(part) < 0 or max(part) >= len(data)
               for part in (fold.train, fold.validation)):
            raise ValueError(f"Fold {fold.name!r} contains empty, duplicate, or out-of-range row positions.")
        train, val = data.iloc[fold.train], data.iloc[fold.validation]
        issues = {"shared_rows": len(set(fold.train) & set(fold.validation))}
        unavailable: list[str] = []
        diagnoses = []
        if entity_column is not None:
            if entity_column not in data or train[entity_column].isna().any() or val[entity_column].isna().any():
                unavailable.append(entity_column)
            elif not allow_known_entities:
                issues["shared_entities"] = len(set(train[entity_column]) & set(val[entity_column]))
        if prediction_time is not None:
            point = check_point_in_time(
                {"train": train, "holdout": val}, prediction_time=prediction_time,
                feature_available_at=feature_available_at, label_end_column=label_end_column, entity_column=None,
            )
            unavailable.extend(point.missing_inputs)
            issues.update(point.evidence["violation_counts"])
            diagnoses = point.evidence["diagnoses"]
            if prediction_time in data:
                train_times = pd.to_datetime(train[prediction_time], errors="coerce", utc=True)
                val_times = pd.to_datetime(val[prediction_time], errors="coerce", utc=True)
                issues["training_rows_at_or_after_validation"] = int((train_times >= val_times.min()).sum())
        counts.update({f"{fold.name}:{key}": value for key, value in issues.items()})
        missing.extend(f"{fold.name}:{value}" for value in unavailable)
        details.append({"fold": fold.name, "train_rows": len(train), "validation_rows": len(val),
                        "violations": issues, "missing_inputs": unavailable, "diagnoses": diagnoses})
    failing = sum(any(f["violations"].values()) for f in details)
    explanation = f"{failing}/{len(folds)} folds violated the declared split contract."
    if missing:
        explanation += " Some declared inputs could not be verified."
    return LeakageCheckResult(
        check_id="fold_boundary_contract", name="Declared fold boundaries", severity="high",
        status="fail" if failing else "not_evaluated" if missing else "pass",
        missing_inputs=sorted(set(missing)), evidence={"folds": details, "violation_counts": counts},
        plain_language_explanation=explanation,
        remediation="Keep unseen entities disjoint. For forecasts, train before validation, purge overlapping labels, and remove or rebuild late features.",
    )


def check_point_in_time(
    splits: Mapping[str, pd.DataFrame],
    *,
    prediction_time: str,
    feature_available_at: Mapping[str, str],
    label_end_column: str | None,
    entity_column: str | None,
) -> LeakageCheckResult:
    if set(feature_available_at) & (set(feature_available_at.values()) | {prediction_time, label_end_column, entity_column}):
        raise ValueError("Availability, prediction, label end, and entity columns must not be audited as features.")
    missing: list[str] = []
    counts: dict[str, int] = {}
    diagnoses: list[dict[str, Any]] = []
    metadata = {prediction_time, *feature_available_at.values()}
    if entity_column is not None:
        metadata.add(entity_column)
    if label_end_column is not None:
        metadata.add(label_end_column)
    if "holdout" in splits:
        first_holdout = pd.to_datetime(splits["holdout"].get(prediction_time, pd.Series(dtype=str)), errors="coerce", utc=True).min()
    else:
        first_holdout = pd.NaT

    for split, frame in splits.items():
        absent = (metadata | set(feature_available_at)) - set(frame.columns)
        if absent:
            missing.extend(f"{split}.{name}" for name in sorted(absent))
        if prediction_time not in frame or frame.empty:
            missing.append(f"{split}.prediction_times")
            continue
        prediction = pd.to_datetime(frame[prediction_time], errors="coerce", utc=True)
        if prediction.isna().any():
            missing.append(f"{split}.{prediction_time}:invalid")
        if entity_column is not None and entity_column in frame and frame[entity_column].isna().any():
            missing.append(f"{split}.{entity_column}:missing_values")
        for feature, column in feature_available_at.items():
            if column not in frame or feature not in frame:
                continue
            available = pd.to_datetime(frame[column], errors="coerce", utc=True)
            present = frame[feature].notna()
            late = int((present & (available > prediction)).sum())
            counts[f"{split}.{feature}.after_prediction"] = late
            if late:
                evaluated = int((present & available.notna() & prediction.notna()).sum())
                diagnoses.append({
                    "split": split, "feature": feature, "late_rows": late, "evaluated_rows": evaluated,
                    "late_fraction": late / evaluated, "certainty": "declared_contract_violation",
                    "remediation": f"Rebuild {feature!r} using {column!r} as the availability time, or exclude the feature.",
                })
            if (present & available.isna()).any() or not present.any():
                missing.append(f"{split}.{column}:availability_unverified")
        if label_end_column is not None and label_end_column in frame:
            ends = pd.to_datetime(frame[label_end_column], errors="coerce", utc=True)
            counts[f"{split}.label_end_before_prediction"] = int((ends < prediction).sum())
            if ends.isna().any():
                missing.append(f"{split}.{label_end_column}:invalid")
            if split == "train" and pd.notna(first_holdout):
                counts["train.label_overlaps_holdout"] = int((ends >= first_holdout).sum())

    violations = sum(counts.values())
    return LeakageCheckResult(
        check_id="point_in_time_contract",
        name="Point-in-time feature availability",
        status="fail" if violations else "not_evaluated" if missing else "pass",
        severity="high",
        missing_inputs=sorted(set(missing)),
        evidence={"violation_counts": counts, "diagnoses": diagnoses, "features": sorted(feature_available_at), "splits": list(splits)},
        plain_language_explanation=(
            f"{violations} declared feature-availability or label-window violations." if violations else
            "Some declared point-in-time inputs could not be verified." if missing else
            "Supplied feature availability and label windows satisfy the declared point-in-time contract."
        ),
        remediation="Use the actual availability time after ingestion and processing, and rebuild joins as of prediction time.",
    )


def screen_interactions(
    features: pd.DataFrame,
    y: Any,
    columns: Sequence[str],
    *,
    iid_declared: bool,
    seed: int,
) -> LeakageCheckResult:
    if not 2 <= len(columns) <= 8 or len(set(columns)) != len(columns):
        raise ValueError("Interaction screening requires two to eight distinct feature columns.")
    invalid = [c for c in columns if c not in features or not is_numeric_dtype(features[c])]
    if invalid:
        raise ValueError(f"Interaction columns must be numeric features: {', '.join(invalid)}.")
    result = LeakageCheckResult(
        check_id="interaction_proxy",
        name="Pairwise proxy screening",
        status="not_evaluated",
        severity="medium",
        is_heuristic=True,
        plain_language_explanation="Screening requires declared IID data and a binary target with at least 20 examples per class.",
        remediation="Confirm suspicious features are available at prediction time; a high score does not establish leakage.",
    )
    if not iid_declared or y is None or pd.isna(y).any():
        return result
    _, is_binary, target = _infer_target_kind(np.asarray(y))
    if not is_binary or not np.isfinite(target).all():
        return result
    _, counts = np.unique(target, return_counts=True)
    if len(counts) != 2 or min(counts) < 20:
        return result
    matrix = features[list(columns)].to_numpy(dtype=float, na_value=np.nan)
    if not np.isfinite(matrix).all():
        return result.model_copy(update={"plain_language_explanation": "Screening requires finite numeric values in the selected features."})
    if len(target) > 4000:
        sampler = StratifiedShuffleSplit(n_splits=1, train_size=4000, random_state=seed)
        sample, _ = next(sampler.split(matrix, target))
        matrix, target = matrix[sample], target[sample]
        if np.unique(target, return_counts=True)[1].min() < 5:
            return result.model_copy(update={"plain_language_explanation": "The stratified screening sample has fewer than five examples in a class."})
    folds = list(StratifiedKFold(n_splits=4, shuffle=True, random_state=seed).split(matrix, target))

    def score(indexes: tuple[int, ...]) -> float:
        sub = matrix[:, indexes]
        return float(np.mean([
            balanced_accuracy_score(
                target[val], DecisionTreeClassifier(max_depth=3, random_state=seed).fit(sub[train], target[train]).predict(sub[val])
            )
            for train, val in folds
        ]))

    singles = [score((i,)) for i in range(len(columns))]
    evaluated = [(score((i, j)), i, j) for i, j in combinations(range(len(columns)), 2)]
    flagged = [
        {"features": [columns[i], columns[j]], "balanced_accuracy": round(value, 4), "gain": round(value - max(singles[i], singles[j]), 4)}
        for value, i, j in evaluated if value >= 0.95 and value - max(singles[i], singles[j]) >= 0.15
    ]
    return result.model_copy(update={
        "status": "warn" if flagged else "pass",
        "evidence": {"pairs_evaluated": len(evaluated), "flagged_pairs": flagged, "cv_folds": len(folds), "rows_evaluated": len(target)},
        "plain_language_explanation": (
            f"{len(flagged)} pair(s) predict the target substantially better than either individual feature."
            if flagged else "No selected pair exceeded the screening thresholds."
        ),
    })
