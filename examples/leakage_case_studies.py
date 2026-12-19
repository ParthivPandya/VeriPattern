"""Reproduce misleading tabular and forecasting scores, then verify the fixes."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import make_column_transformer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.model_selection import GroupKFold, StratifiedKFold, TimeSeriesSplit, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder

from veripattern.audit import audit
from veripattern.audit.checks import AuditFold, FoldContract
from veripattern.audit.comparison import compare_findings


def _manifest(pairs):
    return [AuditFold(name=f"fold-{i}", train=tr.tolist(), validation=va.tolist()) for i, (tr, va) in enumerate(pairs, 1)]


def _changes(before, after):
    return [{"check": change.check_id, "change": change.change}
            for change in compare_findings(before.leakage_report.checks, after.leakage_report.checks)]


def run(seed: int = 42) -> dict:
    rng = np.random.default_rng(seed)
    entity = np.repeat(np.arange(100), 8)
    labels = rng.integers(0, 2, 100)[entity]
    tab = pd.DataFrame({"customer": entity, "signal": rng.normal(size=len(entity)) + 0.6 * labels, "label": labels})
    X = tab[["customer", "signal"]]
    model = make_pipeline(make_column_transformer((OneHotEncoder(handle_unknown="ignore"), ["customer"]),
                                                   remainder="passthrough"), LogisticRegression())
    row_folds = list(StratifiedKFold(5, shuffle=True, random_state=seed).split(X, labels))
    group_folds = list(GroupKFold(5).split(X, labels, entity))
    before_groups = audit(tab, target="label", groups="customer", non_temporal=True,
                          fold_contract=FoldContract(folds=_manifest(row_folds)))
    after_groups = audit(tab, target="label", groups="customer", non_temporal=True,
                         fold_contract=FoldContract(folds=_manifest(group_folds)))

    raw = rng.standard_normal(301)
    dates = pd.date_range("2025-01-01", periods=301)
    future = 0.35 * raw[:-1] + raw[1:]
    frame = pd.DataFrame({"predict_at": dates[:-1], "label_end": dates[1:], "arrived": dates[1:],
                          "last_reading": raw[:-1], "sensor_reading": raw[1:], "demand": future})
    naive_folds = list(TimeSeriesSplit(5).split(frame))
    fixed_folds = [(tr[:-1], va) for tr, va in naive_folds]
    before_time = audit(
        frame, target="demand", timestamp="predict_at", independent_entities=True,
        fold_contract=FoldContract(folds=_manifest(naive_folds), feature_available_at={"sensor_reading": "arrived"},
                                   label_end_column="label_end"),
    )
    corrected = frame.drop(columns="last_reading").assign(sensor_reading=raw[:-1], arrived=dates[:-1])
    after_time = audit(
        corrected, target="demand", timestamp="predict_at", independent_entities=True,
        fold_contract=FoldContract(folds=_manifest(fixed_folds), feature_available_at={"sensor_reading": "arrived"},
                                   label_end_column="label_end"),
    )
    return {
        "seed": seed,
        "grouped_tabular": {
            "metric": "accuracy",
            "before": float(cross_val_score(model, X, labels, cv=row_folds).mean()),
            "after": float(cross_val_score(model, X, labels, cv=group_folds).mean()),
            "finding_changes": _changes(before_groups, after_groups),
            "folds_before": next(c.evidence for c in before_groups.leakage_report.checks if c.check_id == "fold_boundary_contract"),
        },
        "forecasting": {
            "metric": "R2",
            "before": float(cross_val_score(Ridge(), frame[["last_reading", "sensor_reading"]], future, cv=naive_folds).mean()),
            "after": float(cross_val_score(Ridge(), corrected[["sensor_reading"]], future, cv=fixed_folds).mean()),
            "finding_changes": _changes(before_time, after_time),
            "folds_before": next(c.evidence for c in before_time.leakage_report.checks if c.check_id == "fold_boundary_contract"),
        },
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    text = json.dumps(run(args.seed), indent=2)
    if args.output is not None:
        args.output.write_text(text, encoding="utf-8")
    else:
        print(text)
