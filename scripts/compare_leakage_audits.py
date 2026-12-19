"""Compare equivalent cross-split duplicate checks on a pinned public fixture."""

from __future__ import annotations

import argparse
import json
import os
from importlib.metadata import version
from pathlib import Path
from time import perf_counter

import pandas as pd
from sklearn.datasets import load_wine
from sklearn.model_selection import train_test_split

from veripattern import __version__, audit


def run(include_deepchecks: bool) -> dict:
    if include_deepchecks:
        os.environ["DISABLE_DEEPCHECKS_ANONYMOUS_TELEMETRY"] = "1"
        from deepchecks.tabular import Dataset
        from deepchecks.tabular.checks import TrainTestSamplesMix

    wine = load_wine(as_frame=True)
    train, clean = train_test_split(wine.frame, test_size=0.25, stratify=wine.target, random_state=42)
    results = []
    for name, test, expected in (
        ("public_clean", clean, False),
        ("planted_train_test_duplicates", pd.concat([clean, train.iloc[:30]], ignore_index=True), True),
    ):
        start = perf_counter()
        report = audit(train, target="target", test_data=test, non_temporal=True, independent_entities=True)
        overlap = next(c for c in report.leakage_report.checks if c.check_id == "train_test_overlap")
        results.append({"case": name, "tool": "veripattern", "expected": expected,
                        "outcome": overlap.status, "elapsed_seconds": perf_counter() - start})

        start = perf_counter()
        tr_X, te_X = train.drop(columns="target"), test.drop(columns="target")
        left, right = tr_X.drop_duplicates(), te_X
        duplicates = len(right.merge(left, how="inner"))
        results.append({"case": name, "tool": "sklearn split + pandas assertion", "expected": expected,
                        "outcome": "fail" if duplicates else "pass", "elapsed_seconds": perf_counter() - start})

        if include_deepchecks:
            start = perf_counter()
            check = TrainTestSamplesMix().add_condition_duplicates_ratio_less_or_equal(0)
            assessed = check.run(train_dataset=Dataset(train, label="target"), test_dataset=Dataset(test, label="target"))
            conditions = assessed.conditions_results
            results.append({"case": name, "tool": "deepchecks", "expected": expected,
                            "outcome": ("pass" if assessed.passed_conditions() else "fail") if conditions else "not_evaluated",
                            "elapsed_seconds": perf_counter() - start})
    return {"dataset": "scikit-learn Wine", "seed": 42, "veripattern": __version__,
            "sklearn": version("scikit-learn"), "deepchecks": version("deepchecks") if include_deepchecks else None,
            "scope": "Exact sample overlap only; timings include different amounts of surrounding checks.",
            "results": results}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--deepchecks", action="store_true", help="Run the optional Deepchecks comparison")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    report = json.dumps(run(args.deepchecks), indent=2)
    if args.output is None:
        print(report)
    else:
        args.output.write_text(report, encoding="utf-8")
