import json

import numpy as np
import pandas as pd
import pytest

from veripattern.release_checks import compare_dataset_snapshots, compare_holdout_predictions


def test_snapshot_comparison_separates_schema_and_missingness_from_additions():
    baseline = pd.DataFrame({"removed": [1, 2], "amount": [1.0, 2.0], "type": [1, 2]})
    current = pd.DataFrame({"extra": [1, 2], "amount": [1.0, None], "type": ["1", "2"]})
    report = compare_dataset_snapshots(baseline, current, max_missing_increase=0.25)
    assert report.verdict == "BLOCK"
    assert [(f.column, f.check, f.blocking) for f in report.findings] == [
        ("removed", "missing_column", True),
        ("amount", "missingness_increased", True),
        ("type", "dtype_changed", True),
        ("extra", "added_column", False),
    ]
    assert (report.findings[1].before, report.findings[1].after) == (0.0, 0.5)
    assert compare_dataset_snapshots(baseline, baseline.iloc[:0]).verdict == "INSUFFICIENT_EVIDENCE"
    permitted = current.assign(removed=[1, 2], type=[1, 2])
    assert compare_dataset_snapshots(baseline, permitted, max_missing_increase=0.5).verdict == "PASS"


def test_model_segment_regression_blocks_despite_better_overall_accuracy():
    table = pd.DataFrame({"y": [1] * 40, "old": [0] * 30 + [1] * 10, "new": [1] * 30 + [0] * 10,
                          "region": ["majority"] * 30 + ["small"] * 10})
    opts = {"target": "y", "baseline": "old", "candidate": "new", "segment_by": "region", "metric": "accuracy"}
    report = compare_holdout_predictions(table, min_rows=10, **opts)
    assert report.overall.improvement == 0.5
    assert report.verdict == "BLOCK" and report.segments[1].improvement == -1.0
    limited = compare_holdout_predictions(table, min_rows=11, **opts)
    assert limited.verdict == "INSUFFICIENT_EVIDENCE"
    assert limited.segments[1].candidate_score is None


def test_mae_release_direction_and_no_silent_row_filtering():
    table = pd.DataFrame({"y": [1, 2], "old": [3, 5], "new": [4, 6]})
    opts = {"target": "y", "baseline": "old", "candidate": "new", "metric": "mae", "min_rows": 2}
    report = compare_holdout_predictions(table, **opts)
    assert report.overall.baseline_score == pytest.approx(2.5)
    assert report.overall.improvement == pytest.approx(-1)
    assert report.verdict == "BLOCK"
    with pytest.raises(ValueError, match="must not be missing"):
        compare_holdout_predictions(table.assign(new=[4, None]), **opts)
    with pytest.raises(ValueError, match="finite numeric errors"):
        compare_holdout_predictions(table.assign(new=[4, np.inf]), **opts)


def test_report_only_writes_a_block_without_hiding_invalid_columns(tmp_path):
    pytest.importorskip("typer")
    from typer.testing import CliRunner

    from veripattern.cli.main import app

    path, out = tmp_path / "holdout.csv", tmp_path / "report.json"
    path.write_text("label,baseline,candidate\n1,1,0\n", encoding="utf-8")
    runner = CliRunner()
    args = ["model-compare", str(path), "--target", "label", "--baseline", "baseline", "--candidate", "candidate",
            "--metric", "accuracy", "--min-rows", "1", "--out", str(out)]
    assert runner.invoke(app, args).exit_code == 1
    assert runner.invoke(app, [*args, "--report-only"]).exit_code == 0
    assert json.loads(out.read_text(encoding="utf-8"))["verdict"] == "BLOCK"
    assert runner.invoke(app, [*args, "--report-only", "--target", "typo"]).exit_code == 2
