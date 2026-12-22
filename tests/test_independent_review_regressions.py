"""Regression tests for defects found in the independent review (docs/reviews/INDEPENDENT_REVIEW.md)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

import veripattern as vp
from veripattern.ml import check_dataset
from veripattern.patterns import get_registry
from veripattern.repair import RepairConfig, RepairNotApplicable, suggest_repairs


# F02 ---------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize(
    ("pattern", "value"),
    [
        ("date_iso", "2024-W09-4"),
        ("date_iso", "20240229"),
        ("time_iso", "T13:45"),
        ("time_iso", "24:00"),
        ("datetime_iso8601", "2024-W09-4T12:00"),
        ("datetime_iso8601", "20240501T1230"),
        ("datetime_iso8601", "2024-05-01T12"),
        ("phone_us", "(415 555-2671"),
        ("phone_us", "415) 555-2671"),
    ],
)
def test_iso_and_phone_patterns_reject_lenient_python_parses(pattern: str, value: str) -> None:
    assert not get_registry().get(pattern).matches(value)


@pytest.mark.parametrize(
    ("pattern", "value"),
    [
        ("date_iso", "2024-02-29"),
        ("time_iso", "13:45:10.250"),
        ("time_iso", "13:45+05:30"),
        ("datetime_iso8601", "2024-05-01T12:30:00Z"),
        ("phone_us", "(415) 555-2671"),
        ("phone_us", "+1 415 555 2671"),
    ],
)
def test_iso_and_phone_patterns_still_accept_valid_values(pattern: str, value: str) -> None:
    assert get_registry().get(pattern).matches(value)


# F05 ---------------------------------------------------------------------------------------------------------------
def test_regex_inference_warns_when_placeholders_widen_the_main_format() -> None:
    values = [f"AB-{1000 + i % 9000}" for i in range(990)] + ["N/A"] * 5 + ["???"] * 5
    # the review's mitigation (a warning) still applies when the new default of setting noise aside is switched off ...
    legacy = vp.infer_regex(values, noise_floor=None)
    assert any("minor format" in w for w in legacy.warnings)
    # ... and by default the root cause is fixed: the placeholders no longer widen the dominant format (F-H1)
    res = vp.infer_regex(values)
    assert res.regex == "^AB-[0-9]{4}$" and res.set_aside_count == 10


# F07 ---------------------------------------------------------------------------------------------------------------
def _frame(n: int, seed: int, null_share: float) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    x = rng.normal(0, 1, n)
    x[rng.random(n) < null_share] = np.nan
    return pd.DataFrame({"x": x})


def test_drift_sample_size_for_numeric_tests_is_the_non_missing_count() -> None:
    flagged = 0
    for seed in range(10):
        base = vp.learn(_frame(5000, 100 + seed, 0.98))
        report = base.compare(_frame(5000, 200 + seed, 0.98))
        flagged += any(f.column == "x" and f.severity.rank >= 1 for f in report.findings)
    assert flagged <= 1  # identically distributed data, about 100 usable values per side


def test_drift_does_not_report_pattern_drift_for_integer_to_float_widening() -> None:
    base = vp.learn(pd.DataFrame({"n": [1, 2, 3] * 20}))
    report = base.compare(pd.DataFrame({"n": [1.0, 2.0, 3.0] * 20}))
    assert {f.kind for f in report.findings} <= {"dtype_change"}


def test_drift_category_share_flip_is_not_info_when_significant() -> None:
    base = vp.learn(pd.DataFrame({"c": ["x"] * 600 + ["y"] * 400}))
    report = base.compare(pd.DataFrame({"c": ["x"] * 400 + ["y"] * 600}))
    finding = next(f for f in report.findings if f.kind == "category_distribution")
    assert finding.severity.rank >= 3  # a 20-point share shift on 1,000 rows
    assert finding.evidence["total_variation"] == pytest.approx(0.2)


def test_drift_dtype_change_reports_the_real_share_of_stray_values() -> None:
    base = vp.learn(pd.DataFrame({"zip": [str(10000 + i) for i in range(500)]}))
    current = pd.DataFrame({"zip": [str(10000 + i) for i in range(497)] + ["94105-1234"] * 3})
    finding = next(f for f in base.compare(current).findings if f.kind == "dtype_change")
    assert finding.affected_pct == pytest.approx(0.006)
    assert finding.severity.rank < 4  # three stray values are not a critical type change


# F08 ---------------------------------------------------------------------------------------------------------------
def test_ml_identifier_and_target_name_checks_use_name_tokens() -> None:
    rng = np.random.default_rng(0)
    n = 200
    df = pd.DataFrame({
        "width": np.arange(n) * 3, "grid_size": rng.permutation(n), "salary": rng.normal(size=n),
        "user_id": np.arange(n), "y": rng.integers(0, 2, n),
    })
    report = check_dataset(df, "y")
    identifiers = {i.column for i in report.by_code("IDENTIFIER_LIKE")}
    assert identifiers == {"user_id"}
    assert not report.by_code("TARGET_NAME_OVERLAP")


def test_ml_csv_numeric_columns_are_typed_before_checks(tmp_path) -> None:
    rng = np.random.default_rng(1)
    n = 200
    target = rng.normal(size=n)
    frame = pd.DataFrame({"amount": rng.normal(size=n), "copy_like": target + rng.normal(0, 0.001, n), "zip": ["01234"] * n, "target": target})
    path = tmp_path / "data.csv"
    frame.to_csv(path, index=False)
    report = check_dataset(vp.quality.load_table(path), "target", task="regression")
    assert not [i for i in report.by_code("IDENTIFIER_LIKE") if i.column == "amount"]
    assert [i.column for i in report.by_code("POSSIBLE_TARGET_LEAKAGE")] == ["copy_like"]
    assert any(i.column == "zip" for i in report.by_code("CONSTANT_FEATURE"))  # leading zeros keep ZIP codes as text


# F09 ---------------------------------------------------------------------------------------------------------------
def test_llm_empty_dataset_is_flagged_even_though_nothing_failed() -> None:
    report = vp.llm.validate_dataset([], format="chat")
    assert report.by_code("LLM_EMPTY_DATASET")


# F13 ---------------------------------------------------------------------------------------------------------------
def test_repair_revert_refuses_to_silently_skip_unretained_originals() -> None:
    frame = pd.DataFrame({"a": [" x "] * 300})
    plan = suggest_repairs(frame, config=RepairConfig(max_audit_rows=100))
    repaired = plan.apply(["trim_whitespace"])
    assert any("not retained" in w for w in plan.warnings)
    with pytest.raises(RepairNotApplicable):
        plan.revert(repaired)


# F14 ---------------------------------------------------------------------------------------------------------------
def test_nl_rule_cannot_be_empty_or_missing_means_non_null_not_forbidden_literals() -> None:
    (statement,) = vp.from_text("Email cannot be empty or missing.").statements
    assert statement.rule == {"nullable": False, "min_length": 1}


def test_nl_rule_forbidden_list_still_works() -> None:
    (statement,) = vp.from_text("Status cannot be banned or deleted.").statements
    assert statement.rule == {"forbidden": ["banned", "deleted"]}


# F04 ---------------------------------------------------------------------------------------------------------------
def test_profile_duplicate_rows_with_nan_are_detected_for_every_adapter() -> None:
    data = {"a": [1.0, float("nan"), 1.0, float("nan")], "b": ["x", "y", "x", "y"]}
    from_dict = vp.profile(data)
    from_pandas = vp.profile(pd.DataFrame(data))
    assert from_dict.dataset["duplicate_rows"] == from_pandas.dataset["duplicate_rows"] == 2
