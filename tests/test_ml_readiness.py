"""F08 - ML dataset readiness."""

from __future__ import annotations

import datetime as dt
import json
import random

import pytest

import veripattern as vp
from veripattern.core.exceptions import ConfigurationError
from veripattern.ml import MLConfig, check_dataset, compare_splits


def clean_rows(n=400, seed=0):
    rng = random.Random(seed)
    rows = []
    for _ in range(n):
        a, b = rng.gauss(0, 1), rng.gauss(0, 1)
        rows.append({"a": a, "b": b, "c": rng.choice(["x", "y", "z"]), "label": 1 if a + rng.gauss(0, 1) > 0 else 0})
    return rows


def codes(report):
    return {i.code for i in report.issues}


def test_clean_dataset_is_ready_with_no_errors():
    report = vp.ml.check_dataset(clean_rows(), target="label", task="classification")
    assert report.ready and not report.result.errors
    assert report.context["rows"] == 400 and report.context["features"] == 3
    assert "READY" in report.format() and "not proof" in report.format()
    json.loads(report.to_json())


def test_missing_and_single_class_and_rare_and_imbalance():
    rows = clean_rows(300)
    for r in rows[:10]:
        r["label"] = None
    rep = check_dataset(rows, "label")
    miss = rep.by_code("MISSING_TARGET")[0]
    assert miss.evidence["kind"] == "confirmed" and miss.evidence["missing"] == 10 and miss.severity.value == "warning"
    assert check_dataset([{"x": i, "label": 1} for i in range(120)], "label").by_code("SINGLE_CLASS")
    rare = check_dataset([{"x": i % 7, "label": "a" if i < 150 else ("b" if i < 199 else "c")} for i in range(200)] + [{"x": 1, "label": "d"}], "label")
    assert rare.by_code("RARE_CLASSES")[0].evidence["classes"] == {"c": 1, "d": 1}
    imbalanced = check_dataset([{"x": i % 13, "label": 1 if i % 50 == 0 else 0} for i in range(500)], "label")
    imb = imbalanced.by_code("CLASS_IMBALANCE")[0]
    assert imb.evidence["kind"] == "heuristic" and "legitimate" in imb.message and imbalanced.ready  # imbalance is advice, not a failure


def test_constant_duplicate_conflicting_and_nonfinite():
    rows = [{"k": 1, "x": float(i % 5), "label": i % 2} for i in range(200)]
    rows += [{"k": 1, "x": 1.0, "label": 0}] * 3 + [{"k": 1, "x": float("inf"), "label": 1}]
    rep = check_dataset(rows, "label", config=MLConfig(min_rows=10))
    assert rep.by_code("CONSTANT_FEATURE")[0].column == "k"
    assert rep.by_code("DUPLICATE_RECORDS") and rep.by_code("CONFLICTING_LABELS")
    assert rep.by_code("NON_FINITE_VALUES")[0].severity.value == "error" and not rep.ready
    near = check_dataset([{"x": 0 if i else 1, "y": i, "label": i % 2} for i in range(2000)], "label")
    assert near.by_code("NEAR_CONSTANT_FEATURE")[0].evidence["kind"] == "heuristic"


def test_identifier_like_and_high_cardinality_and_inconsistent_categories():
    rows = [{"user_id": f"u{i:05d}", "row_id": i, "city": f"city{i % 60}", "plan": ["Free", "free", " FREE", "pro"][i % 4], "label": i % 2} for i in range(300)]
    rep = check_dataset(rows, "label")
    assert {i.column for i in rep.by_code("IDENTIFIER_LIKE")} == {"user_id", "row_id"}
    assert rep.by_code("HIGH_CARDINALITY")[0].column == "city"
    cat = rep.by_code("INCONSISTENT_CATEGORIES")[0]
    assert cat.column == "plan" and cat.evidence["kind"] == "confirmed"
    assert not any(i.column == "city" for i in rep.by_code("IDENTIFIER_LIKE"))


def test_unsupported_types_correlation_scale_and_outliers():
    rng = random.Random(1)
    rows = [{"x": (v := rng.gauss(0, 1)), "x2": v * 2 + 1e-9, "big": rng.gauss(0, 1) * 1e9 + (1e16 if i == 0 else 0), "nested": [1, 2], "label": i % 2, "spike": 1000.0 if i % 40 == 0 else rng.gauss(0, 1)} for i in range(400)]
    rep = check_dataset(rows, "label")
    assert rep.by_code("UNSUPPORTED_DTYPE")[0].column == "nested"
    corr = rep.by_code("HIGHLY_CORRELATED_FEATURES")[0]
    assert {corr.column, corr.evidence["other"]} == {"x", "x2"} and corr.evidence["kind"] == "heuristic"
    assert rep.by_code("EXTREME_SCALE")[0].column == "big"
    assert rep.by_code("POTENTIAL_OUTLIERS")[0].column == "spike"


def test_leakage_distinguishes_confirmed_copies_from_heuristic_warnings():
    rng = random.Random(2)
    rows = []
    for i in range(400):
        y = rng.choice(["churn", "stay"])
        rows.append({"copy": y, "proxy": "A" if y == "churn" else "B", "noise": rng.random(), "churn_flag_derived": rng.random(), "label_num": 1 if y == "churn" else 0, "label": y})
    rep = check_dataset(rows, "label")
    assert rep.by_code("TARGET_COPY")[0].column == "copy" and rep.by_code("TARGET_COPY")[0].evidence["kind"] == "confirmed" and not rep.ready
    leak = {i.column: i for i in rep.by_code("POSSIBLE_TARGET_LEAKAGE")}
    assert set(leak) == {"proxy", "label_num"} and all(i.evidence["kind"] == "heuristic" and "not prove" in i.message or "can also be" in i.message for i in leak.values())
    assert "noise" not in leak
    reg = [{"a": float(i), "twin": float(i) * 3 + 1, "other": random.Random(i).random(), "y": float(i) * 3 + 1.0001} for i in range(200)]
    assert {i.column for i in check_dataset(reg, "y", task="regression").by_code("POSSIBLE_TARGET_LEAKAGE")} == {"a", "twin"}


def test_regression_specific_checks():
    assert check_dataset([{"x": i, "y": 5.0} for i in range(150)], "y", task="regression").by_code("CONSTANT_TARGET")
    assert check_dataset([{"x": i, "y": "n/a"} for i in range(150)], "y", task="regression").by_code("NON_NUMERIC_TARGET")
    skew = check_dataset([{"x": i, "y": 10.0 ** (i / 20)} for i in range(150)], "y", task="regression")
    assert skew.by_code("SKEWED_TARGET") and skew.ready
    few = check_dataset([{f"f{j}": i * j for j in range(30)} | {"y": float(i)} for i in range(120)], "y", task="regression")
    assert few.by_code("FEW_ROWS_PER_FEATURE")


def test_small_and_empty_datasets():
    small = check_dataset([{"x": i, "label": i % 2} for i in range(20)], "label")
    assert small.by_code("INSUFFICIENT_SAMPLES")[0].evidence["kind"] == "heuristic" and small.ready
    from veripattern.quality import Table

    zero = check_dataset(Table.from_columns({"x": [], "label": []}), "label")
    assert zero.by_code("EMPTY_DATASET") and not zero.ready


def test_time_series_checks():
    start = dt.datetime(2024, 1, 1)
    ok = [{"ts": start + dt.timedelta(hours=i), "v": float(i), "y": i % 2} for i in range(200)]
    assert check_dataset(ok, "y", task="time_series", time_column="ts").ready
    shuffled = list(ok)
    random.Random(0).shuffle(shuffled)
    shuffled += [{"ts": start, "v": 1.0, "y": 0}, {"ts": None, "v": 2.0, "y": 1}]
    rep = check_dataset(shuffled, "y", task="time_series", time_column="ts")
    assert {"UNSORTED_TIME", "DUPLICATE_TIMESTAMPS", "MISSING_TIMESTAMPS"} <= codes(rep) and not rep.ready
    gappy = ok[:100] + ok[190:]
    assert check_dataset(gappy, "y", task="time_series", time_column="ts").by_code("IRREGULAR_INTERVALS")
    assert check_dataset([{"ts": f"2024-01-{1 + i % 28:02d}", "y": 0} for i in range(40)], "y", task="time_series", time_column="ts").by_code("UNSORTED_TIME")
    assert check_dataset([{"ts": "garbage", "y": 0}] * 30, "y", task="time_series", time_column="ts").by_code("UNPARSEABLE_TIMESTAMPS")
    with pytest.raises(ConfigurationError, match="time_column"):
        check_dataset(ok, "y", task="time_series")


def test_unsupervised_needs_no_target():
    rows = [{"a": i % 3, "b": 1} for i in range(150)]
    rep = check_dataset(rows, task="unsupervised")
    assert rep.by_code("CONSTANT_FEATURE")[0].column == "b" and rep.by_code("DUPLICATE_RECORDS")
    assert rep.context["target"] is None


def test_argument_validation_and_array_inputs():
    with pytest.raises(ConfigurationError, match="task must be"):
        check_dataset([{"a": 1}], "a", task="clustering")
    with pytest.raises(ConfigurationError, match="needs a target"):
        check_dataset([{"a": 1}], task="classification")
    with pytest.raises(ConfigurationError, match="not found"):
        check_dataset([{"a": 1}], "zzz")
    np = pytest.importorskip("numpy")
    X = np.random.default_rng(0).normal(size=(200, 3))
    y = (X[:, 0] > 0).astype(int)
    rep = check_dataset(X, y)
    assert rep.context["features"] == 3 and rep.context["target"] == "target"
    assert check_dataset(X, np.array([1.0] * 200), task="regression").by_code("CONSTANT_TARGET")
    pd = pytest.importorskip("pandas")
    assert check_dataset(pd.DataFrame(X, columns=list("abc")), y).ready


def test_nothing_is_modified_or_dropped():
    rows = clean_rows(150)
    rows[0]["label"] = None
    snapshot = json.dumps(rows, default=str)
    check_dataset(rows, "label")
    assert json.dumps(rows, default=str) == snapshot


# --- splits ------------------------------------------------------------------------------------------------------------------
def make_split(seed, n=300, **kw):
    rng = random.Random(seed)
    return [{"id": f"{seed}-{i}", "x": rng.gauss(kw.get("mean", 0), 1), "cat": rng.choice(kw.get("cats", ["a", "b"])), "y": rng.choice(kw.get("labels", [0, 1]))} for i in range(n)]


def test_clean_split_comparison():
    rep = compare_splits(make_split(1), make_split(2), target="y")
    assert rep.ready and not rep.issues, rep.format()


def test_exact_overlap_is_confirmed_and_feature_only_overlap_is_a_warning():
    train = make_split(1)
    test = make_split(2)
    test[:30] = [dict(r) for r in train[:30]]
    for r in test[30:40]:
        r.update(x=train[0]["x"], cat=train[0]["cat"], y=1 - train[0]["y"])
    rep = compare_splits(train, test, target="y", id_columns=["id"])
    assert rep.by_code("TRAIN_TEST_OVERLAP")[0].evidence["rows"] == 30 and rep.by_code("TRAIN_TEST_OVERLAP")[0].evidence["kind"] == "confirmed"
    assert rep.by_code("ENTITY_OVERLAP")[0].evidence["rows"] == 30
    assert rep.by_code("FEATURE_VECTOR_OVERLAP")[0].evidence["rows"] == 10 and not rep.ready


def test_validation_split_overlap_with_test():
    train, val, test = make_split(1), make_split(2), make_split(3)
    test[:5] = [dict(r) for r in val[:5]]
    rep = compare_splits(train, test, target="y", validation=val)
    assert any("validation" in i.message for i in rep.by_code("TRAIN_TEST_OVERLAP"))
    assert rep.context["rows"] == {"train": 300, "test": 300, "validation": 300}


def test_schema_dtype_and_label_shift_checks():
    train = make_split(1)
    test = [{k: v for k, v in r.items() if k != "cat"} | {"extra": 1} | {"x": str(r["x"])} for r in make_split(2)]
    rep = compare_splits(train, test, target="y")
    assert rep.by_code("INCONSISTENT_FEATURE_SET") and rep.by_code("DTYPE_MISMATCH")[0].column == "x" and not rep.ready
    shifted = compare_splits(make_split(1), make_split(2, labels=[0, 1, 2]), target="y")
    assert shifted.by_code("UNSEEN_CLASSES")[0].evidence["classes"] == ["2"] and shifted.by_code("UNSEEN_CLASSES")[0].evidence["kind"] == "confirmed"
    prop = compare_splits([{"y": i % 2} for i in range(300)], [{"y": 1 if i % 10 else 0} for i in range(300)], target="y")
    assert prop.by_code("LABEL_DISTRIBUTION_SHIFT")[0].evidence["kind"] == "heuristic"
    assert compare_splits(make_split(1, labels=[0, 1, 2]), make_split(2), target="y").by_code("CLASSES_ABSENT_FROM_SPLIT")
    missing_target = compare_splits(make_split(1), [{k: v for k, v in r.items() if k != "y"} for r in make_split(2)], target="y")
    assert missing_target.by_code("TARGET_MISSING_IN_SPLIT")


def test_feature_shift_is_flagged_as_heuristic_not_failure():
    rep = compare_splits(make_split(1), make_split(2, mean=3.0, cats=["a", "b", "c"]), target="y")
    shifts = rep.by_code("FEATURE_DISTRIBUTION_SHIFT")
    assert shifts and all(i.evidence["kind"] == "heuristic" for i in shifts) and rep.ready
    regression_shift = compare_splits([{"y": float(i)} for i in range(300)], [{"y": float(i) + 1000} for i in range(300)], target="y", task="regression")
    assert regression_shift.by_code("TARGET_DISTRIBUTION_SHIFT")


def test_chronological_consistency():
    start = dt.datetime(2024, 1, 1)
    train = [{"ts": start + dt.timedelta(days=i), "y": i % 2} for i in range(100)]
    good = [{"ts": start + dt.timedelta(days=100 + i), "y": i % 2} for i in range(50)]
    assert not compare_splits(train, good, target="y", time_column="ts").by_code("CHRONOLOGICAL_INCONSISTENCY")
    bad = good + [{"ts": start + dt.timedelta(days=10), "y": 0}] * 5
    rep = compare_splits(train, bad, target="y", time_column="ts")
    assert rep.by_code("CHRONOLOGICAL_INCONSISTENCY")[0].evidence["rows"] == 5 and not rep.ready


def test_empty_splits_and_no_mutation():
    rep = compare_splits(make_split(1), [], target="y")
    assert rep.by_code("EMPTY_SPLIT") and not rep.ready
    train, test = make_split(1, n=60), make_split(2, n=60)
    snapshot = json.dumps([train, test])
    compare_splits(train, test, target="y")
    assert json.dumps([train, test]) == snapshot


def test_sklearn_pipeline_gate_checks_only_training_data():
    pytest.importorskip("sklearn")
    pd = pytest.importorskip("pandas")
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import Pipeline

    from veripattern.ml.sklearn import DatasetReadinessGate

    frame = pd.DataFrame(clean_rows(300))
    X, y = frame[["a", "b"]], frame["label"]
    pipe = Pipeline([("gate", DatasetReadinessGate()), ("model", LogisticRegression())]).fit(X, y)
    assert pipe.named_steps["gate"].report_.ready
    assert list(pipe.predict(X.head(3))) is not None
    broken = X.assign(copy=y)
    with pytest.raises(ValueError, match="not ML-ready"):
        Pipeline([("gate", DatasetReadinessGate()), ("model", LogisticRegression())]).fit(broken, y)
    lenient = DatasetReadinessGate(raise_on=None).fit(broken, y)
    assert not lenient.report_.ready
    with pytest.raises(ConfigurationError):
        DatasetReadinessGate(raise_on="warning").fit(X, y)
