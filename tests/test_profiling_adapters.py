"""F04 profiling and F06 cross-adapter consistency."""

from __future__ import annotations

import json
import math
import statistics

import pytest

import veripattern as vp
from veripattern.core.exceptions import ConfigurationError
from veripattern.profiling import ProfileConfig, mask, profile
from veripattern.quality import Table, register_adapter, validate

RECORDS = [
    {"id": f"CUS-{i:06d}", "age": 20 + i % 50, "email": "a@example.com" if i % 2 else " B@Example.com", "country": ["US", "us", "IN", "IN"][i % 4]}
    for i in range(120)
]


# --- masks ---------------------------------------------------------------------------------------------------------------
def test_mask_never_exposes_raw_letters_or_digits():
    assert mask("AB-1234") == "A{2}-9{4}"
    assert mask("Hello World 42!") == "Aa{4}_Aa{4}_9{2}!"
    assert "secret" not in mask("secret-99")
    assert mask("ab-" * 30).endswith("…")


# --- profile content ------------------------------------------------------------------------------------------------------
def test_dataset_and_column_statistics_are_exact():
    p = profile(RECORDS, mode="standard")
    assert (p.n_rows, p.n_columns) == (120, 4)
    age = p.columns["age"]
    assert age.dtype == "integer" and age.stats["min"] == 20 and age.stats["max"] == 69
    ages = [r["age"] for r in RECORDS]
    assert age.stats["median"] == pytest.approx(statistics.median(ages)) and age.stats["mean"] == pytest.approx(statistics.fmean(ages))
    assert age.stats["std"] == pytest.approx(statistics.stdev(ages))
    assert age.stats["quantiles"]["0.5"] == pytest.approx(statistics.median(ages))
    assert p.columns["id"].unique == 120 and p.columns["id"].cardinality == 1.0
    assert p.columns["id"].top_formats[0]["mask"] == "A{3}-9{6}"
    assert p.dataset["duplicate_rows"] == 0 and p.dataset["missing_cells"] == 0
    assert p.dataset["dtype_distribution"] == {"string": 3, "integer": 1}


def test_issue_detection_catches_the_planted_problems():
    rows = [{"a": " x ", "b": 1, "c": None, "d": "Red", "e": 1.0} for _ in range(10)]
    rows += [{"a": "y", "b": 1, "c": None, "d": "red", "e": float("inf")}, {"a": "y", "b": 1, "c": None, "d": "RED", "e": 2.0}]
    p = profile(rows)
    codes = {(i.code, i.column) for i in p.issues}
    assert ("ALL_MISSING", "c") in codes
    assert ("CONSTANT_COLUMN", "b") in codes
    assert ("WHITESPACE", "a") in codes
    assert ("INCONSISTENT_CASE", "d") in codes
    assert ("INFINITE_VALUES", "e") in codes
    assert ("DUPLICATE_ROWS", None) in codes
    assert p.dataset["duplicate_rows"] == 9


def test_missing_empty_and_mixed_types():
    p = profile({"v": ["a", "", None, float("nan"), "b", 3, 4.5]})
    col = p.columns["v"]
    assert (col.missing, col.empty, col.dtype) == (2, 1, "mixed")
    assert any(i.code == "MIXED_TYPES" for i in p.issues)
    assert p.dataset["empty_records"] == 3


def test_outliers_are_labelled_heuristic():
    data = [{"x": float(v)} for v in list(range(100)) + [10_000]]
    p = profile(data)
    stats = p.columns["x"].stats
    assert stats["potential_outliers"] == 1 and "heuristic" in stats["outlier_rule"]


def test_text_numbers_and_dates_get_typed_stats():
    p = profile({"n": ["1", "2", "3", "4"], "d": ["2024-01-05", "2023-12-31", "2024-02-01", "2024-02-02"], "z": ["007", "008", "009", "010"]})
    assert p.columns["n"].dtype == "integer" and p.columns["n"].stats["max"] == 4
    assert p.columns["d"].dtype == "date" and p.columns["d"].stats["range"] == {"min": "2023-12-31", "max": "2024-02-02"}
    assert p.columns["z"].dtype == "string" and p.columns["z"].stats.get("leading_zeros")


def test_detailed_mode_finds_relationships():
    rows = [{"a": i, "b": i, "c": i * 2.0 + 1, "zip": "9" + str(i % 3), "city": "x" + str(i % 3), "free": (i * 7919) % 13} for i in range(60)]
    p = profile(rows, mode="detailed")
    assert ["a", "b"] in p.relationships["duplicate_columns"]
    assert any(h["a"] == "a" and h["b"] == "c" and h["r"] > 0.999 for h in p.relationships["high_correlations"])
    fds = {(f["determinant"], f["dependent"]) for f in p.relationships["functional_dependencies"]}
    assert ("zip", "city") in fds and ("city", "zip") in fds
    assert "relationships" not in profile(rows, mode="standard").to_dict() or profile(rows, mode="standard").relationships == {}


def test_quick_mode_skips_expensive_work():
    p = profile(RECORDS, mode="quick")
    assert p.dataset["duplicate_rows"] is None and not p.columns["id"].top_formats
    assert "quantiles" not in p.columns["age"].stats


def test_sampling_marks_the_profile_approximate():
    rows = [{"v": i} for i in range(5000)]
    p = profile(rows, sample=400, seed=1)
    assert p.approximate and p.n_rows == 400 and p.sampled_from == 5000 and "APPROXIMATE" in p.format()
    assert profile(rows, sample=400, seed=1).to_json() == p.to_json()
    assert not profile(rows).approximate


def test_empty_and_degenerate_inputs():
    p = profile([])
    assert any(i.code == "EMPTY_DATASET" for i in p.issues) and p.score["status"] == "critical"
    assert p.score["score"] <= ProfileConfig().critical_score_cap
    one = profile([{"a": 1}])
    assert not any(i.code == "CONSTANT_COLUMN" for i in one.issues)  # a single row is not "constant"
    pd = pytest.importorskip("pandas")
    dup = pd.DataFrame([[1, 2]], columns=["a", "a"])
    assert profile(dup).score["status"] == "critical"


# --- score -----------------------------------------------------------------------------------------------------------------
def test_score_formula_components_and_weights():
    p = profile(RECORDS)
    comps, weights = p.score["components"], p.score["weights"]
    expected = sum(weights[k] * comps[k] for k in comps) / sum(weights.values())
    assert p.score["raw_score"] == pytest.approx(expected)
    heavy = profile(RECORDS, weights={"completeness": 1.0, "uniqueness": 0.0, "consistency": 0.0, "type_purity": 0.0})
    assert heavy.score["score"] == pytest.approx(heavy.score["components"]["completeness"])
    for bad in ({"nope": 1.0}, {"completeness": -1.0}, {}, {"completeness": 0.0}):
        with pytest.raises(ConfigurationError):
            ProfileConfig(weights=bad)
    with pytest.raises(ConfigurationError):
        profile(RECORDS, mode="turbo")


def test_a_high_score_cannot_hide_a_critical_issue():
    import pandas as pd

    frame = pd.DataFrame([[1, 2]] * 500, columns=["a", "a"])
    p = profile(frame)
    assert p.score["raw_score"] > 0.6 > p.score["score"] and p.score["status"] == "critical"


# --- reports -----------------------------------------------------------------------------------------------------------------
def test_json_report_is_strict_and_redacts_values_by_default():
    rows = [{"name": "Alice-Secret", "x": float("inf")}, {"name": "Bob-Secret", "x": 1.0}]
    p = profile(rows)
    text = p.to_json()
    json.loads(text, parse_constant=lambda c: pytest.fail(c))
    assert "Secret" not in text and "top_values" not in text
    assert "Alice-Secret" in p.to_json(include_values=True)
    assert "Secret" not in p.to_html() and "Secret" not in p.to_markdown() and "Secret" not in p.format()


def test_html_escapes_column_names_and_values(tmp_path):
    p = profile([{"<img src=x onerror=alert(1)>": "<script>1</script>"}] * 3)
    page = p.to_html(include_values=True)
    assert "<img" not in page and "<script>1" not in page
    out = tmp_path / "p.html"
    p.to_html(str(out))
    assert out.read_text(encoding="utf-8").startswith("<!DOCTYPE html>")
    assert "Content-Security-Policy" in page
    assert p._repr_html_().startswith("<!DOCTYPE")


def test_markdown_and_file_inputs(tmp_path):
    csv_path = tmp_path / "d.csv"
    csv_path.write_text("a,b\n1,x\n2,\n3,z\n", encoding="utf-8")
    p = profile(csv_path)
    assert p.source == "d.csv" and p.columns["b"].missing == 1
    md = p.to_markdown(str(tmp_path / "p.md"))
    assert "| a | integer |" in md and (tmp_path / "p.md").exists()
    with pytest.raises(FileNotFoundError):
        profile("missing.csv")
    with pytest.raises(ConfigurationError):
        profile(RECORDS, columns=["nope"])


# --- adapters --------------------------------------------------------------------------------------------------------------
def _frames():
    out = {"records": RECORDS}
    pd = pytest.importorskip("pandas")
    out["pandas"] = pd.DataFrame(RECORDS)
    try:
        import pyarrow as pa

        out["pyarrow"] = pa.Table.from_pylist(RECORDS)
    except ImportError:
        pass
    try:
        import polars as pl

        out["polars"] = pl.DataFrame(RECORDS)
    except ImportError:
        pass
    return out


RULES = {"id": {"pattern": r"CUS-[0-9]{6}"}, "age": {"type": "int", "min": 25, "max": 60}, "email": {"semantic_type": "email"}, "country": {"allowed": ["US", "IN"]}}


def test_validation_is_identical_across_adapters():
    results = {name: validate(data, rules=RULES) for name, data in _frames().items()}
    assert len(results) >= 2  # records and pandas always; PyArrow and Polars only when installed (not core dependencies)
    baseline = results["records"]
    assert not baseline.valid
    for name, res in results.items():
        assert res.summary == baseline.summary, name
        assert [(i.code, i.column, i.row) for i in res.issues] == [(i.code, i.column, i.row) for i in baseline.issues], name


def test_profile_and_discovery_are_identical_across_adapters():
    frames = _frames()
    base_profile = profile(frames["records"]).to_dict()
    base_disc = vp.discover(frames["records"]).to_dict()
    for name, data in frames.items():
        got = profile(data).to_dict()
        assert got["columns"].keys() == base_profile["columns"].keys(), name
        for col in got["columns"]:
            for key in ("dtype", "missing", "unique", "top_formats"):
                assert got["columns"][col][key] == base_profile["columns"][col][key], (name, col, key)
        assert vp.discover(data).to_dict() == base_disc, name


def test_missing_markers_are_consistent_across_adapters():
    pd = pytest.importorskip("pandas")
    data = {"v": [1.5, None, float("nan"), 2.5]}
    pandas_res = validate(pd.DataFrame(data), rules={"v": {"nullable": False}})
    plain = validate(data, rules={"v": {"nullable": False}})
    assert pandas_res.summary["issues_by_code"] == plain.summary["issues_by_code"] == {"MISSING_VALUE": 2}


def test_pandas_nullable_dtypes_and_nested_values():
    pd = pytest.importorskip("pandas")
    frame = pd.DataFrame({"n": pd.array([1, None, 3], dtype="Int64"), "s": pd.array(["a", None, "c"], dtype="string"), "t": pd.to_datetime(["2024-01-01", None, "2024-01-03"])})
    result = validate(frame, rules={"n": {"nullable": False}, "s": {"nullable": False}, "t": {"nullable": False}})
    assert result.summary["issues_by_code"] == {"MISSING_VALUE": 3}
    assert profile(frame).columns["t"].dtype == "datetime"


def test_columns_are_materialised_lazily():
    loads = []

    def counting_loader(name):
        def load():
            loads.append(name)
            return [1, 2, 3]

        return load

    table = Table(["a", "b", "c"], [counting_loader(n) for n in "abc"], 3)
    validate(table, rules={"b": {"min": 0}})
    assert loads == ["b"]


def test_custom_adapter_registration():
    class Cursor:
        rows = [(1, "x"), (2, "y")]

    register_adapter("test_cursor", lambda d: isinstance(d, Cursor), lambda d: Table.from_columns({"n": [r[0] for r in d.rows], "s": [r[1] for r in d.rows]}))
    assert validate(Cursor(), rules={"n": {"min": 2}}).summary["invalid_records"] == 1
    with pytest.raises(ValueError, match="already registered"):
        register_adapter("test_cursor", lambda d: False, lambda d: None)


def test_file_formats_roundtrip(tmp_path):
    pa = pytest.importorskip("pyarrow")
    import pyarrow.parquet as pq

    pq.write_table(pa.Table.from_pylist(RECORDS), tmp_path / "d.parquet")
    (tmp_path / "d.jsonl").write_text("\n".join(json.dumps(r) for r in RECORDS), encoding="utf-8")
    (tmp_path / "d.json").write_text(json.dumps(RECORDS), encoding="utf-8")
    from veripattern.quality import validate_file

    summaries = [validate_file(tmp_path / f"d.{ext}", RULES).summary for ext in ("parquet", "jsonl", "json")]
    assert summaries[0] == summaries[1] == summaries[2] == validate(RECORDS, rules=RULES).summary
    assert math.isfinite(profile(tmp_path / "d.parquet").score["score"])
