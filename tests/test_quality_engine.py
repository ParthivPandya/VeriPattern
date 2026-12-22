"""F01 - universal validation engine."""

from __future__ import annotations

import datetime as dt
import decimal
import json
import math

import pytest

import veripattern as vp
from veripattern.core.exceptions import ConfigurationError, UnsupportedInputError
from veripattern.quality import Severity, is_empty, is_missing, validate, validate_file
from veripattern.quality.jsonable import to_jsonable


# --- scalar validation -------------------------------------------------------------------------------------------
def test_scalar_pattern_match_and_mismatch():
    ok = vp.validate("CUS-000123", pattern=r"^CUS-[0-9]{6}$")
    assert ok.valid and bool(ok) and ok.summary["invalid_records"] == 0
    bad = vp.validate("CUS-12", pattern=r"^CUS-[0-9]{6}$")
    assert not bad.valid
    assert bad.issues[0].code == "PATTERN_MISMATCH"
    assert bad.summary["invalid_records"] == 1 and bad.summary["total_records"] == 1
    assert "pattern" in bad.explanation


def test_pattern_uses_full_match_semantics():
    assert not vp.validate("CUS-000123-extra", pattern=r"CUS-[0-9]{6}").valid
    assert vp.validate("CUS-000123", pattern=r"CUS-[0-9]{6}").valid


def test_semantic_name_resolves_through_registry():
    assert vp.validate("a@example.com", pattern="email").valid
    assert vp.validate("nope", semantic_type="email").issues[0].code == "SEMANTIC_MISMATCH"


def test_misspelled_semantic_name_is_not_silently_a_literal_regex():
    with pytest.raises(ConfigurationError, match="emial|email"):
        vp.validate("x", pattern="emial")


def test_unknown_rule_key_suggests_fix():
    with pytest.raises(ConfigurationError, match="did you mean 'min_length'"):
        vp.validate("abc", min_lenght=2)


def test_no_rules_is_an_error_not_a_pass():
    with pytest.raises(ConfigurationError):
        vp.validate("abc")


@pytest.mark.parametrize("value, kwargs, code", [
    (5, {"min": 10}, "BELOW_MINIMUM"),
    (50, {"max": 10}, "ABOVE_MAXIMUM"),
    (10, {"gt": 10}, "BELOW_MINIMUM"),
    (10, {"lt": 10}, "ABOVE_MAXIMUM"),
    ("ab", {"min_length": 3}, "LENGTH_TOO_SHORT"),
    ("abcd", {"max_length": 3}, "LENGTH_TOO_LONG"),
    ("abcd", {"length": 3}, "LENGTH_MISMATCH"),
    ("x", {"allowed": ["a", "b"]}, "NOT_ALLOWED"),
    ("a", {"forbidden": ["a"]}, "FORBIDDEN_VALUE"),
    ("abc", {"prefix": "x"}, "PREFIX_MISMATCH"),
    ("abc", {"suffix": "x"}, "SUFFIX_MISMATCH"),
    ("ab1", {"charset": "alpha"}, "CHARSET_VIOLATION"),
    ("a-b", {"charset": "[A-Za-z]"}, "CHARSET_VIOLATION"),
    ("b", {"equals": "a"}, "NOT_EQUAL"),
    (3, {"predicate": lambda v: v % 2 == 0}, "PREDICATE_FAILED"),
    ("abc", {"type": "int"}, "TYPE_MISMATCH"),
    (float("inf"), {"max": 100}, "NON_FINITE"),
])
def test_every_rule_reports_its_stable_code(value, kwargs, code):
    result = vp.validate(value, **kwargs)
    assert code in result.summary["issues_by_code"], result.format()


@pytest.mark.parametrize("value, kwargs", [
    (10, {"min": 10, "max": 10}), ("abc", {"min_length": 3, "max_length": 3}), ("a", {"allowed": ["a"]}),
    ("abc", {"prefix": "a", "suffix": "c"}), (2, {"predicate": lambda v: v % 2 == 0}),
    (5, {"gt": 4, "lt": 6}), ("a1", {"charset": "ascii_alnum"}),
])
def test_boundary_values_are_accepted(value, kwargs):
    assert vp.validate(value, **kwargs).valid


def test_predicate_must_return_bool_and_errors_are_reported_not_raised():
    assert vp.validate(1, predicate=lambda v: 1).issues[0].code == "RULE_ERROR"
    assert vp.validate(1, predicate=lambda v: 1 / 0).issues[0].code == "RULE_ERROR"


def test_any_of_and_all_of():
    rule = {"any_of": [{"pattern": r"[0-9]{3}"}, {"allowed": ["n/a"]}]}
    assert vp.validate("123", rules=rule).valid and vp.validate("n/a", rules=rule).valid
    failed = vp.validate("zz", rules=rule)
    assert failed.issues[0].code == "ANY_OF_FAILED"
    both = {"all_of": [{"min_length": 2}, {"prefix": "a"}]}
    assert vp.validate("ab", rules=both).valid
    assert vp.validate("b", rules=both).summary["issues_by_code"] == {"LENGTH_TOO_SHORT": 1, "PREFIX_MISMATCH": 1}


def test_severity_override_makes_result_valid_with_warning():
    result = vp.validate("x", min_length=3, severity="warning")
    assert result.valid and result.warnings == 1 and result.issues[0].severity is Severity.WARNING


# --- missing / empty / non-finite semantics -----------------------------------------------------------------------
@pytest.mark.parametrize("value", [None, float("nan"), decimal.Decimal("NaN")])
def test_missing_values_are_distinct_from_empty_and_zero(value):
    assert is_missing(value)
    assert vp.validate(value, nullable=False).issues[0].code == "MISSING_VALUE"
    assert vp.validate(value, min=1).valid  # nullable by default: missing is not "below the minimum"


def test_falsy_values_are_not_missing():
    for falsy in (0, 0.0, False, "", [], decimal.Decimal(0)):
        assert not is_missing(falsy)
    assert vp.validate(0, nullable=False, min=0).valid
    assert vp.validate(False, nullable=False, type="bool").valid
    assert is_empty("") and is_empty("   ") and not is_empty("a")


def test_empty_string_handling_is_explicit():
    assert vp.validate("", allow_empty=False).issues[0].code == "EMPTY_VALUE"
    assert vp.validate("", pattern=r"[a-z]+").issues[0].code == "PATTERN_MISMATCH"
    assert vp.validate("", nullable=False, min_length=0).valid  # empty is present, not missing


def test_pandas_missing_markers():
    pd = pytest.importorskip("pandas")
    for marker in (pd.NA, pd.NaT):
        assert is_missing(marker)
    frame = pd.DataFrame({"a": [1.0, None, 3.0]})
    result = vp.validate(frame, rules={"a": {"nullable": False}})
    assert result.summary["invalid_records"] == 1 and result.issues[0].row == 1


def test_infinity_is_not_silently_accepted():
    result = vp.validate([1.0, float("inf"), float("-inf")], type="float", min=0)
    assert result.summary["issues_by_code"]["NON_FINITE"] == 2
    assert vp.validate(float("inf"), type="float", finite=False).valid


# --- types, coercion and strictness ---------------------------------------------------------------------------------
def test_strict_mode_does_not_coerce_numeric_text():
    assert vp.validate("42", type="int", min=0).valid  # permissive parses unambiguous integers
    assert vp.validate("42", type="int", strict=True).issues[0].code == "TYPE_MISMATCH"
    assert vp.validate("4_2", type="int").issues[0].code == "TYPE_MISMATCH"  # no Python-literal leniency
    assert vp.validate(True, type="int").issues[0].code == "TYPE_MISMATCH"  # bool is not an int


def test_decimal_and_mixed_types():
    assert vp.validate(decimal.Decimal("1.50"), type="decimal", min=1, max=2).valid
    assert vp.validate(1.5, type="float", min=decimal.Decimal(1)).valid
    result = vp.validate([1, "a", 2.5, None], type="number")
    assert result.summary["issues_by_code"] == {"TYPE_MISMATCH": 1}


def test_dates_and_timezones():
    rule = {"type": "date", "min": "2024-01-01", "max": "2024-12-31"}
    assert vp.validate(dt.date(2024, 6, 1), rules=rule).valid
    assert vp.validate("2024-06-01", rules=rule).valid
    assert vp.validate("2025-01-01", rules=rule).issues[0].code == "ABOVE_MAXIMUM"
    aware = dt.datetime(2024, 1, 1, tzinfo=dt.UTC)
    naive_bound = {"type": "datetime", "min": dt.datetime(2023, 1, 1)}
    assert vp.validate(aware, rules=naive_bound).issues[0].code == "TIMEZONE_MISMATCH"
    assert vp.validate(aware, type="datetime", min=dt.datetime(2023, 1, 1, tzinfo=dt.UTC)).valid


def test_unicode_and_emoji_lengths_count_characters():
    assert vp.validate("héllo🙂", length=6).valid
    assert vp.validate("日本語", pattern=r"[\u3040-\u30ff\u4e00-\u9fff]+").valid


def test_regex_safety_limits():
    with pytest.raises(ConfigurationError, match="catastrophic"):
        vp.validate("aaa", pattern=r"(a+)+$")
    with pytest.raises(ConfigurationError, match="Invalid regex"):
        vp.validate("aaa", pattern="(")
    long_value = "a" * 20_000
    assert vp.validate(long_value, pattern=r"a+").issues[0].code == "PATTERN_MISMATCH"


def test_rule_configuration_errors():
    for bad in ({"min": 5, "max": 1}, {"min_length": -1}, {"type": "wat"}, {"nullable": "yes"}, {"charset": "nope"}):
        with pytest.raises(ConfigurationError):
            vp.validate("x", **bad)


# --- collections ------------------------------------------------------------------------------------------------------
def test_list_validation_reports_row_references_and_counts():
    result = vp.validate(["a1", "b", "c3", None], pattern=r"[a-z][0-9]")
    assert [i.row for i in result.issues] == [1]
    assert result.summary["total_records"] == 4 and result.summary["invalid_records"] == 1


def test_uniqueness_on_a_list():
    result = vp.validate([1, 2, 2, 3, 3, 3], unique=True)
    assert result.summary["issues_by_code"] == {"NOT_UNIQUE": 3}
    assert vp.validate([True, 1], unique=True).valid  # True and 1 are different values


def test_generators_and_tuples_are_supported():
    assert vp.validate((i for i in range(3)), min=0).summary["total_records"] == 3
    assert vp.validate((1, 2), max=2).valid


def test_unsupported_inputs_raise_helpful_errors():
    with pytest.raises(UnsupportedInputError, match="mixes records"):
        vp.validate([{"a": 1}, 3], rules={"a": {"min": 0}})
    with pytest.raises(ConfigurationError, match="per-column"):
        vp.validate([{"a": 1}], min=0)


# --- records, nested JSON, dicts of columns, dataframes ------------------------------------------------------------------
RECORDS = [
    {"id": "CUS-000001", "age": 34, "email": "a@example.com"},
    {"id": "CUS-0002", "age": 17, "email": None},
    {"id": "CUS-000003", "age": 200, "email": "bad"},
]
RULES = {
    "id": {"pattern": r"CUS-[0-9]{6}", "unique": True},
    "age": {"type": "int", "min": 18, "max": 100, "nullable": False},
    "email": {"semantic_type": "email", "nullable": False},
}


def test_dataset_counts_distinguish_records_occurrences_and_rules():
    result = validate(RECORDS, rules=RULES)
    s = result.summary
    assert s["total_records"] == 3
    assert s["invalid_records"] == 2  # rows 1 and 2
    assert s["issue_occurrences"] == 5  # id/age/email on row 1 + age/email on row 2 ... see assertions below
    assert {i.row for i in result.issues} == {1, 2}
    row1 = [i for i in result.issues if i.row == 1]
    assert {i.column for i in row1} == {"id", "age", "email"}
    assert s["failed_rules"] == len({i.rule_id for i in result.issues})
    assert s["valid_records"] == 1


def test_one_row_with_three_failed_rules_is_one_invalid_record():
    result = validate([{"x": "ab"}], rules={"x": {"min_length": 5, "prefix": "z", "charset": "digits"}})
    assert result.summary["invalid_records"] == 1
    assert result.summary["issue_occurrences"] == 3
    assert result.summary["failed_rules"] == 3


def test_missing_and_unexpected_columns():
    result = validate([{"a": 1}], rules={"a": {}, "b": {"min": 0}})
    assert result.issues[0].code == "MISSING_COLUMN" and result.issues[0].row is None
    assert validate([{"a": 1}], rules={"a": {}, "b": {"required": False}}).valid
    strict = validate([{"a": 1, "z": 2}], rules={"a": {}}, strict=True)
    assert strict.issues[0].code == "UNEXPECTED_COLUMN"
    assert validate([{"a": 1, "z": 2}], rules={"a": {}}).valid


def test_dict_of_columns_and_single_record():
    cols = {"age": [20, 10], "name": ["a", "b"]}
    assert validate(cols, rules={"age": {"min": 18}}).summary["invalid_records"] == 1
    assert validate({"age": 10}, rules={"age": {"min": 18}}).summary["total_records"] == 1
    with pytest.raises(UnsupportedInputError, match="equal length"):
        validate({"a": [1, 2], "b": [1]}, rules={"a": {}})


def test_nested_json_paths():
    data = [{"user": {"age": 30, "tags": ["x"]}}, {"user": {"age": 5}}, {"user": None}]
    result = validate(data, rules={"user.age": {"type": "int", "min": 18, "nullable": False}, "user.tags.0": {"required": False, "pattern": "[a-z]"}})
    assert {(i.row, i.code) for i in result.issues} == {(1, "BELOW_MINIMUM"), (2, "MISSING_VALUE")}


def test_duplicate_column_names_are_reported():
    pd = pytest.importorskip("pandas")
    frame = pd.DataFrame([[1, 2]], columns=["a", "a"])
    result = validate(frame, rules={"a": {"min": 0}})
    assert result.issues[0].code == "DUPLICATE_COLUMN"


def test_dataframe_matches_records_results():
    pd = pytest.importorskip("pandas")
    frame = pd.DataFrame(RECORDS)
    a = validate(frame, rules=RULES)
    b = validate(RECORDS, rules=RULES)
    assert a.summary == b.summary
    assert [(i.code, i.column, i.row) for i in a.issues] == [(i.code, i.column, i.row) for i in b.issues]


def test_empty_inputs():
    assert validate([], rules={"a": {"required": False}}).valid
    pd = pytest.importorskip("pandas")
    empty = validate(pd.DataFrame({"a": []}), rules={"a": {"min": 0}})
    assert empty.valid and empty.summary["total_records"] == 0


def test_cross_column_and_conditional_constraints():
    rows = [
        {"start": "2024-01-01", "end": "2024-02-01", "country": "US", "zip": "94105"},
        {"start": "2024-03-01", "end": "2024-02-01", "country": "US", "zip": "ABCDE"},
        {"start": "2024-01-01", "end": None, "country": "IN", "zip": "x"},
    ]
    result = validate(
        rows,
        rules={"zip": {"required": False}},
        constraints=[
            {"type": "compare", "left": "start", "op": "<=", "right": "end", "id": "order"},
            {"type": "when", "if": {"column": "country", "equals": "US"}, "then": {"zip": {"pattern": "postal_code_us"}}, "id": "us_zip"},
        ],
    )
    by_rule = {(i.rule_id.split(".")[0], i.row) for i in result.issues}
    assert by_rule == {("order", 1), ("us_zip", 1)}
    assert result.summary["invalid_records"] == 1


def test_composite_uniqueness_and_at_least_one_and_predicate_constraints():
    rows = [{"a": 1, "b": 1, "c": None}, {"a": 1, "b": 1, "c": 2}, {"a": 2, "b": None, "c": None}]
    result = validate(
        rows, rules={"a": {}},
        constraints=[
            {"type": "unique", "columns": ["a", "b"]},
            {"type": "at_least_one", "columns": ["b", "c"]},
            {"type": "predicate", "columns": ["a", "c"], "fn": lambda r: r["c"] is None or r["c"] > r["a"], "message": "c must exceed a"},
        ],
    )
    codes = result.summary["issues_by_code"]
    assert codes == {"NOT_UNIQUE": 1, "CROSS_FIELD_FAILED": 1}  # row 2 has no b/c; predicate passes for rows 0,1 (2 > 1)


def test_constraint_configuration_errors():
    for bad in ({"type": "nope"}, {"type": "compare", "left": "a", "op": "~", "right": "b"}, {"type": "unique"}, {"type": "when"}):
        with pytest.raises(ConfigurationError):
            validate([{"a": 1}], rules={"a": {}}, constraints=[bad])


# --- sampling, fail-fast, serialisation ----------------------------------------------------------------------------------
def test_sampling_limits_stored_issues_but_not_counts():
    result = validate([{"x": -1}] * 500, rules={"x": {"min": 0}}, sample_limit=5)
    assert len(result.issues) == 5 and result.issues_truncated
    assert result.summary["issue_occurrences"] == 500 and result.summary["invalid_records"] == 500


def test_fail_fast_stops_at_first_error():
    result = validate([{"x": -1}] * 100, rules={"x": {"min": 0}}, fail_fast=True)
    assert result.summary["issue_occurrences"] == 1 and result.stopped_early


def test_values_are_redacted_by_default_for_collections_but_not_scalars():
    secret = "very-secret-value"
    collection = vp.validate([secret], max_length=3)
    assert "value" not in collection.issues[0].actual
    scalar = vp.validate(secret, max_length=3)
    assert scalar.issues[0].actual["value"] == secret
    assert secret not in scalar.to_json()  # export redacts unless asked
    assert secret in scalar.to_json(include_values=True)


def test_json_roundtrip_is_strict_json():
    result = vp.validate([float("inf"), decimal.Decimal("1.5"), dt.date(2024, 1, 1)], type="number", max=1)
    text = result.to_json()
    parsed = json.loads(text, parse_constant=lambda c: pytest.fail("non-strict JSON constant " + c))
    assert parsed["valid"] is False and "issues" in parsed and parsed["summary"]["total_records"] == 3


def test_to_jsonable_handles_numpy_decimal_dates_and_nonfinite():
    np = pytest.importorskip("numpy")
    out = to_jsonable({"a": np.int64(3), "b": np.float32(1.5), "c": decimal.Decimal("2.50"), "d": dt.datetime(2024, 1, 2, 3, 4), "e": math.nan,
                       "f": -math.inf, "g": np.array([1, 2]), "h": {1, 2}, "i": None, "j": np.bool_(True)})
    assert out == {"a": 3, "b": 1.5, "c": "2.50", "d": "2024-01-02T03:04:00", "e": "NaN", "f": "-Infinity", "g": [1, 2], "h": [1, 2], "i": None, "j": True}
    json.dumps(out, allow_nan=False)


def test_html_report_escapes_user_content():
    result = vp.validate(["<script>alert(1)</script>"], pattern=r"[a-z]+", include_values=True)
    html = result.to_html(include_values=True)
    assert "<script>" not in html
    redacted = result.to_html()
    assert "alert" not in redacted


def test_validate_file_csv_chunked_matches_unchunked(tmp_path):
    path = tmp_path / "d.csv"
    lines = ["id,age"] + [f"{i},{'x' if i % 97 == 0 else 30}" for i in range(1, 501)] + ["1,30"]
    path.write_text("\n".join(lines), encoding="utf-8")
    rules = {"id": {"unique": True}, "age": {"type": "int"}}
    whole = validate_file(path, rules)
    chunked = validate_file(path, rules, chunk_size=64)
    assert whole.summary == chunked.summary
    assert whole.summary["issues_by_code"] == {"NOT_UNIQUE": 1, "TYPE_MISMATCH": 5}


def test_validate_file_errors(tmp_path):
    with pytest.raises(FileNotFoundError):
        validate_file(tmp_path / "missing.csv", {"a": {}})
    bad = tmp_path / "bad.jsonl"
    bad.write_text('{"a": 1}\n{oops}\n', encoding="utf-8")
    with pytest.raises(UnsupportedInputError, match="line 2"):
        validate_file(bad, {"a": {}})
    unknown = tmp_path / "x.bin"
    unknown.write_text("x")
    with pytest.raises(UnsupportedInputError, match="Cannot infer"):
        validate_file(unknown, {"a": {}})


def test_deterministic_results():
    a = validate(RECORDS, rules=RULES).to_json()
    b = validate(RECORDS, rules=RULES).to_json()
    assert a == b


def test_large_integers_and_long_values():
    assert vp.validate(10**40, type="int", min=0).valid
    assert vp.validate("x" * 100_000, max_length=10).issues[0].code == "LENGTH_TOO_LONG"
