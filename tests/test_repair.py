"""F13 - explainable, non-destructive data repair."""

from __future__ import annotations

import copy
import json

import pytest

import veripattern as vp
from veripattern.core.exceptions import ConfigurationError, UnsupportedInputError
from veripattern.repair import RepairConfig, RepairNotApplicable, RepairPlan, suggest_repairs

MESSY = [
    {"id": "00123", "name": "  Alice ", "country": "US", "flag": "Yes", "joined": "2024-01-05", "qty": "10", "price": "1.50", "note": "N/A", "email": "A@X.COM"},
    {"id": "00456", "name": "Bob  Smith", "country": "us", "flag": "no", "joined": "2024-02-10", "qty": "7", "price": "2.25", "note": "ok", "email": "b@x.com"},
    {"id": "00789", "name": "Carol", "country": "US", "flag": "YES", "joined": "2024-03-15", "qty": "3", "price": "3.00", "note": None, "email": "c@x.com"},
    {"id": "01000", "name": "Dave", "country": "IN", "flag": "No", "joined": "2024-04-20", "qty": "12", "price": "4.10", "note": "fine", "email": "d@x.com"},
    {"id": "01001", "name": "Eve", "country": "IN", "flag": "yes", "joined": "2024-05-25", "qty": "9", "price": "5.75", "note": "ok", "email": "e@x.com"},
]


def ops_by_id(plan):
    return {o.op_id: o for o in plan.operations}


def test_suggestions_are_explained_and_nothing_changes():
    data = copy.deepcopy(MESSY)
    plan = suggest_repairs(data)
    assert data == MESSY  # dry run: the input is untouched
    ops = ops_by_id(plan)
    trim = ops["trim_whitespace:name"]
    assert trim.affected == 1 and trim.classification == "reversible_normalization" and trim.reversible and not trim.requires_confirmation
    assert trim.examples == [("  Alice ", "Alice")] and trim.reason and trim.information_loss and trim.assumptions
    case = ops["normalize_category_case:country"]
    assert case.classification == "potentially_lossy_transformation" and case.requires_confirmation and case.params["mapping"] == {"us": "US"}
    missing = ops["standardize_missing_tokens:note"]
    assert missing.classification == "requires_explicit_business_knowledge" and missing.requires_confirmation
    assert ops["convert_numeric_strings:qty"].params["kind"] == "int" and ops["convert_numeric_strings:price"].params["kind"] == "float"
    assert ops["convert_boolean_strings:flag"].affected == 5
    assert ops["standardize_missing_tokens:note"].examples == [("N/A", "<missing>")]
    text = plan.summary()
    assert "dry run" in text and "why:" in text and "needs explicit approval" in text and "Apply with plan.apply" in text


def test_prompt_example_apply_with_explicit_approvals():
    plan = vp.suggest_repairs(MESSY)
    cleaned = plan.apply(approved=["trim_whitespace", "normalize_category_case:country"])
    assert cleaned[0]["name"] == "Alice" and cleaned[1]["country"] == "US" and cleaned[1]["name"] == "Bob  Smith"  # collapse was not approved
    assert cleaned[0]["note"] == "N/A" and cleaned[0]["qty"] == "10" and cleaned[0]["flag"] == "Yes"  # nothing else changed
    assert MESSY[0]["name"] == "  Alice " and MESSY[1]["country"] == "us"
    assert [(a.operation, a.column, a.rows_changed) for a in plan.audit_log] == [("trim_whitespace", "name", 1), ("normalize_category_case", "country", 1)]
    assert len(cleaned) == len(MESSY) and list(cleaned[0]) == list(MESSY[0])


def test_ops_needing_confirmation_are_never_pulled_in_by_reversible_shortcut():
    plan = suggest_repairs(MESSY)
    cleaned = plan.apply(approved="reversible")
    assert cleaned[0]["qty"] == 10 and cleaned[0]["flag"] is True and cleaned[0]["name"] == "Alice"
    assert cleaned[0]["price"] == "1.50"  # '1.50' -> 1.5 would drop the trailing zero, so it is lossy and needs explicit approval
    assert cleaned[1]["country"] == "us" and cleaned[0]["note"] == "N/A" and cleaned[0]["email"] == "A@X.COM"  # lossy / business-knowledge ops stay off
    approved_ops = {a.operation for a in plan.audit_log}
    assert approved_ops.isdisjoint({"normalize_category_case", "standardize_missing_tokens", "normalize_semantic_format"})


def test_leading_zeros_are_never_stripped():
    plan = suggest_repairs(MESSY)
    assert "convert_numeric_strings:id" not in ops_by_id(plan)
    keep = ops_by_id(plan)["keep_text_identifiers:id"]
    assert keep.classification == "requires_manual_review" and not keep.automatic
    cleaned = plan.apply(approved="reversible")
    assert [r["id"] for r in cleaned] == ["00123", "00456", "00789", "01000", "01001"]
    with pytest.raises(RepairNotApplicable, match="review-only"):
        plan.apply(approved=["keep_text_identifiers"])


def test_ambiguous_dates_are_never_assumed():
    ambiguous = [{"d": "01/02/2024"}, {"d": "03/04/2024"}, {"d": "05/06/2024"}]
    plan = suggest_repairs(ambiguous)
    review = ops_by_id(plan)["review_date_format:d"]
    assert review.classification == "requires_manual_review" and not review.automatic and "silently swap" in review.reason
    assert "standardize_dates:d" not in ops_by_id(plan)
    day_first = suggest_repairs([{"d": "25/12/2024"}, {"d": "01/02/2024"}])
    op = ops_by_id(day_first)["standardize_dates:d"]
    assert op.params["format"] == "%d/%m/%Y" and day_first.apply(approved=["standardize_dates"]) == [{"d": "2024-12-25"}, {"d": "2024-02-01"}]
    contradictory = suggest_repairs([{"d": "25/12/2024"}, {"d": "12/25/2024"}])
    assert "review_date_format:d" in ops_by_id(contradictory) and "standardize_dates:d" not in ops_by_id(contradictory)
    explicit = suggest_repairs(ambiguous, config=RepairConfig(date_formats={"d": "%m/%d/%Y"}))
    assert explicit.apply(approved=["standardize_dates"])[0]["d"] == "2024-01-02"
    bad_cfg = suggest_repairs(ambiguous + [{"d": "not a date"}], config=RepairConfig(date_formats={"d": "%m/%d/%Y"}))
    assert "review_date_format:d" in ops_by_id(bad_cfg)
    assert suggest_repairs([{"d": "2024-01-02"}, {"d": "2024-02-03"}]).operations == []  # already ISO


def test_numeric_conversion_edge_cases():
    assert suggest_repairs([{"n": "1,234"}, {"n": "5,6"}]).by_name("review_decimal_separators")
    assert not suggest_repairs([{"n": "1,234"}, {"n": "5,6"}]).by_name("convert_numeric_strings")
    assert not suggest_repairs([{"n": "12"}, {"n": "abc"}]).by_name("convert_numeric_strings")  # not all numeric
    lossy = suggest_repairs([{"n": "1.500"}, {"n": "2.250"}]).by_name("convert_numeric_strings")[0]
    assert lossy.classification == "potentially_lossy_transformation" and lossy.requires_confirmation  # trailing zeros would be lost
    assert not suggest_repairs([{"n": "+5"}, {"n": "007.5"}]).by_name("convert_numeric_strings")
    assert not suggest_repairs([{"n": "1e5"}, {"n": "2e3"}]).by_name("convert_numeric_strings")


def test_boolean_conversion_uses_only_closed_vocabularies():
    assert suggest_repairs([{"b": "true"}, {"b": "False"}]).by_name("convert_boolean_strings")
    assert not suggest_repairs([{"b": "1"}, {"b": "0"}]).by_name("convert_boolean_strings")  # ambiguous with numbers
    assert not suggest_repairs([{"b": "yes"}, {"b": "maybe"}]).by_name("convert_boolean_strings")
    assert not suggest_repairs([{"b": "Yes"}]).by_name("convert_boolean_strings")  # a single value is not enough evidence
    out = suggest_repairs([{"b": "Y"}, {"b": "n"}, {"b": None}]).apply(approved=["convert_boolean_strings"])
    assert [r["b"] for r in out] == [True, False, None]


def test_missing_tokens_and_idempotence_and_missing_values_are_preserved():
    plan = suggest_repairs(MESSY)
    cleaned = plan.apply(approved=["standardize_missing_tokens"])
    assert [r["note"] for r in cleaned] == [None, "ok", None, "fine", "ok"]
    assert "NA" not in plan.config.missing_tokens  # 'NA' may be a real value (country code, sodium): never a default token
    full = suggest_repairs(MESSY).apply(approved=["trim_whitespace", "collapse_whitespace", "normalize_category_case", "standardize_missing_tokens", "convert_numeric_strings", "convert_boolean_strings", "normalize_semantic_format"])
    assert suggest_repairs(full).operations == [] or all(not o.automatic for o in suggest_repairs(full).operations)
    again = suggest_repairs(full)
    assert not again.automatic


def test_semantic_normalisation_is_flagged_lossy_for_email():
    plan = suggest_repairs(MESSY)
    op = ops_by_id(plan)["normalize_semantic_format:email"]
    assert op.classification == "potentially_lossy_transformation" and op.requires_confirmation and "case-sensitive" in op.information_loss
    assert plan.apply(approved=["normalize_semantic_format"])[0]["email"] == "a@x.com"
    uuid = suggest_repairs([{"u": "123E4567-E89B-12D3-A456-426614174000"}, {"u": "123e4567-e89b-12d3-a456-426614174001"}, {"u": "123e4567-e89b-12d3-a456-426614174002"}])
    assert uuid.by_name("normalize_semantic_format")[0].classification == "reversible_normalization"


def test_duplicate_rows_are_only_flagged_never_removed():
    rows = [{"a": 1, "b": "x"}, {"a": 1, "b": "x"}, {"a": 2, "b": "y"}]
    plan = suggest_repairs(rows)
    review = ops_by_id(plan)["review_duplicate_rows"]
    assert not review.automatic and review.information_loss is None and "No rows are removed" in review.impact
    flagged = plan.apply(approved=["flag_duplicate_rows"])
    assert len(flagged) == 3 and [r["_vp_duplicate_row"] for r in flagged] == [False, True, False]
    assert "_vp_duplicate_row" not in rows[0]
    with pytest.raises(RepairNotApplicable):
        plan.apply(approved=["review_duplicate_rows"])


def test_mixed_types_need_manual_review():
    op = ops_by_id(suggest_repairs([{"m": "1"}, {"m": 2}, {"m": "x"}]))["review_mixed_types:m"]
    assert op.classification == "requires_manual_review" and not op.automatic


def test_unit_conversion_only_when_explicitly_configured():
    rows = [{"price_cents": 150}, {"price_cents": 275}]
    assert suggest_repairs(rows).operations == []
    plan = suggest_repairs(rows, config=RepairConfig(unit_conversions=({"column": "price_cents", "multiply": 0.01, "name": "cents_to_dollars"},)))
    op = plan.operations[0]
    assert op.classification == "requires_explicit_business_knowledge" and op.requires_confirmation
    assert [r["price_cents"] for r in plan.apply(approved=["convert_units"])] == [1.5, 2.75]


def test_quarantine_moves_invalid_rows_without_discarding_them():
    rows = [{"age": 30}, {"age": 12}, {"age": 45}, {"age": 200}]
    rules = {"age": {"min": 18, "max": 100}}
    plan = suggest_repairs(rows, contract=rules)
    op = ops_by_id(plan)["quarantine_invalid_records"]
    assert op.affected == 2 and op.params["rows"] == [1, 3] and "not discarded" in op.reason
    main = plan.apply(approved=["quarantine_invalid_records"], validate_with=rules)
    assert [r["age"] for r in main] == [30, 45] and [r["age"] for r in plan.quarantined] == [12, 200]
    assert not plan.last_validation["before"].valid and plan.last_validation["after"].valid
    assert plan.last_validation["after"].summary["total_records"] == 2


def test_before_after_validation_comparison():
    rules = {"name": {"pattern": r"\S(?:.*\S)?"}, "country": {"allowed": ["US", "IN"]}}
    plan = suggest_repairs(MESSY)
    plan.apply(approved=["trim_whitespace", "normalize_category_case:country"], validate_with=rules)
    before, after = plan.last_validation["before"], plan.last_validation["after"]
    assert before.summary["invalid_records"] == 2 and after.summary["invalid_records"] == 0


def test_audit_log_originals_and_revert():
    plan = suggest_repairs(MESSY)
    cleaned = plan.apply(approved=["trim_whitespace", "normalize_category_case:country", "standardize_missing_tokens"], by="alice")
    assert all(a.approved_by == "alice" for a in plan.audit_log) and len(plan.audit_log) == 3
    assert plan.originals[("trim_whitespace", "name")] == {0: "  Alice "}
    restored = plan.revert(cleaned)
    assert restored == MESSY


def test_plan_is_reproducible_through_json():
    plan = suggest_repairs(MESSY)
    payload = plan.to_json()
    assert json.loads(payload)["dry_run_default"] is True and "before" not in payload  # examples are redacted by default
    rebuilt = RepairPlan.from_json(plan.to_json(include_examples=True), MESSY)
    a = plan.apply(approved=["trim_whitespace", "normalize_category_case:country", "convert_numeric_strings"])
    b = rebuilt.apply(approved=["trim_whitespace", "normalize_category_case:country", "convert_numeric_strings"])
    assert a == b
    with pytest.raises(UnsupportedInputError):
        RepairPlan.from_dict({"format": "nope"}, MESSY)


def test_unknown_and_review_only_approvals_are_rejected_with_guidance():
    plan = suggest_repairs(MESSY)
    with pytest.raises(ConfigurationError, match="Suggested:"):
        plan.apply(approved=["trim_whitespce"])
    with pytest.raises(ConfigurationError):
        suggest_repairs(MESSY, columns=["nope"])
    with pytest.raises(ConfigurationError):
        suggest_repairs(MESSY, config=RepairConfig(), max_examples=1)
    assert suggest_repairs(MESSY, columns=["name"]).operations[0].column == "name"


def test_dependency_warning_when_prerequisite_is_not_approved():
    plan = suggest_repairs([{"n": " 12 "}, {"n": "7"}, {"n": "9"}])
    out = plan.apply(approved=["convert_numeric_strings"])
    assert out[0]["n"] == " 12 " and out[1]["n"] == 7  # the untrimmed value is left alone, not guessed
    assert any("assuming" in w for w in plan.warnings)


def test_unicode_normalisation_and_multiline_text_is_left_alone():
    decomposed = "cafe\u0301"
    plan = suggest_repairs([{"t": decomposed}, {"t": "plain"}])
    op = ops_by_id(plan)["normalize_unicode:t"]
    assert op.classification == "reversible_normalization" and plan.apply(approved=["normalize_unicode"])[0]["t"] == "caf\u00e9"
    paragraphs = suggest_repairs([{"t": "line one\n\n  line two"}, {"t": "x  y\nz"}])
    assert not paragraphs.by_name("collapse_whitespace")


def test_containers_and_dtypes_are_preserved_for_dataframes_and_columns():
    pd = pytest.importorskip("pandas")
    frame = pd.DataFrame(MESSY, index=list("abcde"))
    plan = suggest_repairs(frame)
    out = plan.apply(approved=["trim_whitespace", "convert_numeric_strings"])
    assert isinstance(out, pd.DataFrame) and list(out.index) == list("abcde") and out.loc["a", "name"] == "Alice"
    assert out["qty"].dtype.kind == "i" and out.loc["b", "qty"] == 7 and out["id"].tolist() == ["00123", "00456", "00789", "01000", "01001"]
    assert frame.loc["a", "name"] == "  Alice " and frame["qty"].tolist()[0] == "10"
    columnar = suggest_repairs({"n": ["1", "2", "3"], "s": [" a", "b", "c"]}).apply(approved=["convert_numeric_strings", "trim_whitespace"])
    assert columnar == {"n": [1, 2, 3], "s": ["a", "b", "c"]}
    pl = pytest.importorskip("polars")
    polars_out = suggest_repairs(pl.DataFrame({"s": [" a ", "b"]})).apply(approved=["trim_whitespace"])
    assert polars_out["s"].to_list() == ["a", "b"]
    dup = pd.DataFrame([[1, 2]], columns=["a", "a"])
    with pytest.raises(UnsupportedInputError):
        suggest_repairs(dup)


def test_empty_and_clean_inputs_produce_no_operations():
    assert suggest_repairs([]).operations == [] and suggest_repairs([]).summary() == "No repairs suggested."
    assert suggest_repairs([{"a": 1.5, "b": True}, {"a": 2.5, "b": False}]).operations == []
    assert suggest_repairs({"a": [None, None]}).operations == []
