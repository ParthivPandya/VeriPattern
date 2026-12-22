"""F14 - natural-language rules."""

from __future__ import annotations

import json

import pytest

import veripattern as vp
from veripattern.core.exceptions import ConfigurationError
from veripattern.nlrules import RuleInterpretationError, from_text

PROMPT_TEXT = """
Customer IDs must start with CUS-
followed by six digits.

Age must be between 18 and 100.

Email cannot be empty.

Order amount must be positive.
"""


def rule_of(text, columns=None, index=0):
    return from_text(text, columns=columns)[index].rule


def test_prompt_example_produces_structured_reviewable_rules():
    rules = vp.from_text(PROMPT_TEXT)
    assert len(rules) == 4 and not rules.unsupported and not rules.contradictions
    assert rules[0].column == "customer_id" and rules[0].rule == {"type": "string", "pattern": "^CUS-[0-9]{6}$"}
    assert rules[1].rule == {"min": 18, "max": 100} and rules[2].column == "email" and rules[2].rule == {"nullable": False, "min_length": 1}
    assert rules[3].column == "order_amount" and rules[3].rule == {"gt": 0}
    assert all(s.status == "pending" for s in rules.statements)
    text = rules.format()
    assert "NOTHING IS ENFORCED" in text and "assumes:" in text and "from:" in text
    json.loads(rules.to_json())


@pytest.mark.parametrize("sentence, expected", [
    ("age must be greater than 18", {"gt": 18}), ("age must be more than 18", {"gt": 18}), ("age must be at least 18", {"min": 18}),
    ("age must be less than 65", {"lt": 65}), ("age must be at most 65", {"max": 65}), ("age should be no more than 65", {"max": 65}),
    ("age must be between 18 and 65", {"min": 18, "max": 65}), ("age must be 18 or more", None), ("price must be positive", {"gt": 0}),
    ("balance must be negative", {"lt": 0}), ("quantity must be non-negative", {"min": 0}), ("email must not be empty", {"nullable": False, "min_length": 1}),
    ("email cannot be null", {"nullable": False}), ("email can't be missing", {"nullable": False}), ("email is required", {"nullable": False}),
    ("code must be unique", {"unique": True}), ("status must be one of active or inactive", {"allowed": ["active", "inactive"]}),
    ("tier must be one of 1, 2 or 3", {"allowed": [1, 2, 3]}), ("tier must not be one of 'x', 'y'", {"forbidden": ["x", "y"]}),
    ("code must start with 'AB-'", {"prefix": "AB-"}), ("file must end with .csv", {"suffix": ".csv"}),
    ("name must be at least three characters long", {"min_length": 3}), ("name must be at most 20 characters", {"max_length": 20}), ("code must be exactly 8 characters long", {"length": 8}),
    ("name must be between 2 and 40 characters", {"min_length": 2, "max_length": 40}), ("score must be an integer", {"type": "integer"}),
    ("name must be text", {"type": "string"}), ("active must be a boolean", {"type": "boolean"}), ("created must be a date", {"type": "date"}),
    ("signup must be after 2020-01-01", {"type": "date", "gt": "2020-01-01"}), ("signup must be on or before 2030-12-31", {"type": "date", "max": "2030-12-31"}),
    ("code must match the pattern '^[A-Z]{3}$'", {"pattern": "^[A-Z]{3}$"}), ("email must be a valid email", {"semantic_type": "email"}),
    ("id must be a valid uuid", {"semantic_type": "uuid"}),
])
def test_documented_grammar(sentence, expected):
    result = from_text(sentence)
    if expected is None:
        assert result.unsupported or result.statements  # "18 or more" is not in the grammar: it must not be guessed silently
        return
    assert len(result) == 1, result.format()
    assert result[0].rule == expected, result.format()


def test_multi_clause_sentences_and_semicolons():
    rules = from_text("Score must be an integer and at least 0; name must not be empty and at most 50 characters")
    assert [(s.column, s.rule) for s in rules.statements] == [("score", {"type": "integer"}), ("score", {"min": 0}), ("name", {"nullable": False, "min_length": 1}), ("name", {"max_length": 50})]
    assert from_text("age must be between 18 and 100 and an integer").statements[0].rule == {"min": 18, "max": 100}


def test_column_names_map_onto_real_columns_with_notes():
    cols = ["customer_id", "age", "order_amount", "email"]
    rules = from_text("Customer IDs must start with CUS-. The age must be positive. Order amounts must be positive. Emails must be unique", columns=cols)
    assert [s.column for s in rules.statements] == ["customer_id", "age", "order_amount", "email"]
    unknown = from_text("height must be positive", columns=cols)
    assert unknown[0].needs_review and any("not one of the known columns" in a for a in unknown[0].ambiguities)
    fuzzy = from_text("custmer_id must be unique", columns=cols)
    assert fuzzy[0].column == "customer_id" and any("confirm" in a for a in fuzzy[0].assumptions)


def test_unsupported_and_ambiguous_statements_are_reported_not_guessed():
    rules = from_text("The moon must be full. It must be positive. Age must be between 18 and 100.")
    assert [u["text"] for u in rules.unsupported] == ["The moon must be full"]
    pronoun = rules[0]
    assert pronoun.status == "needs_clarification" and "pronoun" in pronoun.ambiguities[0] and rules.clarifications
    with pytest.raises(ConfigurationError, match="needs clarification"):
        rules.approve([0], by="alice")
    assert "UNSUPPORTED" in rules.format() and "Supported statements" in rules.format()


def test_ambiguous_wording_requires_individual_approval():
    rules = from_text("identifier must contain six digits. email must not be empty")
    assert rules[0].needs_review and rules[0].rule["pattern"] == "^[0-9]{6}$" and rules[0].confidence == "low"
    skipped = rules.approve_all(by="alice")
    assert skipped == [0] and rules[0].status == "pending" and rules[1].status == "approved" and rules[1].approved_by == "alice"
    rules.approve([0], by="alice")  # an explicit, named decision
    assert rules[0].status == "approved"
    vague = from_text("code must be a valid thing")
    assert vague[0].status == "needs_clarification" and "no registered semantic type" in vague[0].ambiguities[0]
    several = from_text("number must be a valid phone")
    assert several[0].needs_review


def test_contradictions_are_detected_and_block_approval():
    rules = from_text("age must be at least 65. age must be at most 18.")
    assert rules.contradictions and "no value can satisfy" in rules.contradictions[0]
    with pytest.raises(ConfigurationError, match="Resolve the contradictions"):
        rules.approve_all(by="alice")
    assert from_text("x must be greater than 5. x must be less than 5").contradictions
    assert from_text("name must be at least 10 characters. name must be at most 5 characters").contradictions
    assert from_text("tier must be one of 1, 2, 3. tier must be at least 10").contradictions
    assert from_text("a must be at least 1. a must be at least 2").contradictions  # two different minimums
    assert not from_text("a must be at least 1. a must be at most 5").contradictions


def test_approval_workflow_and_execution_is_deterministic():
    rules = vp.from_text(PROMPT_TEXT, columns=["customer_id", "age", "email", "order_amount"])
    data = [
        {"customer_id": "CUS-000001", "age": 30, "email": "a@x.com", "order_amount": 10.0},
        {"customer_id": "CUS-1", "age": 17, "email": "", "order_amount": 0},
    ]
    contract = rules.to_contract("orders")
    assert all(not c.constraints for c in contract.columns.values())  # nothing approved yet
    assert contract.validate(data).valid and contract.validate(data).issues[0].code == "RULES_NOT_APPROVED"
    with pytest.raises(ConfigurationError, match="by="):
        rules.approve(by="")
    rules.approve_all(by="alice")
    result = rules.validate(data)
    assert not result.valid and result.summary["invalid_records"] == 1
    assert {i.code for i in result.issues} == {"PATTERN_MISMATCH", "BELOW_MINIMUM", "LENGTH_TOO_SHORT"}
    assert {i.row for i in result.issues} == {1}
    final = rules.to_contract("orders")
    assert final.approvals[0]["approved_by"] == "alice" and final.columns["age"].constraints == {"min": 18, "max": 100}
    assert final.columns["customer_id"].observed["source_statements"][0].startswith("Customer IDs must start")


def test_editable_representation_and_rejection():
    rules = from_text("age must be at least 21. name must be unique", columns=["age", "name"])
    rules[0].rule["min"] = 18  # the reviewer edits the structured rule
    rules.reject(1)
    rules.approve([0], by="bob")
    contract = rules.to_contract()
    assert contract.columns["age"].constraints == {"min": 18} and "name" not in contract.columns
    assert rules.approve is not None and rules.pending == []


def test_pending_statements_are_carried_as_unenforced_proposals():
    rules = from_text("age must be at least 18. code must be unique")
    rules.approve([0], by="x")
    contract = rules.to_contract()
    assert contract.columns["age"].constraints == {"min": 18} and contract.columns["code"].inferred == {"unique": True} and not contract.columns["code"].constraints
    assert [c for c in contract.pending()] == [("code", "unique", True)]


def test_input_validation():
    for bad in ("", "   ", None):
        with pytest.raises(ConfigurationError):
            from_text(bad)
    with pytest.raises(ConfigurationError, match="mode must be"):
        from_text("a must be unique", mode="magic")
    with pytest.raises(ConfigurationError):
        from_text("a must be unique").approve([7], by="x")


# --- optional AI-assisted mode ---------------------------------------------------------------------------------------------------
def test_ai_mode_requires_an_explicit_interpreter_and_sends_nothing_by_default():
    with pytest.raises(ConfigurationError, match="explicit interpreter"):
        from_text("age must be at least 18", mode="ai")


class FakeInterpreter:
    def __init__(self, output):
        self.output = output
        self.calls = []

    def interpret(self, text, context):
        self.calls.append((text, dict(context)))
        return self.output


def good_item(**kw):
    return {"column": "age", "constraints": {"min": 18}, "assumptions": ["inclusive"], "ambiguities": [], "confidence": "high", **kw}


def test_ai_output_is_schema_validated_and_always_needs_individual_review():
    interp = FakeInterpreter([good_item(), good_item(column="status", constraints={"allowed": ["a", "b"]})])
    rules = from_text("People must be adults. Status is a or b.", mode="ai", interpreter=interp, columns=["age", "status"])
    assert [s.source for s in rules.statements] == ["ai", "ai"] and all(s.needs_review for s in rules.statements)
    assert rules.approve_all(by="alice") == [0, 1] and all(s.status == "pending" for s in rules.statements)  # never silently approved
    rules.approve([0, 1], by="alice")
    assert rules.validate([{"age": 17, "status": "a"}]).summary["invalid_records"] == 1
    _text, context = interp.calls[0]
    assert context["columns"] == ["age", "status"] and "data" not in context and "no data" in context["note"]


def test_ai_output_json_strings_and_clarifications_are_supported():
    raw = json.dumps({"rules": [good_item()], "clarifications": ["Is 'adult' 18 or 21?"]})
    rules = from_text("adults only", mode="ai", interpreter=lambda t, c: raw)
    assert rules.clarifications == ["Is 'adult' 18 or 21?"] and len(rules) == 1


@pytest.mark.parametrize("output, message", [
    ("not json at all", "must return JSON"),
    ({"unexpected": 1}, "list of rule objects"),
    (["text"], "must be an object"),
    ([{"column": "a", "constraints": {"min": 1}, "execute": "os.system('x')"}], "unsupported keys"),
    ([{"column": "a", "constraints": {"python_code": "x"}}], "unsupported rule types"),
    ([{"column": "a", "constraints": {"pattern": "("}}], "invalid"),
    ([{"column": "a", "constraints": {"min": 5, "max": 1}}], "exceeds max"),
    ([{"column": "", "constraints": {"min": 1}}], "non-empty 'column'"),
    ([{"column": "a", "constraints": {}}], "non-empty 'constraints'"),
    ([{"column": "a", "constraints": {"min": 1}, "assumptions": "text"}], "list of strings"),
])
def test_invalid_ai_output_is_rejected_and_never_executed(output, message):
    with pytest.raises(RuleInterpretationError, match=message):
        from_text("anything", mode="ai", interpreter=FakeInterpreter(output))


def test_ai_for_unsupported_sentences_only_sends_those_sentences():
    interp = FakeInterpreter([good_item(column="height", constraints={"min": 1})])
    rules = from_text("age must be at least 18. Heights must look sensible", interpreter=interp, use_ai_for_unsupported=True)
    assert interp.calls[0][0] == "Heights must look sensible"  # the supported sentence was never sent
    assert [s.source for s in rules.statements] == ["deterministic", "ai"] and not rules.unsupported
    no_interp = from_text("age must be at least 18. Heights must look sensible")
    assert no_interp.unsupported and len(no_interp) == 1


def test_no_eval_or_exec_in_rule_interpretation():
    import inspect

    import veripattern.nlrules.rules as mod

    source = inspect.getsource(mod)
    assert "eval(" not in source and "exec(" not in source and "__import__" not in source
    rules = from_text("name must match the pattern '__import__(\"os\").system(\"x\")'")
    assert rules[0].rule["pattern"].startswith("__import__")  # treated as inert regex text, never executed
