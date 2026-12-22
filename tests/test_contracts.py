"""F12 - data contracts."""

from __future__ import annotations

import json
import random

import pytest

import veripattern as vp
from veripattern.contract import Contract, compare_contracts, from_json_schema, infer, to_json_schema
from veripattern.contract.io import dump_yaml
from veripattern.core.exceptions import ConfigurationError, ContractError


def rows(n=120, seed=0):
    rng = random.Random(seed)
    return [
        {"customer_id": f"CUS-{i:06d}", "age": rng.randint(18, 67), "email": f"user{i}@example.com", "status": rng.choice(["active", "inactive"]), "joined": f"2024-01-{1 + i % 28:02d}"}
        for i in range(n)
    ]


@pytest.fixture
def inferred():
    return infer(rows(), dataset="customers")


# --- inference vs approval -------------------------------------------------------------------------------------------------
def test_inference_proposes_but_enforces_nothing(inferred):
    assert all(not col.constraints for col in inferred.columns.values())
    age = inferred.columns["age"].inferred
    assert age["type"] == "integer" and age["min"] == 18 and age["max"] == 67 and age["nullable"] is False
    cid = inferred.columns["customer_id"].inferred
    assert cid["pattern"] == "^CUS-[0-9]{6}$" and cid["unique"] is True
    assert inferred.columns["email"].inferred["semantic_type"] == "email"
    assert inferred.columns["status"].inferred["allowed"] == ["active", "inactive"]
    assert "semantic_type" not in inferred.columns["status"].inferred  # generic shapes such as 'slug' are not proposed
    notes = " ".join(inferred.columns["age"].observed["notes"])
    assert "observed extremes, not business limits" in notes
    assert "does not prove" in " ".join(inferred.columns["customer_id"].observed["notes"])
    bad = rows(5) + [{"customer_id": "garbage", "age": 999, "email": "x", "status": "zzz", "joined": "nope"}]
    result = inferred.validate(bad)
    assert result.valid  # nothing approved => nothing enforced...
    assert result.issues[0].code == "RULES_NOT_APPROVED"  # ...and the report says so loudly
    assert result.summary["warnings"] == 1 and "not enforced" in result.issues[0].message


def test_include_inferred_turns_proposals_into_warnings(inferred):
    bad = rows(5) + [{"customer_id": "garbage", "age": 999, "email": "x", "status": "zzz", "joined": "nope"}]
    result = inferred.validate(bad, include_inferred=True)
    assert result.valid and result.summary["warnings"] > 3
    assert {"ABOVE_MAXIMUM", "PATTERN_MISMATCH", "NOT_ALLOWED"} <= set(result.summary["issues_by_code"])


def test_approval_workflow_is_explicit_and_attributable(inferred):
    with pytest.raises(ConfigurationError, match="by="):
        inferred.approve(by="")
    assert inferred.pending()
    moved = inferred.approve("age", ["type", "nullable"], by="alice", reason="age is mandatory")
    assert moved == 2 and inferred.columns["age"].constraints == {"type": "integer", "nullable": False}
    assert "min" in inferred.columns["age"].inferred  # still only a proposal
    assert inferred.approvals[0] == {"approved_by": "alice", "constraints": {"age": ["type", "nullable"]}, "reason": "age is mandatory"}
    removed = inferred.reject("age", "min")
    assert removed == 1 and "min" not in inferred.columns["age"].inferred
    with pytest.raises(ConfigurationError, match="Did you mean 'age'"):
        inferred.approve("agee", by="x")
    inferred.approve_all(by="alice")
    assert not inferred.pending()
    result = inferred.validate(rows())
    assert result.valid and result.summary["warnings"] == 0


def test_approved_contract_catches_violations_with_locations(inferred):
    inferred.approve_all(by="alice")
    data = rows(10) + [{"customer_id": "X", "age": 200, "email": "nope", "status": "weird", "joined": "x"}]
    result = inferred.validate(data)
    assert not result.valid and result.summary["invalid_records"] == 1
    assert {i.row for i in result.issues} == {10}
    codes = result.summary["issues_by_code"]
    assert {"ABOVE_MAXIMUM", "PATTERN_MISMATCH", "SEMANTIC_MISMATCH", "NOT_ALLOWED", "TYPE_MISMATCH"} <= set(codes)


def test_inferred_unique_is_not_assumed_for_future_data():
    c = infer([{"id": f"A-{i:03d}"} for i in range(30)])
    c.approve("id", ["type"], by="x")
    assert c.validate([{"id": "A-001"}, {"id": "A-001"}]).valid  # uniqueness stayed a proposal


def test_small_and_degenerate_data():
    tiny = infer([{"a": 1}, {"a": 2}])
    assert tiny.columns["a"].inferred["type"] == "integer" and "unique" not in tiny.columns["a"].inferred
    empty = infer({"a": [None, None]})
    assert empty.columns["a"].inferred == {} and "left nullable" in " ".join(empty.columns["a"].observed["notes"])
    mixed = infer({"a": ["1", 2, "x"] * 5})
    assert "type" not in mixed.columns["a"].inferred
    missing = infer({"a": [1, None, 3, 4]})
    assert "nullable" not in missing.columns["a"].inferred
    stored = infer({"a": ["1", "2", "3"]})
    assert stored.columns["a"].inferred["type"] == "integer" and "stored as text" in " ".join(stored.columns["a"].observed["notes"])
    leading = infer({"zip": ["00501", "00544", "01001"] * 5})
    assert leading.columns["zip"].inferred["type"] == "string" and leading.columns["zip"].inferred["pattern"] == "^[0-9]{5}$"


def test_discovery_to_contract_bridge():
    contract = vp.discover(rows()).to_contract(dataset="customers")
    assert isinstance(contract, Contract) and contract.columns["age"].inferred["type"] == "integer"
    assert all(not c.constraints for c in contract.columns.values())


def test_multiple_formats_become_patterns_alternatives():
    data = [f"ORD-{i:04d}-{i:06d}" for i in range(80)] + [f"ORDER-{i:08d}" for i in range(20)]
    inferred = infer({"order_id": data}).columns["order_id"].inferred
    assert inferred["patterns"] == ["^ORD-[0-9]{4}-[0-9]{6}$", "^ORDER-[0-9]{8}$"] and "pattern" not in inferred
    c = infer({"order_id": data})
    c.approve_all(by="x")
    assert c.validate({"order_id": ["ORDER-12345678", "ORD-0001-000001", "bad"]}).summary["invalid_records"] == 1


# --- authoring, loading, serialisation ----------------------------------------------------------------------------------------
AUTHORED = """
contract_format: 1
dataset: customers
version: 3
owner: data-platform
columns:
  customer_id:
    type: string
    nullable: false
    pattern: "^CUS-[0-9]{6}$"
    description: Customer identifier
  age:
    type: integer
    min: 18
    max: 100
    severity: warning
  email:
    type: string
    semantic_type: email
  legacy_flag:
    deprecated:
      replacement: status
      message: Use status
    required: false
constraints:
  - type: unique
    columns: [customer_id]
"""


def test_authored_yaml_contract_is_enforced():
    pytest.importorskip("yaml")
    c = Contract.from_yaml(AUTHORED)
    assert c.version == 3 and c.columns["customer_id"].constraints["pattern"] == "^CUS-[0-9]{6}$" and not c.pending()
    data = [{"customer_id": "CUS-000001", "age": 30, "email": "a@x.com"}, {"customer_id": "CUS-000001", "age": 12, "email": "nope", "legacy_flag": 1}, {"customer_id": "bad", "age": 40, "email": "b@x.com"}]
    result = c.validate(data)
    codes = result.summary["issues_by_code"]
    assert codes["NOT_UNIQUE"] == 1 and codes["BELOW_MINIMUM"] == 1 and codes["SEMANTIC_MISMATCH"] == 1 and codes["PATTERN_MISMATCH"] == 1
    assert codes["DEPRECATED_COLUMN"] == 1
    warn = next(i for i in result.issues if i.code == "BELOW_MINIMUM")
    assert warn.severity.value == "warning"  # per-column severity
    assert result.summary["invalid_records"] == 3 - 0 or result.summary["invalid_records"] >= 2


def test_yaml_and_json_round_trips(tmp_path):
    pytest.importorskip("yaml")
    c = infer(rows(), dataset="customers")
    c.approve("age", by="alice")
    for name in ("c.yaml", "c.yml", "c.json"):
        path = tmp_path / name
        c.save(path)
        again = Contract.load(path)
        assert again.to_dict() == c.to_dict(), name
    assert json.loads(c.to_json())["columns"]["age"]["max"] == 67
    with pytest.raises(ConfigurationError):
        c.save(tmp_path / "c.txt")
    with pytest.raises(ConfigurationError):
        Contract.load(tmp_path / "c.xml") if (tmp_path / "c.xml").write_text("x") else None
    with pytest.raises(FileNotFoundError):
        Contract.load(tmp_path / "nope.yaml")


def test_yaml_writer_output_is_valid_yaml_for_awkward_strings():
    yaml = pytest.importorskip("yaml")
    tricky = {"a": "yes", "b": "null", "c": "line1\nline2", "d": "colon: here", "e": "# not a comment", "f": ["- dash", {"k": "v"}], "g": [], "h": {}, "n": None, "t": True, "unicode": "é日本", "key with space": 1, "7": "x"}
    assert yaml.safe_load(dump_yaml(tricky)) == tricky


def test_untrusted_files_are_data_not_code(tmp_path):
    yaml = pytest.importorskip("yaml")
    evil = tmp_path / "evil.yaml"
    evil.write_text("dataset: !!python/object/apply:os.system ['echo pwned']\ncolumns: {}\n", encoding="utf-8")
    with pytest.raises(ContractError, match="invalid YAML"):
        Contract.load(evil)
    assert yaml is not None
    hostile_json = tmp_path / "h.json"
    hostile_json.write_text(json.dumps({"dataset": "d", "columns": {"a": {"description": "__import__('os').system('x')"}}}), encoding="utf-8")
    assert Contract.load(hostile_json).columns["a"].description.startswith("__import__")
    callable_in_dict = {"dataset": "d", "columns": {}, "constraints": [{"type": "predicate", "columns": ["a"]}]}
    with pytest.raises(ContractError, match="predicates are not allowed"):
        Contract.from_dict(callable_in_dict)


@pytest.mark.parametrize("payload, location, fragment", [
    ({"dataset": "d", "columns": {"a": {"min": "x" * 0 + "ok", "max": 1, "typ": "string"}}}, "columns.a.typ", "Did you mean 'type'"),
    ({"dataset": "d", "columns": {"a": {"type": "text"}}}, "columns.a.type", "type must be one of"),
    ({"dataset": "d", "columns": {"a": {"pattern": "("}}}, "columns.a.pattern", "invalid regular expression"),
    ({"dataset": "d", "columns": {"a": {"min": 5, "max": 1}}}, "columns.a.min", "exceeds max"),
    ({"dataset": "d", "columns": {"a": {"nullable": "no"}}}, "columns.a.nullable", "true or false"),
    ({"dataset": "d", "columns": {"a": {"semantic_type": "emial"}}}, "columns.a.semantic_type", "unknown semantic type"),
    ({"dataset": "d", "columns": {"a": {"severity": "bad"}}}, "columns.a.severity", "severity must be one of"),
    ({"dataset": "d", "colums": {}}, "colums", "Did you mean 'columns'"),
    ({"dataset": "d"}, "columns", "needs a 'columns' mapping"),
    ({"dataset": "d", "columns": []}, "columns", "must be a mapping"),
    ({"dataset": "d", "columns": {"a": {"inferred": {"pattern": ")"}}}}, "columns.a.inferred.pattern", "invalid regular expression"),
    ({"dataset": "d", "columns": {"a": {}}, "constraints": [{"type": "unique", "columns": ["zzz"]}]}, "constraints[0]", "not defined under 'columns'"),
    ({"dataset": "d", "columns": {"a": {}}, "constraints": [{"type": "compare", "left": "a", "op": "~", "right": "a"}]}, "constraints[0].op", "op must be one of"),
    ({"dataset": "d", "columns": {}, "contract_format": 9}, "contract_format", "unsupported contract_format"),
    ("not a mapping", "<root>", "must be a mapping"),
])
def test_invalid_contracts_report_useful_locations(payload, location, fragment):
    with pytest.raises(ContractError) as exc:
        Contract.from_dict(payload)
    assert exc.value.location == location or location in str(exc.value)
    assert fragment in str(exc.value)


def test_error_message_mentions_additional_problems_and_file_name(tmp_path):
    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps({"dataset": "d", "columns": {"a": {"type": "x", "min": "q" and 1, "max": 0}, "b": {"nullable": 3}}}), encoding="utf-8")
    with pytest.raises(ContractError) as exc:
        Contract.load(bad)
    assert "bad.json" in str(exc.value) and "more" in str(exc.value)
    broken = tmp_path / "broken.json"
    broken.write_text("{oops", encoding="utf-8")
    with pytest.raises(ContractError, match="line 1"):
        Contract.load(broken)


# --- validating files, chunks and conditional constraints -----------------------------------------------------------------
def test_validate_csv_paths_and_chunks(tmp_path):
    c = Contract.from_dict({"dataset": "d", "columns": {"id": {"type": "integer", "unique": True}, "v": {"type": "integer", "min": 0}}})
    path = tmp_path / "d.csv"
    path.write_text("id,v\n" + "\n".join(f"{i},{-1 if i % 50 == 0 else 1}" for i in range(1, 301)) + "\n5,1\n", encoding="utf-8")
    whole, chunked = c.validate(path), c.validate(path, chunk_size=64)
    assert whole.summary == chunked.summary and whole.summary["issues_by_code"] == {"BELOW_MINIMUM": 6, "NOT_UNIQUE": 1}


def test_dataset_level_constraints_in_contracts():
    c = Contract.from_dict({
        "dataset": "orders", "columns": {"start": {}, "end": {}, "country": {}, "zip": {"required": False}},
        "constraints": [
            {"type": "compare", "left": "start", "op": "<=", "right": "end", "id": "dates"},
            {"type": "when", "if": {"column": "country", "equals": "US"}, "then": {"zip": {"semantic_type": "postal_code_us"}}, "id": "zip"},
            {"type": "at_least_one", "columns": ["start", "end"]},
        ],
    })
    data = [{"start": "2024-01-01", "end": "2024-02-01", "country": "US", "zip": "94105"}, {"start": "2024-03-01", "end": "2024-02-01", "country": "US", "zip": "bad"}]
    result = c.validate(data)
    assert {(i.rule_id.split(".")[0], i.row) for i in result.issues} == {("dates", 1), ("zip", 1)}


# --- comparison -----------------------------------------------------------------------------------------------------------------
def make(**cols):
    return Contract.from_dict({"dataset": "d", "version": 1, "columns": cols})


def categories(old, new):
    return {(c.column, c.constraint): c.category for c in compare_contracts(old, new).changes}


def test_comparison_categories():
    old = make(id={"type": "string", "nullable": False, "pattern": "^A$", "unique": True}, n={"type": "integer", "min": 0, "max": 10}, s={"allowed": ["a", "b"]}, gone={"type": "string"}, d={"description": "x"})
    new = make(id={"type": "string", "nullable": True, "pattern": "^B$", "unique": True}, n={"type": "number", "min": -5, "max": 5}, s={"allowed": ["a", "b", "c"]}, added={"type": "string"}, d={"description": "y"})
    got = categories(old, new)
    assert got[("id", "nullable")] == "breaking"
    assert got[("id", "pattern")] == "requires_review"
    assert got[("n", "type")] == "potentially_breaking"  # integer -> number widening
    assert got[("n", "min")] == "potentially_breaking" and got[("n", "max")] == "compatible"
    assert got[("s", "allowed")] == "potentially_breaking"
    assert got[("gone", None)] == "breaking" and got[("added", None)] == "compatible" and got[("d", "description")] == "informational"
    diff = old.compare(new)
    assert diff.has_breaking and diff.worst == "breaking" and diff.to_dict()["counts"]["breaking"] == 2
    assert "migration:" in diff.format() and json.loads(diff.to_json())["old_version"] == 1


def test_tightening_is_compatible_and_identical_contracts_have_no_changes():
    old = make(n={"min": 0, "max": 100}, s={"allowed": ["a", "b"]}, x={"nullable": True})
    new = make(n={"min": 10, "max": 50}, s={"allowed": ["a"]}, x={"nullable": False})
    assert set(categories(old, new).values()) == {"compatible"}
    assert compare_contracts(old, old).changes == [] and "No differences" in compare_contracts(old, old).format()
    removed_guarantee = categories(make(n={"min": 0, "type": "integer"}), make(n={}))
    assert removed_guarantee[("n", "type")] == "breaking" and removed_guarantee[("n", "min")] == "potentially_breaking"


def test_comparison_handles_required_deprecation_severity_and_constraints():
    old = make(a={"type": "string"}, b={"type": "string"})
    new = Contract.from_dict({"dataset": "d", "version": 2, "columns": {"a": {"type": "string", "required": False}, "b": {"type": "string", "deprecated": {"replacement": "a"}, "severity": "warning"}},
                              "constraints": [{"type": "unique", "columns": ["a"]}]})
    got = categories(old, new)
    assert got[("a", "required")] == "potentially_breaking" and got[("b", "deprecated")] == "informational"
    assert got[("b", "severity")] == "requires_review" and got[(None, "constraints")] == "requires_review" and got[(None, "version")] == "informational"


# --- JSON Schema interoperability ------------------------------------------------------------------------------------------------
def test_json_schema_export_reports_lossy_translations():
    c = Contract.from_dict({"dataset": "d", "columns": {
        "id": {"type": "string", "nullable": False, "pattern": "^A[0-9]$", "unique": True, "owner": "x"},
        "age": {"type": "integer", "min": 0, "max": 120}, "email": {"type": "string", "semantic_type": "email"},
        "iban": {"type": "string", "semantic_type": "iban"}, "when": {"type": "date", "min": "2024-01-01"}, "dec": {"type": "decimal"},
    }, "constraints": [{"type": "unique", "columns": ["id"]}]})
    schema, report = to_json_schema(c)
    props = schema["properties"]
    assert props["id"]["type"] == "string" and props["age"]["type"] == ["integer", "null"] and props["age"]["maximum"] == 120
    assert props["email"]["format"] == "email" and props["when"]["format"] == "date" and schema["required"][0] == "id"
    text = " ".join(report)
    assert "'unique'" in text and "iban" in text and "date/time" in text and "decimal" in text and "dataset-level" in text and "Severity" in text
    json.dumps(schema)


def test_json_schema_import_round_trip_and_unsupported_keywords():
    schema = {"type": "object", "title": "t", "required": ["a"], "properties": {
        "a": {"type": "string", "minLength": 2, "pattern": "^x", "format": "email"},
        "b": {"type": ["integer", "null"], "minimum": 0, "maximum": 5},
        "c": {"enum": ["u", "v"]}, "d": {"type": "array"}, "e": {"type": "string", "format": "hostname", "oneOf": []}}}
    contract, report = from_json_schema(schema)
    assert contract.columns["a"].constraints == {"type": "string", "nullable": False, "pattern": "(?s:.*)(?:^x)(?s:.*)", "min_length": 2, "semantic_type": "email"}
    assert contract.columns["b"].constraints == {"type": "integer", "min": 0, "max": 5} and not contract.columns["b"].required
    assert contract.columns["c"].constraints == {"allowed": ["u", "v"]}
    joined = " ".join(report)
    assert "type 'array'" in joined and "hostname" in joined and "oneOf" in joined
    assert contract.validate([{"a": "xy@e.com", "b": 3, "c": "u"}]).valid
    with pytest.raises(ValueError):
        from_json_schema({"type": "array"})
    exported, _ = to_json_schema(contract)
    again, _ = from_json_schema(exported)
    assert again.columns["b"].constraints == contract.columns["b"].constraints


def test_json_schema_pattern_semantics_are_preserved_in_both_directions():
    schema = {"type": "object", "properties": {"code": {"type": "string", "pattern": "[0-9]{3}"}}}  # search semantics
    imported, report = from_json_schema(schema)
    assert imported.validate([{"code": "ab123cd"}]).valid and not imported.validate([{"code": "ab12cd"}]).valid
    assert any("search semantics" in r for r in report)
    ours = Contract.from_dict({"dataset": "d", "columns": {"code": {"pattern": "[0-9]{3}"}}})  # whole-value semantics
    assert not ours.validate([{"code": "ab123cd"}]).valid
    exported, notes = to_json_schema(ours)
    assert exported["properties"]["code"]["pattern"] == "^(?:[0-9]{3})$" and any("anchored" in n for n in notes)
