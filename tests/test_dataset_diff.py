"""F17 - dataset diff."""

from __future__ import annotations

import json
import random

import pytest

import veripattern as vp
from veripattern.core.exceptions import ConfigurationError

typer_testing = pytest.importorskip("typer.testing")
from veripattern.cli.main import app

runner = typer_testing.CliRunner()


def _customers(n: int, seed: int = 0) -> list[dict]:
    rng = random.Random(seed)
    return [{"customer_id": f"CUS-{i:06d}", "name": f"name{i}", "age": 20 + i % 50, "plan": rng.choice(["free", "pro"])} for i in range(n)]


def test_rows_added_removed_and_modified_are_counted_by_key():
    a = _customers(100)
    b = [dict(r) for r in a[10:]]  # 10 removed
    b += [{"customer_id": f"CUS-{i:06d}", "name": f"new{i}", "age": 30, "plan": "free"} for i in range(100, 115)]  # 15 added
    for r in b[:7]:
        r["plan"] = "enterprise"  # 7 modified
    b[3]["age"] = 99  # one of them changes two columns
    d = vp.diff(a, b, key="customer_id")
    assert (d.rows_added, d.rows_removed, d.rows_modified, d.rows_unchanged) == (15, 10, 7, 100 - 10 - 7)
    assert d.modified_by_column == {"plan": 7, "age": 1}
    assert d.rows_a == 100 and d.rows_b == 105 and not d.identical and not d.has_breaking


def test_schema_changes_are_classified():
    a = _customers(60)
    b = [{k: v for k, v in r.items() if k != "plan"} | {"country": "US"} for r in a]
    d = vp.diff(a, b, key="customer_id")
    assert d.columns_removed == ["plan"] and d.columns_added == ["country"]
    assert d.has_breaking and d.breaking_changes[0] == {"column": "plan", "kind": "column_removed", "explanation": "Column 'plan' no longer exists; consumers that read it will fail."}


def test_type_pattern_and_null_changes_are_detected_with_severity():
    a = _customers(200)
    b = [dict(r) for r in a]
    for i, r in enumerate(b):
        r["customer_id"] = f"CUSTOMER-{i}"  # the id format changed completely
        r["age"] = f"{r['age']}.5"  # integer -> float
        r["name"] = None if i < 40 else r["name"]  # a complete column gained 20 % nulls
    d = vp.diff(a, [dict(r) for r in b], columns=["age", "name", "customer_id"])
    by_kind = {(c.column, c.kind): c for c in d.changes}
    assert by_kind[("age", "type_change")].severity == "potentially_breaking"  # int -> float widening
    assert by_kind[("name", "null_rate_change")].severity == "potentially_breaking"
    pattern = by_kind[("customer_id", "pattern_change")]
    assert pattern.severity == "breaking" and pattern.evidence["previous_format_share_in_new"] == 0.0
    assert d.summary["pattern_changes"] == 1 and d.summary["breaking_changes"] == 1 and d.summary["potentially_breaking_changes"] == 2


def test_incompatible_type_change_is_breaking_and_a_new_generalisation_is_not_a_pattern_change():
    a = [{"id": f"ID-{i:04d}", "v": i} for i in range(80)]
    b = [{"id": f"ID-{i:04d}", "v": f"value-{i}"} for i in range(80)]
    d = vp.diff(a, b, key="id")
    assert [c.severity for c in d.changes if c.kind == "type_change"] == ["breaking"]
    wider = vp.diff([{"id": f"ID-{i:04d}"} for i in range(80)], [{"id": f"ID-{i:05d}"} for i in range(80)])
    assert wider.pattern_changes and wider.pattern_changes[0].severity == "breaking"  # 4-digit ids no longer match 5-digit ids
    same = vp.diff([{"id": f"ID-{i:04d}"} for i in range(80)], [{"id": f"ID-{i:04d}"} for i in range(5, 85)])
    assert not same.pattern_changes


def test_without_a_key_rows_are_compared_as_multisets_and_modified_is_unknown():
    a, b = _customers(50), _customers(50)
    b[0]["plan"] = "changed"
    d = vp.diff(a, b)
    assert d.rows_modified is None and (d.rows_added, d.rows_removed, d.rows_unchanged) == (1, 1, 49)
    assert any("No key" in n for n in d.notes) and "n/a" in d.format()
    dup = vp.diff([{"a": 1}, {"a": 1}, {"a": 2}], [{"a": 1}, {"a": 2}, {"a": 2}])
    assert (dup.rows_added, dup.rows_removed, dup.rows_unchanged) == (1, 1, 2)  # multiset semantics respect duplicates


def test_identical_datasets_and_values_that_differ_only_in_representation():
    a = _customers(40)
    assert vp.diff(a, [dict(r) for r in a], key="customer_id").identical
    typed = vp.diff([{"k": 1, "v": 1.0}, {"k": 2, "v": None}], [{"k": "1", "v": "1"}, {"k": "2", "v": float("nan")}], key="k")
    assert typed.rows_modified == 0 and typed.rows_unchanged == 2  # 1 == 1.0 == "1", missing == missing
    leading = vp.diff([{"k": 1, "v": "007"}], [{"k": 1, "v": 7}], key="k")
    assert leading.rows_modified == 1  # text is never reinterpreted as a number


def test_duplicate_and_missing_keys_are_reported_not_hidden():
    a = [{"k": "a", "v": 1}, {"k": "a", "v": 2}, {"k": None, "v": 3}, {"k": "b", "v": 4}]
    b = [{"k": "a", "v": 1}, {"k": "b", "v": 4}, {"k": None, "v": 9}]
    d = vp.diff(a, b, key="k")
    assert d.duplicate_keys_a == 1 and d.unkeyed_rows_a == 1 and d.unkeyed_rows_b == 1
    assert len(d.warnings) == 2 and (d.rows_added, d.rows_removed) == (1, 1)


def test_composite_keys_and_argument_errors():
    a = [{"x": 1, "y": "a", "v": 1}, {"x": 1, "y": "b", "v": 2}]
    b = [{"x": 1, "y": "a", "v": 1}, {"x": 1, "y": "b", "v": 3}]
    d = vp.diff(a, b, key=["x", "y"])
    assert d.rows_modified == 1 and d.rows_unchanged == 1
    with pytest.raises(ConfigurationError, match="exist in B but not in A"):
        vp.diff([{"x": 1, "v": 1}], a, key=["x", "y"])
    with pytest.raises(ConfigurationError, match="not present in both"):
        vp.diff(a, b, key=["x", "nope"])
    with pytest.raises(ConfigurationError, match="exist in A but not in B"):
        vp.diff(a, [{"x": 1, "v": 1}], key=["x", "y"])
    with pytest.raises(ConfigurationError):
        vp.diff(a, b, key="")
    with pytest.raises(ConfigurationError, match="not present in either"):
        vp.diff(a, b, columns=["nope"])
    with pytest.raises(ConfigurationError, match="must be included"):
        vp.diff(a, b, key="x", columns=["v"])


def test_output_is_redacted_by_default_and_shows_the_requested_table(tmp_path):
    a = [{"k": f"SECRET-{i}", "v": i} for i in range(30)]
    b = [{"k": f"SECRET-{i}", "v": i + (1 if i < 3 else 0)} for i in range(5, 35)]
    d = vp.diff(a, b, key="k")
    text = d.format()
    assert "Dataset Changes" in text and "Rows added" in text and "Breaking changes" in text and "SECRET" not in text
    assert "SECRET" not in d.to_json() and "SECRET" not in d.to_markdown()
    assert "SECRET" in d.to_json(include_values=True) and "examples" in d.to_dict(include_values=True)
    assert "examples" not in d.to_dict()
    assert json.loads(d.to_json())["summary"]["rows_added"] == d.rows_added
    assert "| Rows added |" in d.to_markdown() and "DatasetDiff(" in repr(d)


def test_files_pandas_and_sampling_note(tmp_path):
    pd = pytest.importorskip("pandas")
    a = pd.DataFrame(_customers(300))
    b = a.copy()
    b.loc[0, "plan"] = "x"
    d = vp.diff(a, b, key="customer_id", sample=100)
    assert d.rows_modified == 1 and any("sample of 100" in n for n in d.notes)
    pa, pb = tmp_path / "a.csv", tmp_path / "b.csv"
    a.to_csv(pa, index=False)
    b.to_csv(pb, index=False)
    assert vp.diff(pa, pb, key="customer_id").rows_modified == 1
    assert vp.diff(str(pa), str(pb), key="customer_id", patterns=False).changes == []


def test_cli_diff_text_json_and_exit_codes(tmp_path):
    a = _customers(60)
    b = [{k: v for k, v in r.items() if k != "plan"} for r in a] + [{"customer_id": "CUS-999999", "name": "z", "age": 1}]
    pa, pb = tmp_path / "a.jsonl", tmp_path / "b.jsonl"
    pa.write_text("\n".join(json.dumps(r) for r in a))
    pb.write_text("\n".join(json.dumps(r) for r in b))
    text = runner.invoke(app, ["diff", str(pa), str(pb), "--key", "customer_id"])
    assert text.exit_code == 0 and "Dataset Changes" in text.stdout and "Columns removed" in text.stdout
    gated = runner.invoke(app, ["diff", str(pa), str(pb), "--key", "customer_id", "--fail-on-breaking", "-f", "json"])
    assert gated.exit_code == 1 and json.loads(gated.stdout)["summary"]["breaking_changes"] == 1
    same = runner.invoke(app, ["dq", "diff", str(pa), str(pa), "--key", "customer_id", "--fail-on-breaking"])
    assert same.exit_code == 0
    assert runner.invoke(app, ["diff", str(pa), str(tmp_path / "nope.csv")]).exit_code == 3
    assert runner.invoke(app, ["diff", str(pa), str(pb), "--key", "missing"]).exit_code == 2
