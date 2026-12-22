"""CLI: repair command (dry run by default, explicit approvals, input never overwritten)."""

from __future__ import annotations

import csv
import json

import pytest

typer_testing = pytest.importorskip("typer.testing")
from veripattern.cli.main import app

runner = typer_testing.CliRunner()


def invoke(*args):
    return runner.invoke(app, [str(a) for a in args])


@pytest.fixture
def messy(tmp_path):
    path = tmp_path / "messy.csv"
    path.write_text("id,name,qty,country\n001, Alice ,10,US\n002,Bob,7,us\n003,Carol,3,US\n004,Dave,12,IN\n", encoding="utf-8")
    return path


def read(path):
    with open(path, newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def test_dry_run_is_the_default_and_changes_nothing(messy):
    before = messy.read_text(encoding="utf-8")
    result = invoke("repair", messy)
    assert result.exit_code == 0 and "dry run" in result.stdout and "trim_whitespace:name" in result.stdout
    assert messy.read_text(encoding="utf-8") == before
    payload = json.loads(invoke("repair", messy, "-f", "json").stdout)
    assert payload["dry_run_default"] is True and any(o["id"] == "convert_numeric_strings:qty" for o in payload["operations"])
    assert "Alice" not in json.dumps(payload)  # examples are not included in machine-readable output
    assert invoke("repair", messy, "--dry-run", "--fail-on-suggestions").exit_code == 1


def test_apply_requires_explicit_approval_and_a_separate_output(messy, tmp_path):
    out = tmp_path / "clean.csv"
    assert invoke("repair", messy, "--apply", "-o", out).exit_code == 2  # no --approve
    assert invoke("repair", messy, "--apply", "--approve", "trim_whitespace").exit_code == 2  # no --output
    assert invoke("repair", messy, "--apply", "--approve", "trim_whitespace", "-o", messy).exit_code == 2  # would overwrite the input
    assert invoke("repair", messy, "--approve", "trim_whitespace").exit_code == 2  # --approve without --apply
    assert invoke("repair", messy, "--apply", "--approve", "trim_whitespce", "-o", out).exit_code == 2  # typo is rejected
    assert not out.exists()
    result = invoke("repair", messy, "--apply", "--approve", "trim_whitespace", "--approve", "normalize_category_case:country", "--by", "alice", "-o", out)
    assert result.exit_code == 0 and "trim_whitespace:name(1)" in result.stderr
    rows = read(out)
    assert rows[0]["name"] == "Alice" and rows[1]["country"] == "US" and rows[0]["id"] == "001" and rows[0]["qty"] == "10"
    assert "Alice" not in messy.read_text(encoding="utf-8").replace(" Alice ", "")


def test_reversible_shortcut_and_plan_file_and_review_only_operations(messy, tmp_path):
    out = tmp_path / "clean.jsonl"
    plan_path = tmp_path / "plan.json"
    assert invoke("repair", messy, "--apply", "--approve", "reversible", "-o", out, "--plan", plan_path, "-q").exit_code == 0
    records = [json.loads(line) for line in out.read_text(encoding="utf-8").splitlines()]
    assert records[0]["qty"] == 10 and records[0]["name"] == "Alice" and records[0]["id"] == "001" and records[1]["country"] == "us"
    assert json.loads(plan_path.read_text(encoding="utf-8"))["operations"]
    assert invoke("repair", messy, "--apply", "--approve", "keep_text_identifiers", "-o", tmp_path / "x.csv").exit_code == 2
    assert invoke("repair", messy, "--apply", "--approve", "reversible", "-o", tmp_path / "x.parquet").exit_code == 2
    assert invoke("repair", tmp_path / "missing.csv").exit_code == 3
