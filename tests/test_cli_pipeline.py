"""CLI: fingerprint, drift, contract and report commands."""

from __future__ import annotations

import csv
import json
import random

import pytest

typer_testing = pytest.importorskip("typer.testing")
from veripattern.cli.main import app

runner = typer_testing.CliRunner()


def invoke(*args):
    return runner.invoke(app, [str(a) for a in args])


def write_csv(path, rows):
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return path


def make_rows(n=200, seed=0, prefix="CUS"):
    rng = random.Random(seed)
    return [{"customer_id": f"{prefix}-{i:06d}", "age": rng.randint(18, 67), "country": rng.choice(["US", "IN", "DE"])} for i in range(n)]


@pytest.fixture
def base_csv(tmp_path):
    return write_csv(tmp_path / "base.csv", make_rows())


@pytest.fixture
def new_csv(tmp_path):
    return write_csv(tmp_path / "new.csv", make_rows(seed=1, prefix="CUSTOMER"))


def test_fingerprint_command_outputs_json_without_raw_values(base_csv, tmp_path):
    result = invoke("fingerprint", base_csv)
    assert result.exit_code == 0
    data = json.loads(result.stdout)
    assert data["format"] == "veripattern.fingerprint" and data["n_rows"] == 200
    assert "CUS-000001" not in result.stdout
    out = tmp_path / "base.vpf"
    assert invoke("fingerprint", base_csv, "-o", out, "--privacy", "structure", "-q").exit_code == 0
    assert json.loads(out.read_text(encoding="utf-8"))["config"]["privacy"] == "structure"
    assert "Fingerprint" in invoke("fingerprint", base_csv, "-f", "text").stdout
    assert invoke("fingerprint", base_csv, "--privacy", "public").exit_code == 2


def test_compare_detects_pattern_drift_and_gates_exit_code(base_csv, new_csv, tmp_path):
    vpf = tmp_path / "base.vpf"
    invoke("fingerprint", base_csv, "-o", vpf, "-q")
    result = invoke("dq", "compare", vpf, new_csv)
    assert result.exit_code == 1 and "pattern_drift" in result.stdout and "customer_id" in result.stdout
    assert invoke("dq", "compare", vpf, new_csv, "--fail-on", "none").exit_code == 0
    accepted = invoke("dq", "compare", vpf, new_csv, "--accept", "customer_id:*")
    assert accepted.exit_code == 0 and "[accepted]" in accepted.stdout
    payload = json.loads(invoke("dq", "compare", base_csv, new_csv, "-f", "json", "--fail-on", "none").stdout)
    assert payload["summary"]["drifted"] is True and "disclaimer" in payload
    clean = invoke("dq", "compare", base_csv, base_csv)
    assert clean.exit_code == 0 and "(none)" in clean.stdout
    assert invoke("dq", "compare", base_csv, tmp_path / "missing.csv").exit_code == 3
    assert invoke("dq", "compare", base_csv, new_csv, "--fail-on", "urgent").exit_code == 2
    html = invoke("dq", "compare", base_csv, new_csv, "-f", "html", "--fail-on", "none").stdout
    assert html.startswith("<!DOCTYPE html>")


def test_contract_lifecycle_through_the_cli(base_csv, tmp_path):
    contract = tmp_path / "contract.json"
    result = invoke("contract", "infer", base_csv, "-o", contract)
    assert result.exit_code == 0 and "awaiting approval" in result.stderr
    draft = json.loads(contract.read_text(encoding="utf-8"))
    assert draft["dataset"] == "base" and draft["columns"]["age"]["inferred"]["max"] == 67 and "type" not in draft["columns"]["age"]
    unapproved = invoke("dq", "validate", base_csv, "--contract", contract)
    assert unapproved.exit_code == 0 and "RULES_NOT_APPROVED" in unapproved.stdout
    assert invoke("contract", "approve", contract, "--by", "alice", "--column", "age", "--key", "type", "--key", "min", "--key", "max", "-q").exit_code == 0
    approved = json.loads(contract.read_text(encoding="utf-8"))
    assert approved["columns"]["age"]["max"] == 67 and approved["approvals"][0]["approved_by"] == "alice"
    bad = write_csv(tmp_path / "bad.csv", [{"customer_id": "x", "age": 200, "country": "US"}])
    failing = invoke("contract", "validate", bad, "--contract", contract)
    assert failing.exit_code == 1 and "ABOVE_MAXIMUM" in failing.stdout
    as_json = json.loads(invoke("dq", "validate", bad, "--contract", contract, "-f", "json", "--fail-on", "critical").stdout)
    assert as_json["valid"] is False and "200" not in json.dumps(as_json)  # values redacted
    assert invoke("dq", "validate", bad, "--contract", contract, "--fail-on", "none").exit_code == 0
    assert invoke("dq", "validate", base_csv, "--contract", contract, "--chunk-size", "50").exit_code == 0
    assert invoke("contract", "approve", contract, "--by", "alice", "--column", "nope").exit_code == 2


def test_validate_error_handling(base_csv, tmp_path):
    assert invoke("dq", "validate", base_csv, "--contract", tmp_path / "nope.json").exit_code == 3
    assert invoke("dq", "validate", tmp_path / "nope.csv", "--contract", tmp_path / "nope.json").exit_code == 3
    broken = tmp_path / "broken.json"
    broken.write_text(json.dumps({"dataset": "d", "columns": {"a": {"typ": "string"}}}), encoding="utf-8")
    result = invoke("dq", "validate", base_csv, "--contract", broken)
    assert result.exit_code == 2 and "Did you mean 'type'" in result.stderr and "columns.a.typ" in result.stderr
    assert invoke("dq", "validate", base_csv).exit_code == 2  # --contract is required


def test_contract_diff_and_json_schema(tmp_path):
    old = tmp_path / "old.json"
    new = tmp_path / "new.json"
    old.write_text(json.dumps({"dataset": "d", "version": 1, "columns": {"a": {"type": "string", "nullable": False}, "b": {"type": "integer"}}}), encoding="utf-8")
    new.write_text(json.dumps({"dataset": "d", "version": 2, "columns": {"a": {"type": "string", "nullable": True}}}), encoding="utf-8")
    diff = invoke("contract", "diff", old, new)
    assert diff.exit_code == 0 and "BREAKING" in diff.stdout
    assert invoke("contract", "diff", old, new, "--fail-on-breaking").exit_code == 1
    assert json.loads(invoke("contract", "diff", old, new, "-f", "json").stdout)["counts"]["breaking"] == 2
    assert invoke("contract", "diff", old, old, "--fail-on-breaking").exit_code == 0
    schema = invoke("contract", "json-schema", old)
    assert schema.exit_code == 0 and json.loads(schema.stdout)["properties"]["a"]["type"] == "string"
    assert "Severity levels" in schema.stderr  # lossy translations are surfaced, not hidden


def test_contract_yaml_round_trip_through_the_cli(base_csv, tmp_path):
    pytest.importorskip("yaml")
    path = tmp_path / "c.yaml"
    assert invoke("contract", "infer", base_csv, "-o", path, "-q").exit_code == 0
    assert invoke("contract", "approve", path, "--by", "bob", "-q").exit_code == 0
    assert invoke("contract", "validate", base_csv, "--contract", path).exit_code == 0
    stdout_yaml = invoke("contract", "infer", base_csv).stdout
    assert stdout_yaml.startswith("contract_format: 1")


def test_report_command_formats_and_gating(base_csv, new_csv, tmp_path):
    contract = tmp_path / "c.json"
    invoke("contract", "infer", base_csv, "-o", contract, "-q")
    invoke("contract", "approve", contract, "--by", "x", "-q")
    html = invoke("report", base_csv, "--format", "html", "--contract", contract, "--baseline", new_csv)
    assert html.exit_code == 0 and html.stdout.startswith("<!DOCTYPE html>")
    assert "Validation" in html.stdout and "Drift" in html.stdout and "Data profile" in html.stdout and "<script" not in html.stdout
    out = tmp_path / "r.html"
    assert invoke("report", base_csv, "-f", "html", "-o", out, "-q").exit_code == 0 and out.exists()
    payload = json.loads(invoke("report", base_csv, "-f", "json", "--contract", contract).stdout)
    assert payload["validation"]["valid"] is True and payload["drift"] is None
    assert invoke("report", new_csv, "--contract", contract, "--fail-on", "error").exit_code == 1
    assert "# Data profile" in invoke("report", base_csv, "-f", "markdown").stdout
    assert invoke("report", tmp_path / "missing.csv").exit_code == 3
