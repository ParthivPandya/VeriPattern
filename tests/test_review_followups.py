"""Follow-ups to the independent review: F-H2 (contracts with unapproved constraints must not look fully checked)."""

from __future__ import annotations

import json

import pytest

import veripattern as vp
from veripattern.contract import Contract

typer_testing = pytest.importorskip("typer.testing")
from veripattern.cli.main import app

runner = typer_testing.CliRunner()

ROWS = [{"id": f"CUS-{i:06d}", "age": 20 + i % 40} for i in range(60)]


def test_proposal_only_contract_is_valid_but_not_fully_enforced():
    contract = vp.contract.infer(ROWS, dataset="d")
    result = contract.validate([{"id": "garbage", "age": -5}])
    assert result.valid is True  # unchanged, documented behaviour
    assert result.status == "valid_with_unenforced_constraints" and not result.fully_enforced
    assert result.unenforced_constraints == len(contract.pending()) > 0
    assert result.to_dict()["status"] == "valid_with_unenforced_constraints"
    assert result.summary["unenforced_constraints"] == result.unenforced_constraints
    assert "not enforced" in result.format()


def test_approving_everything_makes_the_result_fully_enforced():
    contract = vp.contract.infer(ROWS, dataset="d")
    contract.approve_all(by="owner")
    ok = contract.validate(ROWS)
    assert ok.status == "valid" and ok.fully_enforced and ok.unenforced_constraints == 0
    bad = contract.validate([{"id": "garbage", "age": 30}])
    assert bad.status == "invalid" and not bad.valid


def test_include_inferred_still_counts_the_proposals_as_unenforced():
    contract = vp.contract.infer(ROWS, dataset="d")
    result = contract.validate([{"id": "garbage", "age": 30}], include_inferred=True)
    assert result.unenforced_constraints > 0  # checked as warnings, but nobody approved them


def test_require_approved_turns_the_condition_into_an_error():
    contract = vp.contract.infer(ROWS, dataset="d")
    strict = contract.validate(ROWS, require_approved=True)
    assert not strict.valid and strict.status == "invalid"
    assert strict.issues_by_code.get("RULES_NOT_APPROVED") == 1
    contract.approve_all(by="owner")
    assert contract.validate(ROWS, require_approved=True).valid
    partly = vp.contract.infer(ROWS, dataset="d")
    partly.approve("age", by="owner")
    assert not partly.validate(ROWS, require_approved=True).valid  # one column approved, others still pending


def test_results_from_plain_validation_are_unaffected():
    result = vp.validate(ROWS, rules={"age": {"type": "int", "min": 0}})
    assert result.status == "valid" and result.fully_enforced and result.unenforced_constraints == 0


def test_cli_require_approved_flag(tmp_path):
    data = tmp_path / "d.csv"
    data.write_text("id,age\n" + "\n".join(f"{r['id']},{r['age']}" for r in ROWS) + "\n")
    proposal = tmp_path / "c.json"
    proposal.write_text(vp.contract.infer(ROWS, dataset="d").to_json())
    plain = runner.invoke(app, ["dq", "validate", str(data), "--contract", str(proposal), "-f", "json"])
    assert plain.exit_code == 0 and json.loads(plain.stdout)["status"] == "valid_with_unenforced_constraints"
    strict = runner.invoke(app, ["dq", "validate", str(data), "--contract", str(proposal), "--require-approved", "-f", "json"])
    assert strict.exit_code == 1 and json.loads(strict.stdout)["status"] == "invalid"
    approved = Contract.from_json(proposal.read_text())
    approved.approve_all(by="owner")
    proposal.write_text(approved.to_json())
    assert runner.invoke(app, ["dq", "validate", str(data), "--contract", str(proposal), "--require-approved"]).exit_code == 0
