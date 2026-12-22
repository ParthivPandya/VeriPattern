"""F10 - data-quality CLI: help, exit codes, JSON/HTML output and stdout/stderr separation."""

from __future__ import annotations

import json
import re

import pytest

typer_testing = pytest.importorskip("typer.testing")
from veripattern.cli.main import app

runner = typer_testing.CliRunner()
_ANSI = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")
# CI runners may force colour and an 80-column terminal, which splits option names like "--target" into styled fragments
_PLAIN_ENV = {"NO_COLOR": "1", "TERM": "dumb", "COLUMNS": "200"}


@pytest.fixture
def csv_file(tmp_path):
    path = tmp_path / "customers.csv"
    rows = ["id,age,email,note"] + [f"CUS-{i:06d},{20 + i % 40},user{i}@example.com,{'x' if i < 10 else ''}" for i in range(1, 61)] + ["CUS-9,,,"]
    path.write_text("\n".join(rows), encoding="utf-8")
    return path


def invoke(*args):
    return runner.invoke(app, [str(a) for a in args], env=_PLAIN_ENV)


def plain(text: str) -> str:
    """Help text without ANSI styling, so substring checks do not depend on the terminal."""
    return _ANSI.sub("", text)


def test_help_lists_new_commands_and_keeps_legacy_ones():
    result = invoke("--help")
    assert result.exit_code == 0
    for name in ("scan", "regex", "patterns", "contract", "dq", "analyze", "audit", "validate", "profile"):
        assert name in result.stdout
    dq = invoke("dq", "--help")
    assert dq.exit_code == 0 and "discover" in dq.stdout and "profile" in dq.stdout


def test_legacy_validate_and_profile_signatures_are_untouched():
    legacy = invoke("validate", "--help")
    assert "independent" in plain(legacy.stdout)
    assert "--mode" not in plain(legacy.stdout)
    assert "--target" in plain(invoke("profile", "--help").stdout)


def test_scan_json_is_clean_machine_readable_stdout(csv_file):
    result = invoke("scan", csv_file, "-f", "json", "--fail-on", "none")
    assert result.exit_code == 0
    payload = json.loads(result.stdout)  # stdout must be JSON only
    assert payload["profile"]["dataset"]["rows"] == 61 and "discovery" in payload
    assert "CUS-000001" not in result.stdout  # no raw values by default


def test_scan_exit_code_follows_fail_on(csv_file):
    assert invoke("scan", csv_file, "--fail-on", "none").exit_code == 0
    gated = invoke("scan", csv_file, "--fail-on", "warning", "--quiet")
    assert gated.exit_code == 1
    assert invoke("scan", csv_file, "--fail-on", "critical").exit_code == 0


def test_missing_file_is_exit_3_and_message_on_stderr(tmp_path):
    result = invoke("scan", tmp_path / "nope.csv")
    assert result.exit_code == 3
    assert "File not found" in result.stderr and result.stdout == ""


def test_unsupported_and_malformed_inputs_are_exit_3(tmp_path):
    odd = tmp_path / "data.bin"
    odd.write_text("x")
    assert invoke("scan", odd).exit_code == 3
    bad = tmp_path / "bad.jsonl"
    bad.write_text('{"a": 1}\nnot json\n')
    result = invoke("dq", "profile", bad)
    assert result.exit_code == 3 and "line 2" in result.stderr


def test_invalid_arguments_and_configuration_are_exit_2(csv_file, tmp_path):
    assert invoke("scan", csv_file, "--fail-on", "sometimes").exit_code == 2
    assert invoke("dq", "profile", csv_file, "--mode", "turbo").exit_code == 2
    assert invoke("scan", csv_file, "--include", "nope").exit_code == 2
    assert invoke("scan", csv_file, "--bogus-flag").exit_code == 2
    cfg = tmp_path / "bad.toml"
    cfg.write_text("fail_onn = 'error'\n")
    result = invoke("scan", csv_file, "--config", cfg)
    assert result.exit_code == 2 and "Unknown option" in result.stderr


def test_config_file_supplies_defaults_and_flags_override(csv_file, tmp_path):
    cfg = tmp_path / "vp.toml"
    cfg.write_text('fail_on = "warning"\noutput_format = "json"\n')
    gated = invoke("scan", csv_file, "--config", cfg)
    assert gated.exit_code == 1 and json.loads(gated.stdout)["profile"]["dataset"]["rows"] == 61
    assert invoke("scan", csv_file, "--config", cfg, "--fail-on", "none").exit_code == 0
    jcfg = tmp_path / "vp.json"
    jcfg.write_text(json.dumps({"veripattern": {"sample": 10}}))
    sampled = invoke("scan", csv_file, "--config", jcfg, "-f", "json", "--fail-on", "none")
    assert json.loads(sampled.stdout)["profile"]["approximate"] is True


def test_include_exclude_and_sample(csv_file):
    out = json.loads(invoke("dq", "discover", csv_file, "-f", "json", "--include", "id").stdout)
    assert list(out["columns"]) == ["id"]
    out = json.loads(invoke("dq", "discover", csv_file, "-f", "json", "--exclude", "id", "--exclude", "email", "--exclude", "note").stdout)
    assert list(out["columns"]) == ["age"]


def test_discover_examples_are_opt_in(csv_file):
    assert "CUS-000001" not in invoke("dq", "discover", csv_file, "-f", "json").stdout
    assert "CUS-000001" in invoke("dq", "discover", csv_file, "-f", "json", "--examples").stdout
    text = invoke("dq", "discover", csv_file).stdout
    assert "Pattern A" in text and "candidate" in text


def test_profile_formats_and_output_file(csv_file, tmp_path):
    out = tmp_path / "p.html"
    result = invoke("dq", "profile", csv_file, "-f", "html", "-o", out)
    assert result.exit_code == 0 and result.stdout == "" and out.read_text(encoding="utf-8").startswith("<!DOCTYPE html>")
    assert "wrote" in result.stderr
    assert invoke("dq", "profile", csv_file, "-f", "html", "-o", out, "--quiet").stderr == ""
    md = invoke("dq", "profile", csv_file, "-f", "markdown").stdout
    assert md.startswith("# Data profile")
    assert json.loads(invoke("dq", "profile", csv_file, "-f", "json", "--mode", "quick").stdout)["mode"] == "quick"


def test_dq_profile_fail_on(csv_file):
    assert invoke("dq", "profile", csv_file, "--fail-on", "warning").exit_code == 1


def test_regex_command(tmp_path):
    examples = tmp_path / "ex.txt"
    examples.write_text("INV-2024-0001\nINV-2025-0234\nINV-2026-0045\n")
    result = invoke("regex", examples)
    assert result.exit_code == 0 and "^INV-[0-9]{4}-[0-9]{4}$" in result.stdout
    as_json = json.loads(invoke("regex", examples, "-f", "json").stdout)
    assert as_json["regex"] == "^INV-[0-9]{4}-[0-9]{4}$"
    negatives = tmp_path / "neg.txt"
    negatives.write_text("INV-2024-0001\n")
    assert invoke("regex", examples, "--negatives", negatives).exit_code == 1
    assert invoke("regex", examples, "--dialect", "cobol").exit_code == 2
    empty = tmp_path / "empty.txt"
    empty.write_text("")
    assert invoke("regex", empty).exit_code == 1
    assert invoke("regex", tmp_path / "missing.txt").exit_code == 3


def test_regex_command_declines_free_text_with_exit_1_and_reason(tmp_path):
    from veripattern.inference.evaluation import DATASETS, make_samples

    ds = next(d for d in DATASETS if d.name == "free_text_sentences")
    path = tmp_path / "text.txt"
    path.write_text("\n".join(make_samples(ds, 120, 0, train=True)) + "\n")
    result = invoke("regex", path, "-f", "json")
    assert result.exit_code == 1
    payload = json.loads(result.stdout)
    assert payload["regex"] is None and payload["reason"] == "unstructured" and payload["status"] == "inconclusive"


def test_patterns_commands():
    listing = invoke("patterns", "list").stdout
    assert "email" in listing and "uuid" in listing
    assert "country_code_alpha2" in invoke("patterns", "list", "--search", "country").stdout
    described = invoke("patterns", "describe", "email")
    assert described.exit_code == 0 and "limitations" in described.stdout
    assert json.loads(invoke("patterns", "describe", "email", "-f", "json").stdout)["name"] == "email"
    missing = invoke("patterns", "describe", "emial")
    assert missing.exit_code == 2 and "Did you mean" in missing.stderr
    assert json.loads(invoke("patterns", "list", "--category", "locale", "-f", "json").stdout)


def test_unexpected_errors_exit_4_without_traceback(monkeypatch, csv_file):
    import veripattern.profiling as pkg

    def boom(*args, **kwargs):
        raise RuntimeError("boom")

    monkeypatch.setattr(pkg, "profile", boom)
    result = invoke("dq", "profile", csv_file)
    assert result.exit_code == 4 and "boom" in result.stderr and "Traceback" not in result.stderr
    verbose = invoke("dq", "profile", csv_file, "--verbose")
    assert verbose.exit_code == 4 and "Traceback" in verbose.stderr
