"""CLI: ML readiness and LLM dataset checks."""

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


def rows(seed, n=200, leak=False):
    rng = random.Random(seed)
    out = []
    for i in range(n):
        y = rng.choice([0, 1])
        out.append({"id": f"{seed}-{i}", "x": rng.gauss(y, 1), "z": rng.random(), "label": y, **({"copy": y} if leak else {})})
    return out


def test_ml_check_exit_codes_and_formats(tmp_path):
    good = write_csv(tmp_path / "good.csv", rows(1))
    bad = write_csv(tmp_path / "bad.csv", rows(1, leak=True))
    ok = invoke("ml-check", good, "--target", "label")
    assert ok.exit_code == 0 and "READY" in ok.stdout
    failing = invoke("ml-check", bad, "--target", "label")
    assert failing.exit_code == 1 and "TARGET_COPY" in failing.stdout
    assert invoke("ml-check", bad, "--target", "label", "--fail-on", "critical").exit_code == 1
    assert invoke("ml-check", bad, "--target", "label", "--fail-on", "none").exit_code == 0
    payload = json.loads(invoke("ml-check", bad, "--target", "label", "-f", "json", "--fail-on", "none").stdout)
    assert payload["summary"]["ready"] is False and payload["summary"]["confirmed"] >= 1
    assert invoke("ml-check", good, "--target", "label", "-f", "html").stdout.startswith("<!DOCTYPE html>")
    assert invoke("ml-check", good).exit_code == 2  # classification needs --target
    assert invoke("ml-check", good, "--target", "nope").exit_code == 2
    assert invoke("ml-check", good, "--target", "label", "--task", "clustering").exit_code == 2
    assert invoke("ml-check", tmp_path / "missing.csv", "--target", "label").exit_code == 3


def test_ml_check_split_comparison(tmp_path):
    train = write_csv(tmp_path / "train.csv", rows(1))
    overlap = rows(2)
    overlap[:20] = rows(1)[:20]
    test = write_csv(tmp_path / "test.csv", overlap)
    result = invoke("ml-check", train, "--target", "label", "--test", test, "--id-column", "id")
    assert result.exit_code == 1 and "ENTITY_OVERLAP" in result.stdout and "TRAIN_TEST_OVERLAP" in result.stdout
    clean = write_csv(tmp_path / "clean.csv", rows(3))
    assert invoke("ml-check", train, "--target", "label", "--test", clean, "--id-column", "id").exit_code == 0


def chat_file(path, n=20, secret=False):
    lines = []
    for i in range(n):
        content = f"Please summarise item {i} for me, number {random.Random(i).randint(1, 10**6)}."
        if secret and i == 0:
            content += " My email is jane.doe@example.com"
        lines.append(json.dumps({"messages": [{"role": "user", "content": content}, {"role": "assistant", "content": f"Summary of item {i}: all good."}]}))
    path.write_text("\n".join(lines), encoding="utf-8")
    return path


def test_llm_check(tmp_path):
    data = chat_file(tmp_path / "train.jsonl")
    ok = invoke("llm-check", data, "--format", "chat")
    assert ok.exit_code == 0 and "OK" in ok.stdout
    broken = tmp_path / "broken.jsonl"
    broken.write_text(data.read_text(encoding="utf-8") + '\n{"messages": []}\n{not json}\n', encoding="utf-8")
    failing = invoke("llm-check", broken)
    assert failing.exit_code == 1 and "LLM_INVALID_JSON" in failing.stdout and "LLM_NO_MESSAGES" in failing.stdout
    assert invoke("llm-check", broken, "--fail-on", "none").exit_code == 0
    pii = chat_file(tmp_path / "pii.jsonl", secret=True)
    warn = invoke("llm-check", pii, "-f", "json", "--fail-on", "warning")
    assert warn.exit_code == 1 and "jane.doe" not in warn.stdout and "LLM_POSSIBLE_PII" in warn.stdout
    assert invoke("llm-check", pii).exit_code == 0  # PII is a warning; default gate is error
    assert invoke("llm-check", data, "--format", "nonsense").exit_code == 2
    assert invoke("llm-check", tmp_path / "missing.jsonl").exit_code == 3
    assert invoke("llm-check", data, "--split", "oops").exit_code == 2


def test_llm_check_splits_metadata_and_tokens(tmp_path):
    train = chat_file(tmp_path / "train.jsonl")
    leaked = tmp_path / "test.jsonl"
    leaked.write_text("\n".join(train.read_text(encoding="utf-8").splitlines()[:3]), encoding="utf-8")
    result = invoke("llm-check", train, "--split", f"test={leaked}")
    assert result.exit_code == 1 and "LLM_SPLIT_OVERLAP" in result.stdout
    meta = invoke("llm-check", train, "--require-metadata", "license", "--fail-on", "warning")
    assert meta.exit_code == 1 and "LLM_MISSING_LICENSE" in meta.stdout
    tokens = invoke("llm-check", train, "--max-tokens", "5", "--fail-on", "warning")
    assert tokens.exit_code == 1 and "LLM_CONTEXT_OVERFLOW" in tokens.stdout and "estimated" in tokens.stdout
    assert invoke("llm-check", train, "--no-near-duplicates", "-f", "html").stdout.startswith("<!DOCTYPE html>")
