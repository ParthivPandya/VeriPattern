"""F09 - LLM / generative-AI dataset validation, on synthetic data."""

from __future__ import annotations

import json
import random

import pytest

import veripattern as vp
from veripattern.core.exceptions import ConfigurationError, UnsupportedInputError
from veripattern.llm import FormatSpec, LLMConfig, detect_pii, register_format, validate_dataset
from veripattern.llm.formats import FORMATS, get_format

TOPICS = ["gardening", "astronomy", "cooking", "chess", "photography", "cycling", "origami", "geology", "sailing", "poetry"]


def chat_records(n=60, seed=0):
    rng = random.Random(seed)
    out = []
    for i in range(n):
        topic = rng.choice(TOPICS)
        out.append({"messages": [
            {"role": "system", "content": "You are a concise assistant."},
            {"role": "user", "content": f"Question {i}: give me tip number {rng.randint(1, 10 ** 6)} about {topic} for a beginner."},
            {"role": "assistant", "content": f"For {topic}, start with small steps and keep notes; example {i}: practise {rng.randint(10, 99)} minutes a day."},
        ]})
    return out


def codes(report):
    return {i.code for i in report.issues}


def issue(report, code):
    return next(i for i in report.issues if i.code == code)


def test_clean_chat_dataset_passes_and_reports_statistics():
    report = vp.llm.validate_dataset(chat_records(), format="chat")
    assert report.valid and report.stats["records"] == 60 and report.stats["valid_records"] == 60
    assert report.stats["token_count_method"] == "estimated (characters / 4)"
    assert report.stats["chars"]["p95"] >= report.stats["chars"]["p50"] > 0
    assert report.summary["errors"] == 0 and "OK" in report.format()
    assert not codes(report) - {"LLM_DUPLICATE_PROMPT", "LLM_DUPLICATE_COMPLETION"}


def test_chat_structure_errors():
    recs = [
        {"messages": []},
        {"msgs": []},
        {"messages": "hello"},
        {"messages": [{"role": "narrator", "content": "x"}, {"role": "assistant", "content": "y"}]},
        {"messages": [{"role": "user", "content": ""}, {"role": "assistant", "content": "ok"}]},
        {"messages": [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "   "}]},
        {"messages": [{"role": "user", "content": "hi"}, {"role": "user", "content": "again"}, {"role": "assistant", "content": "ok"}]},
        {"messages": [{"role": "user", "content": "hi"}]},
        {"messages": [{"role": "assistant", "content": "I speak first"}, {"role": "user", "content": "hm"}]},
        {"messages": [{"role": "user", "content": "hi"}, {"role": "system", "content": "late system"}, {"role": "assistant", "content": "ok"}]},
        {"messages": ["not an object"]},
        [1, 2],
    ]
    report = validate_dataset(recs, "chat", near_duplicates=False)
    by_row = {}
    for i in report.issues:
        by_row.setdefault(i.row, set()).add(i.code)
    assert by_row[0] == {"LLM_NO_MESSAGES"} and by_row[1] == {"LLM_NO_MESSAGES"} and "LLM_FIELD_TYPE" in by_row[2]
    assert "LLM_BAD_ROLE" in by_row[3] and "LLM_EMPTY_MESSAGE" in by_row[4] and "LLM_EMPTY_MESSAGE" in by_row[5]
    assert "LLM_ROLE_ORDER" in by_row[6] and by_row[6].isdisjoint({"LLM_NO_ASSISTANT"})
    assert "LLM_NO_ASSISTANT" in by_row[7] and issue(report, "LLM_NO_ASSISTANT").severity.value in {"error", "warning"}
    assert "LLM_ROLE_ORDER" in by_row[8] and "LLM_ROLE_ORDER" in by_row[9]
    assert "LLM_FIELD_TYPE" in by_row[10] and "LLM_NOT_AN_OBJECT" in by_row[11]
    assert not report.valid and report.stats["invalid_records"] >= 8


def test_sharegpt_style_conversations_are_normalised():
    recs = [{"conversations": [{"from": "human", "value": f"hello there number {i}"}, {"from": "gpt", "value": f"hi, this is answer {i}"}]} for i in range(5)]
    assert validate_dataset(recs, "chat", near_duplicates=False).valid


def test_instruction_prompt_completion_qa_formats_with_aliases():
    instr = [{"instruction": f"Summarise item {i}", "input": "text", "output": f"Summary {i}"} for i in range(6)]
    assert validate_dataset(instr, "instruction").valid
    assert validate_dataset([{"prompt": f"p{i}", "response": f"r {i}"} for i in range(4)], "instruction").valid  # aliases: prompt -> instruction, response -> output
    bad = validate_dataset([{"instruction": "x"}, {"instruction": "", "output": "y"}, {"instruction": "x", "output": None}, {"instruction": 5, "output": "y"}], "instruction")
    assert {i.code for i in bad.issues} >= {"LLM_MISSING_FIELD", "LLM_EMPTY_FIELD", "LLM_FIELD_TYPE"}
    assert validate_dataset([{"prompt": "p", "completion": "c"}], "prompt_completion").valid
    assert validate_dataset([{"question": "q?", "answer": "a"}], "qa").valid
    assert validate_dataset([{"q": "q?", "a": "a"}], "qa", fields={"question": "q", "answer": "a"}).valid
    assert not validate_dataset([{"q": "q?", "a": "a"}], "qa").valid


def test_preference_classification_retrieval_and_rag_formats():
    assert validate_dataset([{"prompt": "p", "chosen": "good", "rejected": "bad"}], "preference").valid
    same = validate_dataset([{"prompt": "p", "chosen": "same", "rejected": "same "}], "preference")
    assert issue(same, "LLM_IDENTICAL_PREFERENCE").severity.value == "error"
    labelled = validate_dataset([{"text": f"sample {i}", "label": "pos" if i % 2 else "neg"} for i in range(20)] + [{"text": "odd one", "label": "rare"}], "classification")
    assert labelled.stats["labels"]["pos"] == 10 and issue(labelled, "LLM_RARE_LABEL").evidence["labels"] == ["rare"]
    assert validate_dataset([{"query": "q", "positives": ["doc a", "doc b"]}], "retrieval").valid
    assert codes(validate_dataset([{"query": "q", "positives": []}, {"query": "q", "positives": "doc"}], "retrieval")) >= {"LLM_EMPTY_FIELD", "LLM_FIELD_TYPE"}
    assert validate_dataset([{"question": "q", "contexts": ["c1"], "answer": "a", "ground_truth": "g"}], "rag").valid
    assert "LLM_EMPTY_FIELD" in codes(validate_dataset([{"question": "q", "contexts": ["", "c"]}], "rag"))


TOOLS = [{"type": "function", "function": {"name": "get_weather", "parameters": {"type": "object", "required": ["city"], "properties": {"city": {"type": "string"}, "days": {"type": "integer"}, "unit": {"type": "string", "enum": ["c", "f"]}}}}}]


def tool_record(args='{"city": "Oslo", "days": 2}', name="get_weather", tool_id="call_1", with_result=True):
    msgs = [{"role": "user", "content": "Weather in Oslo?"}, {"role": "assistant", "content": None, "tool_calls": [{"id": tool_id, "type": "function", "function": {"name": name, "arguments": args}}]}]
    if with_result:
        msgs += [{"role": "tool", "tool_call_id": tool_id, "content": "sunny"}, {"role": "assistant", "content": "It is sunny in Oslo."}]
    return {"tools": TOOLS, "messages": msgs}


def test_tool_call_format():
    assert validate_dataset([tool_record()], "tool_call").valid
    cases = {
        "bad_json": tool_record(args="{city: Oslo}"), "missing_arg": tool_record(args='{"days": 2}'), "bad_type": tool_record(args='{"city": "Oslo", "days": "two"}'),
        "bad_enum": tool_record(args='{"city": "Oslo", "unit": "k"}'), "unknown_tool": tool_record(name="get_stock"), "no_result": tool_record(with_result=False),
        "undeclared": tool_record(args='{"city": "Oslo", "colour": 1}'), "list_args": tool_record(args="[1]"),
    }
    expected = {"bad_json": "LLM_BAD_TOOL_ARGUMENTS", "missing_arg": "LLM_BAD_TOOL_ARGUMENTS", "bad_type": "LLM_BAD_TOOL_ARGUMENTS", "bad_enum": "LLM_BAD_TOOL_ARGUMENTS",
                "unknown_tool": "LLM_UNKNOWN_TOOL", "no_result": "LLM_MISSING_TOOL_RESULT", "undeclared": "LLM_BAD_TOOL_ARGUMENTS", "list_args": "LLM_BAD_TOOL_ARGUMENTS"}
    for label, rec in cases.items():
        assert expected[label] in codes(validate_dataset([rec], "tool_call")), label
    wrong_id = tool_record()
    wrong_id["messages"][2]["tool_call_id"] = "other"
    assert "LLM_BAD_TOOL_CALL" in codes(validate_dataset([wrong_id], "tool_call"))
    no_calls = {"tools": TOOLS, "messages": [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "hello"}]}
    assert "LLM_BAD_TOOL_CALL" in codes(validate_dataset([no_calls], "tool_call"))
    assert "LLM_BAD_TOOL_DEFINITION" in codes(validate_dataset([{"tools": [{"nope": 1}], "messages": tool_record()["messages"]}], "tool_call"))
    assert "LLM_BAD_TOOL_CALL" in codes(validate_dataset([{"messages": [{"role": "user", "content": "x", "tool_calls": [{"function": {"name": "f", "arguments": "{}"}}]}, {"role": "assistant", "content": "y"}]}], "chat"))


def test_exact_and_near_duplicates_and_conflicts():
    base = chat_records(40)
    recs = base + [json.loads(json.dumps(base[0])), json.loads(json.dumps(base[1]))]
    recs[-1]["messages"][2]["content"] = "  " + recs[-1]["messages"][2]["content"].upper()  # same text after normalisation
    report = validate_dataset(recs, "chat")
    dup = issue(report, "LLM_DUPLICATE_RECORD")
    assert dup.evidence["count"] == 2 and report.stats["duplicates"]["record"] == 2
    near_base = chat_records(30, seed=4)
    near = json.loads(json.dumps(near_base[0]))
    near["messages"][2]["content"] += " Thanks!"
    report = validate_dataset(near_base + [near], "chat")
    pair = issue(report, "LLM_NEAR_DUPLICATE")
    assert pair.evidence["pairs"] == 1 and report.stats["near_duplicate_pairs"] == 1
    assert "LLM_NEAR_DUPLICATE" not in codes(validate_dataset(near_base + [near], "chat", near_duplicates=False))
    qa = [{"question": "What is 2+2?", "answer": "4"}, {"question": "what is  2+2? ", "answer": "5"}, {"question": "other", "answer": "x"}]
    conflicts = validate_dataset(qa, "qa")
    assert issue(conflicts, "LLM_CONFLICTING_ANSWERS").evidence["count"] == 1 and conflicts.stats["duplicates"]["prompt"] == 1


def test_near_duplicate_detection_scales_and_can_be_skipped():
    rng = random.Random(1)
    words = [f"w{n}" for n in range(500)]
    recs = [{"prompt": " ".join(rng.choices(words, k=40)), "completion": " ".join(rng.choices(words, k=20))} for _ in range(300)]
    assert "LLM_NEAR_DUPLICATE" not in codes(validate_dataset(recs, "prompt_completion"))
    skipped = validate_dataset(recs, "prompt_completion", max_near_dup_records=100)
    assert "LLM_NEAR_DUPLICATE_SKIPPED" in codes(skipped) and skipped.stats["near_duplicates_skipped"]


def test_repetition_formatting_and_structured_output():
    loop = "the same words again " * 60
    recs = [
        {"prompt": "p1", "completion": loop}, {"prompt": "p2", "completion": "bad \x00 control"}, {"prompt": "p3", "completion": "caf\u00c3\u00a9 broken"},
        {"prompt": "p4", "completion": "```python\nprint(1)"}, {"prompt": "p5", "completion": '{"a": 1,}'}, {"prompt": "p6", "completion": '```json\n{"a": 1}\n```'}, {"prompt": "p7", "completion": " padded "},
    ]
    report = validate_dataset(recs, "prompt_completion", near_duplicates=False)
    rows = {c: {i.row for i in report.issues if i.code == c} for c in codes(report)}
    assert rows["LLM_EXCESSIVE_REPETITION"] == {0} and {1, 2, 3, 6} <= rows["LLM_FORMATTING"]
    assert rows["LLM_INVALID_STRUCTURED_OUTPUT"] == {4}  # a valid fenced JSON block (row 5) is fine


def test_token_counts_exact_versus_estimated_and_context_overflow():
    recs = [{"prompt": "word " * 50, "completion": "ok"}, {"prompt": "short", "completion": "ok"}]
    est = validate_dataset(recs, "prompt_completion", max_tokens=20)
    overflow = issue(est, "LLM_CONTEXT_OVERFLOW")
    assert overflow.severity.value == "warning" and overflow.row == 0 and "estimated" in overflow.evidence["method"]
    exact = validate_dataset(recs, "prompt_completion", max_tokens=20, tokenizer=lambda text: len(text.split()))
    assert issue(exact, "LLM_CONTEXT_OVERFLOW").severity.value == "error" and exact.stats["token_count_method"] == "exact (user-supplied counter)"
    assert not exact.valid

    class FakeTokenizer:
        def encode(self, text):
            return list(text)

    assert validate_dataset(recs, "prompt_completion", tokenizer=FakeTokenizer()).stats["token_count_method"] == "exact (tokenizer.encode)"
    with pytest.raises(ConfigurationError):
        validate_dataset(recs, "prompt_completion", tokenizer=42)


def test_pii_detection_is_heuristic_and_never_echoes_values():
    text = "Contact jane.doe@example.com or +1 415-555-0132, SSN 123-45-6789, card 4111 1111 1111 1111, server 192.168.1.10, key AKIAABCDEFGHIJKLMNOP."
    found = detect_pii(text)
    assert set(found) == {"email", "phone", "us_ssn", "payment_card", "ipv4", "secret_or_key"}
    assert not detect_pii("order 4111 1111 1111 1112 and version 1.2.3.4.5 and 000-12-3456")  # Luhn failure, invalid SSN/IP shapes
    recs = [{"prompt": text, "completion": "ok"}, {"prompt": "clean", "completion": "fine"}]
    report = validate_dataset(recs, "prompt_completion")
    payload = report.to_json()
    for secret in ("jane.doe", "4111", "123-45-6789", "AKIA", "192.168"):
        assert secret not in payload and secret not in report.format() and secret not in report.to_html()
    pii_codes = [i for i in report.issues if i.code == "LLM_POSSIBLE_PII"]
    assert {i.evidence["type"] for i in pii_codes} == set(found) and all(i.severity.value == "warning" for i in pii_codes)
    assert "LLM_POSSIBLE_PII" not in codes(validate_dataset(recs, "prompt_completion", check_pii=False))


def test_scripts_and_language_indicators_are_labelled_as_indicators():
    recs = [{"prompt": f"English question number {i} about travel", "completion": f"English answer number {i} about trains"} for i in range(30)]
    recs += [{"prompt": "Это вопрос на русском языке про поезда", "completion": "Это ответ на русском языке про вокзалы"} for _ in range(3)]
    recs += [{"prompt": "How do I say thank you in Japanese please", "completion": "ありがとうございます、どういたしまして、さようなら"}]
    report = validate_dataset(recs, "prompt_completion", near_duplicates=False)
    mixed = issue(report, "LLM_MIXED_SCRIPTS")
    assert "not language identification" in mixed.message and mixed.evidence["scripts"]["Latin"] >= 30
    assert issue(report, "LLM_SCRIPT_MISMATCH").evidence["count"] == 1
    assert "LLM_MIXED_SCRIPTS" not in codes(validate_dataset(recs, "prompt_completion", check_scripts=False, near_duplicates=False))


def test_metadata_requirements():
    recs = [{"prompt": f"p{i}", "completion": f"c{i}", "license": "mit" if i < 3 else None, "metadata": {"source": "web"} if i % 2 else {}} for i in range(10)]
    report = validate_dataset(recs, "prompt_completion", require_metadata=("license", "source"), near_duplicates=False)
    assert issue(report, "LLM_MISSING_LICENSE").evidence["count"] == 7 and issue(report, "LLM_MISSING_PROVENANCE").evidence["count"] == 5
    assert report.valid  # missing provenance is a warning, not a structural failure


def test_split_overlap_detection(tmp_path):
    train = chat_records(40, seed=1)
    test = chat_records(10, seed=2)
    test[0] = json.loads(json.dumps(train[3]))
    reused_prompt = json.loads(json.dumps(train[5]))
    reused_prompt["messages"][2]["content"] = "A completely different answer."
    test[1] = reused_prompt
    report = validate_dataset(train, "chat", splits={"test": test})
    overlaps = [i for i in report.issues if i.code == "LLM_SPLIT_OVERLAP"]
    assert {i.severity.value for i in overlaps} >= {"error", "warning"} and report.stats["splits"]["test"]["overlapping_records"] == 1 and not report.valid
    clean = validate_dataset(train, "chat", splits={"test": chat_records(10, seed=9)})
    assert not [i for i in clean.issues if i.code == "LLM_SPLIT_OVERLAP"]
    path = tmp_path / "test.jsonl"
    path.write_text("\n".join(json.dumps(r) for r in test), encoding="utf-8")
    assert validate_dataset(train, "chat", splits={"test": path}).stats["splits"]["test"]["overlapping_records"] == 1


def test_file_formats_and_invalid_lines(tmp_path):
    recs = chat_records(5)
    jsonl = tmp_path / "d.jsonl"
    jsonl.write_text(json.dumps(recs[0]) + "\n\n{broken json\n" + json.dumps(recs[1]) + "\n", encoding="utf-8")
    report = vp.llm.validate_dataset(jsonl, format="chat")
    invalid = issue(report, "LLM_INVALID_JSON")
    assert invalid.row == 2 and "Line 3" in invalid.message and report.stats["invalid_records"] == 1
    (tmp_path / "d.json").write_text(json.dumps({"data": recs}), encoding="utf-8")
    assert validate_dataset(tmp_path / "d.json", "chat").stats["records"] == 5
    import csv

    with open(tmp_path / "d.csv", "w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["messages", "source"])
        for r in recs:
            writer.writerow([json.dumps(r["messages"]), "synthetic"])
    assert validate_dataset(tmp_path / "d.csv", "chat").valid
    pytest.importorskip("pyarrow")
    import pyarrow as pa
    import pyarrow.parquet as pq

    pq.write_table(pa.Table.from_pylist([{"prompt": f"p{i}", "completion": f"c{i}"} for i in range(4)]), tmp_path / "d.parquet")
    assert validate_dataset(tmp_path / "d.parquet", "prompt_completion").stats["records"] == 4
    with pytest.raises(FileNotFoundError):
        validate_dataset(tmp_path / "nope.jsonl", "chat")
    (tmp_path / "bad.json").write_text("{oops", encoding="utf-8")
    with pytest.raises(UnsupportedInputError, match="not valid JSON"):
        validate_dataset(tmp_path / "bad.json", "chat")
    (tmp_path / "x.xml").write_text("<a/>", encoding="utf-8")
    with pytest.raises(UnsupportedInputError, match="Unsupported dataset file type"):
        validate_dataset(tmp_path / "x.xml", "chat")
    with pytest.raises(UnsupportedInputError):
        validate_dataset({"messages": []}, "chat")


def test_dataframe_input_and_empty_datasets():
    pd = pytest.importorskip("pandas")
    frame = pd.DataFrame([{"prompt": "p1", "completion": "c1"}, {"prompt": "p2", "completion": "c2"}])
    assert validate_dataset(frame, "prompt_completion").stats["records"] == 2
    empty = validate_dataset([], "chat")
    assert empty.stats["records"] == 0 and empty.valid and empty.stats["chars"] is None


def test_format_registry_versions_and_custom_formats():
    assert {"chat", "instruction", "prompt_completion", "qa", "preference", "classification", "retrieval", "rag", "tool_call"} <= set(FORMATS)
    assert get_format("chat@1").key == "chat@1"
    with pytest.raises(ConfigurationError, match="version"):
        get_format("chat@9")
    with pytest.raises(ConfigurationError, match="Unknown format"):
        get_format("nope")
    spec = FormatSpec("ticket", "2", "Support tickets", ("subject", "body"), prompt_fields=("subject", "body"))
    try:
        register_format(spec)
        with pytest.raises(ConfigurationError, match="already registered"):
            register_format(spec)
        assert validate_dataset([{"subject": "s", "body": "b"}], "ticket@2").valid
        assert not validate_dataset([{"subject": "s"}], spec).valid
    finally:
        FORMATS.pop("ticket", None)


def test_config_validation_and_reports_contain_no_record_text():
    with pytest.raises(ConfigurationError):
        LLMConfig(near_dup_threshold=0)
    with pytest.raises(ConfigurationError):
        validate_dataset([], "chat", config=LLMConfig(), max_tokens=5)
    recs = chat_records(5)
    recs[2]["messages"][1]["content"] = ""
    report = validate_dataset(recs, "chat")
    blob = report.to_json() + report.format() + report.to_html()
    assert "tip number" not in blob and "beginner" not in blob
    assert json.loads(report.to_json(include_row_examples=False))["issues"][0]["row"] is None
    assert report._repr_html_().startswith("<!DOCTYPE")


def test_no_network_or_model_download_is_attempted(monkeypatch):
    import socket

    def blocked(*args, **kwargs):
        raise AssertionError("network access attempted")

    monkeypatch.setattr(socket, "create_connection", blocked)
    monkeypatch.setattr(socket.socket, "connect", blocked)
    assert validate_dataset(chat_records(10), "chat").valid
