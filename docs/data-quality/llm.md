# LLM / generative-AI dataset validation

```python
report = vp.llm.validate_dataset("training.jsonl", format="chat", max_tokens=4096, splits={"test": "test.jsonl"})
report.show(); report.valid; report.stats; report.to_json()
```

Formats (versioned, `name@version`): `chat` (OpenAI-style `messages`; ShareGPT `conversations` accepted), `instruction`, `prompt_completion`, `qa`, `preference` (prompt/chosen/rejected), `classification`, `retrieval`, `rag`, `tool_call` (assistant `tool_calls` + `tools` definitions). Field aliases (`response` for `output`, ...) and `fields={"question": "q"}` overrides are supported; `register_format(FormatSpec(...))` adds custom or newer versions. Inputs: JSONL (bad lines are reported with line numbers and do not stop validation), JSON, CSV/TSV (JSON-in-cell parsed), Parquet, lists, DataFrames. Hugging Face `Dataset` objects: pass `ds.to_list()` (no built-in adapter).

| Check | Codes (examples) |
|---|---|
| Structure | `LLM_INVALID_JSON`, `LLM_MISSING_FIELD`, `LLM_FIELD_TYPE`, `LLM_EMPTY_FIELD`, `LLM_NO_MESSAGES`, `LLM_BAD_ROLE`, `LLM_ROLE_ORDER`, `LLM_EMPTY_MESSAGE`, `LLM_NO_ASSISTANT` |
| Tools | `LLM_BAD_TOOL_CALL`, `LLM_BAD_TOOL_ARGUMENTS` (JSON, required args, types, enums), `LLM_UNKNOWN_TOOL`, `LLM_MISSING_TOOL_RESULT`, `LLM_BAD_TOOL_DEFINITION` |
| Duplicates | `LLM_DUPLICATE_RECORD`, `LLM_DUPLICATE_PROMPT`, `LLM_DUPLICATE_COMPLETION`, `LLM_NEAR_DUPLICATE` (MinHash/LSH, word 3-gram Jaccard >= 0.9), `LLM_CONFLICTING_ANSWERS` |
| Quality indicators | `LLM_EXCESSIVE_REPETITION`, `LLM_FORMATTING` (control characters, mojibake, unbalanced fences), `LLM_INVALID_STRUCTURED_OUTPUT`, `LLM_MIXED_SCRIPTS`/`LLM_SCRIPT_MISMATCH` (Unicode-script indicators, **not language identification**) |
| Size | character and token distributions, `LLM_CONTEXT_OVERFLOW` |
| Splits | `LLM_SPLIT_OVERLAP` (exact copies = error; reused prompts and near-duplicates = warning) |
| Metadata | `LLM_MISSING_LICENSE`, `LLM_MISSING_PROVENANCE` (`require_metadata=("license", "source")`) |
| Privacy | `LLM_POSSIBLE_PII` (email, phone, US SSN, payment card with Luhn, IPv4, API-key/secret patterns) |

**Token counts**: `estimated (characters / 4)` unless you pass `tokenizer=` (a callable text -> int, or any object with `.encode`), then `exact (...)`; overflow is a warning when estimated and an error when exact. No model is downloaded and nothing is sent to a service.

**Privacy**: reports contain row indices, counts and issue codes - never record text; PII detection reports types and counts only. Regex-based PII detection is incomplete (consider Presidio for production redaction).

**Not claimed**: these checks cannot establish factual correctness, answer quality or true language. Semantic checks would be optional, model-dependent and uncertain; none are built in.

CLI: `veripattern llm-check training.jsonl --format chat --max-tokens 4096 --split test=test.jsonl --require-metadata license`.
