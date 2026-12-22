"""Versioned record formats for generative-AI datasets and their per-record validators.

Only structure is checked here. Nothing in this module judges whether an answer is *correct* or *good*.
"""

from __future__ import annotations

import json
import re
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import Any

from veripattern.core.exceptions import ConfigurationError

ROLES = ("system", "user", "assistant", "tool")
_ROLE_ALIASES = {"human": "user", "gpt": "assistant", "model": "assistant", "function": "tool"}


@dataclass(frozen=True)
class Finding:
    code: str
    severity: str
    message: str
    field: str | None = None


@dataclass(frozen=True)
class FormatSpec:
    """A named, versioned record format. ``fields`` maps canonical names to accepted record keys (first match wins)."""

    name: str
    version: str
    description: str
    required: tuple[str, ...]
    optional: tuple[str, ...] = ()
    fields: Mapping[str, tuple[str, ...]] = field(default_factory=dict)
    list_fields: tuple[str, ...] = ()
    prompt_fields: tuple[str, ...] = ()
    completion_fields: tuple[str, ...] = ()
    label_field: str | None = None
    validator: Callable[[Mapping[str, Any], FormatSpec, dict[str, str], list[Finding]], None] | None = None

    @property
    def key(self) -> str:
        return f"{self.name}@{self.version}"


def _simple(name: str, description: str, required: tuple[str, ...], aliases: Mapping[str, tuple[str, ...]], *, optional: tuple[str, ...] = (), list_fields: tuple[str, ...] = (), prompt: tuple[str, ...] = (), completion: tuple[str, ...] = (), label: str | None = None) -> FormatSpec:  # fmt: skip
    return FormatSpec(name, "1", description, required, optional, aliases, list_fields, prompt, completion, label)


FORMATS: dict[str, FormatSpec] = {}


def register_format(spec: FormatSpec, *, replace: bool = False) -> FormatSpec:
    """Register a custom format (e.g. a new version of an existing one under the same name)."""
    if spec.name in FORMATS and not replace and FORMATS[spec.name].version == spec.version:
        raise ConfigurationError(f"Format {spec.key!r} is already registered; bump the version or pass replace=True.")
    FORMATS[spec.name] = spec
    return spec


def get_format(name: str | FormatSpec) -> FormatSpec:
    if isinstance(name, FormatSpec):
        return name
    base = name.split("@")[0]
    spec = FORMATS.get(base)
    if spec is None:
        raise ConfigurationError(f"Unknown format {name!r}. Available: {sorted(FORMATS)}.")
    if "@" in name and name.split("@", 1)[1] != spec.version:
        raise ConfigurationError(f"Format {base!r} is registered at version {spec.version!r}, not {name.split('@', 1)[1]!r}.")
    return spec


def resolve(record: Mapping[str, Any], spec: FormatSpec, overrides: Mapping[str, str] | None = None) -> dict[str, str]:
    """Map canonical field names to the keys actually present in ``record``."""
    out: dict[str, str] = {}
    for canon in (*spec.required, *spec.optional):
        candidates = ((overrides or {}).get(canon),) if overrides and overrides.get(canon) else spec.fields.get(canon, (canon,))
        for key in candidates:
            if key is not None and key in record:
                out[canon] = key
                break
    return out


# format-specific validators ----------------------------------------------------------------------------------------------------
def _text(value: Any) -> str | None:
    return value if isinstance(value, str) else None


def _check_text_fields(record: Mapping[str, Any], spec: FormatSpec, found: dict[str, str], out: list[Finding]) -> None:
    for canon in spec.required:
        key = found.get(canon)
        if key is None:
            alias = spec.fields.get(canon, (canon,))
            out.append(Finding("LLM_MISSING_FIELD", "error", f"Required field {canon!r} is missing (accepted keys: {', '.join(alias)}).", canon))
            continue
        value = record[key]
        if canon in spec.list_fields:
            if not isinstance(value, list):
                out.append(Finding("LLM_FIELD_TYPE", "error", f"Field {key!r} must be a list, got {type(value).__name__}.", key))
            elif not value:
                out.append(Finding("LLM_EMPTY_FIELD", "error", f"Field {key!r} is an empty list.", key))
            elif not all(isinstance(v, str) and v.strip() for v in value):
                out.append(Finding("LLM_EMPTY_FIELD", "warning", f"Field {key!r} contains empty or non-text items.", key))
        elif value is None:
            out.append(Finding("LLM_EMPTY_FIELD", "error", f"Field {key!r} is null.", key))
        elif not isinstance(value, str):
            out.append(Finding("LLM_FIELD_TYPE", "error", f"Field {key!r} must be text, got {type(value).__name__}.", key))
        elif not value.strip():
            out.append(Finding("LLM_EMPTY_FIELD", "error", f"Field {key!r} is empty.", key))


def _preference(record: Mapping[str, Any], spec: FormatSpec, found: dict[str, str], out: list[Finding]) -> None:
    _check_text_fields(record, spec, found, out)
    c, r = found.get("chosen"), found.get("rejected")
    if c and r and isinstance(record[c], str) and record[c].strip() == str(record[r]).strip():
        out.append(Finding("LLM_IDENTICAL_PREFERENCE", "error", "The chosen and rejected responses are identical.", c))


def _classification(record: Mapping[str, Any], spec: FormatSpec, found: dict[str, str], out: list[Finding]) -> None:
    _check_text_fields(record, spec, found, out)


def normalize_role(role: Any) -> Any:
    return _ROLE_ALIASES.get(role.lower(), role.lower()) if isinstance(role, str) else role


def messages_of(record: Mapping[str, Any], found: Mapping[str, str]) -> list[Any] | None:
    """The record's messages, converting ShareGPT-style ``conversations`` (from/value) when present."""
    key = found.get("messages")
    if key is None:
        return None
    raw = record[key]
    if not isinstance(raw, list):
        return None
    if key == "conversations":
        return [{"role": normalize_role(m.get("from")), "content": m.get("value")} if isinstance(m, Mapping) else m for m in raw]
    return raw


def _validate_tools(record: Mapping[str, Any], out: list[Finding]) -> dict[str, dict[str, Any]]:
    defs: dict[str, dict[str, Any]] = {}
    tools = record.get("tools")
    if tools is None:
        return defs
    if not isinstance(tools, list):
        out.append(Finding("LLM_BAD_TOOL_DEFINITION", "error", "'tools' must be a list.", "tools"))
        return defs
    for i, tool in enumerate(tools):
        fn = tool.get("function") if isinstance(tool, Mapping) else None
        if not isinstance(fn, Mapping) or not isinstance(fn.get("name"), str) or not fn["name"]:
            out.append(Finding("LLM_BAD_TOOL_DEFINITION", "error", f"tools[{i}] needs a function with a non-empty name.", f"tools[{i}]"))
            continue
        defs[fn["name"]] = fn.get("parameters") if isinstance(fn.get("parameters"), Mapping) else {}
    return defs


_JSON_TYPES = {"string": str, "integer": int, "number": (int, float), "boolean": bool, "array": list, "object": dict}


def _check_arguments(name: str, args: Mapping[str, Any], schema: Mapping[str, Any], idx: str, out: list[Finding]) -> None:
    for req in schema.get("required", []) or []:
        if req not in args:
            out.append(Finding("LLM_BAD_TOOL_ARGUMENTS", "error", f"Tool call {name!r} is missing required argument {req!r}.", idx))
    props = schema.get("properties", {}) or {}
    for key, value in args.items():
        spec = props.get(key)
        if spec is None:
            if props:
                out.append(Finding("LLM_BAD_TOOL_ARGUMENTS", "warning", f"Tool call {name!r} passes undeclared argument {key!r}.", idx))
            continue
        expected = _JSON_TYPES.get(spec.get("type")) if isinstance(spec, Mapping) else None
        if expected is not None and (not isinstance(value, expected) or (expected is not bool and isinstance(value, bool) and spec.get("type") != "boolean")):
            out.append(Finding("LLM_BAD_TOOL_ARGUMENTS", "error", f"Argument {key!r} of {name!r} should be {spec.get('type')}.", idx))
        if isinstance(spec, Mapping) and "enum" in spec and value not in spec["enum"]:
            out.append(Finding("LLM_BAD_TOOL_ARGUMENTS", "error", f"Argument {key!r} of {name!r} is not one of the allowed values.", idx))


def _chat(record: Mapping[str, Any], spec: FormatSpec, found: dict[str, str], out: list[Finding], *, tools: bool = False) -> None:
    if "messages" not in found:
        out.append(Finding("LLM_NO_MESSAGES", "error", "The record has no 'messages' (or 'conversations') list.", "messages"))
        return
    msgs = messages_of(record, found)
    if msgs is None:
        out.append(Finding("LLM_FIELD_TYPE", "error", "'messages' must be a list of message objects.", found["messages"]))
        return
    if not msgs:
        out.append(Finding("LLM_NO_MESSAGES", "error", "The conversation has no messages.", "messages"))
        return
    defs = _validate_tools(record, out) if tools else {}
    pending: dict[str, int] = {}
    seen_ids: set[str] = set()
    prev: str | None = None
    saw_assistant = False
    first_non_system_checked = False
    for i, m in enumerate(msgs):
        loc = f"messages[{i}]"
        if not isinstance(m, Mapping):
            out.append(Finding("LLM_FIELD_TYPE", "error", f"{loc} must be an object with role and content.", loc))
            continue
        role = normalize_role(m.get("role"))
        if role not in ROLES:
            out.append(Finding("LLM_BAD_ROLE", "error", f"{loc} has unsupported role {m.get('role')!r} (use {', '.join(ROLES)}).", loc))
            continue
        content = m.get("content")
        calls = m.get("tool_calls")
        if role == "system" and i != 0:
            out.append(Finding("LLM_ROLE_ORDER", "warning", f"{loc}: a system message appears after the conversation started.", loc))
        if role != "system" and not first_non_system_checked:
            first_non_system_checked = True
            if role != "user":
                out.append(Finding("LLM_ROLE_ORDER", "warning", f"{loc}: the first non-system message is {role!r}, expected 'user'.", loc))
        if role in {"user", "assistant"} and prev == role:
            out.append(Finding("LLM_ROLE_ORDER", "warning", f"{loc}: two consecutive {role!r} messages.", loc))
        if role == "assistant":
            saw_assistant = True
            has_calls = isinstance(calls, list) and bool(calls)
            if content is None and not has_calls:
                out.append(Finding("LLM_EMPTY_MESSAGE", "error", f"{loc}: assistant message has neither content nor tool_calls.", loc))
            elif isinstance(content, str) and not content.strip() and not has_calls:
                out.append(Finding("LLM_EMPTY_MESSAGE", "error", f"{loc}: empty assistant response.", loc))
        elif not isinstance(content, str) or not content.strip():
            out.append(Finding("LLM_EMPTY_MESSAGE", "error", f"{loc}: {role} message has empty or non-text content.", loc))
        if content is not None and not isinstance(content, str) and role != "assistant":
            out.append(Finding("LLM_FIELD_TYPE", "error", f"{loc}: content must be text.", loc))
        if calls is not None:
            if role == "assistant":
                _tool_calls(calls, loc, defs, tools, i, pending, seen_ids, out)
            else:
                out.append(Finding("LLM_BAD_TOOL_CALL", "error", f"{loc}: only assistant messages may carry tool_calls.", loc))
        if role == "tool":
            cid = m.get("tool_call_id")
            if not isinstance(cid, str) or not cid:
                out.append(Finding("LLM_BAD_TOOL_CALL", "error", f"{loc}: tool message needs a tool_call_id.", loc))
            elif cid not in seen_ids:
                out.append(Finding("LLM_BAD_TOOL_CALL", "error", f"{loc}: tool_call_id does not match an earlier tool call.", loc))
            else:
                pending.pop(cid, None)
        prev = role if role in {"user", "assistant"} else prev
    for cid in pending:
        out.append(Finding("LLM_MISSING_TOOL_RESULT", "warning", f"Tool call {cid!r} has no matching tool message.", "messages"))
    if not saw_assistant:
        out.append(Finding("LLM_NO_ASSISTANT", "error", "The conversation contains no assistant message to learn from.", "messages"))
    elif normalize_role(msgs[-1].get("role") if isinstance(msgs[-1], Mapping) else None) != "assistant":
        out.append(Finding("LLM_NO_ASSISTANT", "warning", "The conversation does not end with an assistant message.", "messages"))


def _tool_calls(calls: Any, loc: str, defs: dict[str, dict[str, Any]], tools_mode: bool, msg_index: int, pending: dict[str, int], seen: set[str], out: list[Finding]) -> None:
    if not isinstance(calls, list) or not calls:
        out.append(Finding("LLM_BAD_TOOL_CALL", "error", f"{loc}.tool_calls must be a non-empty list.", loc))
        return
    for j, call in enumerate(calls):
        where = f"{loc}.tool_calls[{j}]"
        fn = call.get("function") if isinstance(call, Mapping) else None
        if not isinstance(fn, Mapping) or not isinstance(fn.get("name"), str) or not fn["name"]:
            out.append(Finding("LLM_BAD_TOOL_CALL", "error", f"{where} needs function.name.", where))
            continue
        cid = call.get("id")
        if isinstance(cid, str) and cid:
            if cid in seen:
                out.append(Finding("LLM_BAD_TOOL_CALL", "error", f"{where}: duplicate tool call id.", where))
            seen.add(cid)
            pending[cid] = msg_index
        elif tools_mode:
            out.append(Finding("LLM_BAD_TOOL_CALL", "warning", f"{where} has no id, so results cannot be matched.", where))
        raw = fn.get("arguments")
        args: Any = raw
        if isinstance(raw, str):
            try:
                args = json.loads(raw)
            except json.JSONDecodeError as exc:
                out.append(Finding("LLM_BAD_TOOL_ARGUMENTS", "error", f"{where}: arguments are not valid JSON ({exc.msg}).", where))
                continue
        if not isinstance(args, Mapping):
            out.append(Finding("LLM_BAD_TOOL_ARGUMENTS", "error", f"{where}: arguments must be a JSON object.", where))
            continue
        if defs:
            if fn["name"] not in defs:
                out.append(Finding("LLM_UNKNOWN_TOOL", "error", f"{where} calls {fn['name']!r}, which is not in the record's tools.", where))
            else:
                _check_arguments(fn["name"], args, defs[fn["name"]], where, out)


def _tool_format(record: Mapping[str, Any], spec: FormatSpec, found: dict[str, str], out: list[Finding]) -> None:
    _chat(record, spec, found, out, tools=True)
    msgs = messages_of(record, found) or []
    if not any(isinstance(m, Mapping) and m.get("tool_calls") for m in msgs):
        out.append(Finding("LLM_BAD_TOOL_CALL", "error", "A tool_call example must contain at least one assistant tool call.", "messages"))
    if "tools" not in record:
        out.append(Finding("LLM_BAD_TOOL_DEFINITION", "warning", "The record defines no 'tools'; calls cannot be checked against a schema.", "tools"))


def _chat_validator(record: Mapping[str, Any], spec: FormatSpec, found: dict[str, str], out: list[Finding]) -> None:
    _chat(record, spec, found, out)


_MSG_ALIASES = {"messages": ("messages", "conversations")}

for _spec in (
    FormatSpec("chat", "1", "Chat conversations: {'messages': [{'role','content'}, ...]} (OpenAI style; ShareGPT 'conversations' accepted)", ("messages",), (), _MSG_ALIASES, validator=_chat_validator),
    _simple("instruction", "Instruction-response: instruction (+ optional input) and output", ("instruction", "output"), {"instruction": ("instruction", "prompt"), "output": ("output", "response", "completion")}, optional=("input",), prompt=("instruction", "input"), completion=("output",)),
    _simple("prompt_completion", "Prompt-completion pairs", ("prompt", "completion"), {"prompt": ("prompt", "input"), "completion": ("completion", "output", "response")}, prompt=("prompt",), completion=("completion",)),
    _simple("qa", "Question-answer pairs", ("question", "answer"), {"question": ("question", "query"), "answer": ("answer", "response")}, prompt=("question",), completion=("answer",)),
    FormatSpec("preference", "1", "Preference pairs: prompt, chosen, rejected", ("prompt", "chosen", "rejected"), (), {}, (), ("prompt",), ("chosen",), None, _preference),
    FormatSpec("classification", "1", "Text classification: text and label", ("text", "label"), (), {"text": ("text", "sentence", "input"), "label": ("label", "class", "category")}, (), ("text",), (), "label", _classification),
    _simple("retrieval", "Retrieval pairs: query and a list of positive documents", ("query", "positives"), {"query": ("query", "question"), "positives": ("positives", "positive", "documents", "passages")}, list_fields=("positives",), prompt=("query",)),
    _simple("rag", "RAG evaluation: question, retrieved contexts and (optionally) a reference answer", ("question", "contexts"), {"question": ("question", "query"), "contexts": ("contexts", "context", "retrieved_contexts"), "answer": ("answer", "response"), "ground_truth": ("ground_truth", "reference")}, optional=("answer", "ground_truth"), list_fields=("contexts",), prompt=("question",), completion=("answer",)),
    FormatSpec("tool_call", "1", "Chat with structured tool calls and tool definitions", ("messages",), (), _MSG_ALIASES, validator=_tool_format),
):
    FORMATS[_spec.name] = _spec


def validate_record(record: Any, spec: FormatSpec, overrides: Mapping[str, str] | None = None) -> list[Finding]:
    if not isinstance(record, Mapping):
        return [Finding("LLM_NOT_AN_OBJECT", "error", f"Each record must be a JSON object, got {type(record).__name__}.")]
    found = resolve(record, spec, overrides)
    out: list[Finding] = []
    (spec.validator or _check_text_fields)(record, spec, found, out)
    return out


_FENCE = re.compile(r"^```[a-zA-Z0-9_+-]*\s*\n?(.*?)\n?```\s*$", re.DOTALL)


def strip_fence(text: str) -> str:
    m = _FENCE.match(text.strip())
    return m.group(1) if m else text.strip()
