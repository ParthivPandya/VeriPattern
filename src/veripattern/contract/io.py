"""Contract parsing with precise error locations, and a dependency-free YAML writer.

Reading YAML uses PyYAML's ``safe_load`` (data only; no Python objects, no code execution) and is an optional dependency.
JSON contracts need nothing extra.
"""

from __future__ import annotations

import difflib
import json
import math
import re
from collections.abc import Mapping
from typing import Any

from veripattern.contract.model import (
    COLUMN_META_KEYS,
    CONSTRAINT_KEYS,
    CONTRACT_FORMAT,
    CONTRACT_KEYS,
    CONTRACT_TYPES,
    DATASET_CONSTRAINT_TYPES,
    ColumnContract,
    Contract,
)
from veripattern.core.exceptions import ContractError, OptionalDependencyError
from veripattern.quality.results import Severity

_PLAIN_KEY = re.compile(r"[A-Za-z_][A-Za-z0-9_.-]*")
_YAML_RESERVED = {"true", "false", "null", "yes", "no", "on", "off", "~", "y", "n"}


# YAML ------------------------------------------------------------------------------------------------------------------------
def dump_yaml(data: Any) -> str:
    lines: list[str] = []
    _emit(data, 0, lines)
    return "\n".join(lines) + "\n"


def _scalar(value: Any) -> str:
    if value is None:
        return "null"
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ContractError("non-finite numbers cannot be written to a contract")
        return repr(value)
    return json.dumps(str(value), ensure_ascii=False)  # JSON strings are valid YAML double-quoted scalars


def _key(key: Any) -> str:
    text = str(key)
    return text if _PLAIN_KEY.fullmatch(text) and text.lower() not in _YAML_RESERVED else json.dumps(text, ensure_ascii=False)


def _emit(value: Any, indent: int, lines: list[str]) -> None:
    pad = "  " * indent
    if isinstance(value, Mapping):
        if not value:
            lines.append(pad + "{}")
            return
        for k, v in value.items():
            if isinstance(v, Mapping) and v:
                lines.append(f"{pad}{_key(k)}:")
                _emit(v, indent + 1, lines)
            elif isinstance(v, (list, tuple)) and v:
                lines.append(f"{pad}{_key(k)}:")
                _emit(list(v), indent + 1, lines)
            elif isinstance(v, (Mapping, list, tuple)):
                lines.append(f"{pad}{_key(k)}: {'{}' if isinstance(v, Mapping) else '[]'}")
            else:
                lines.append(f"{pad}{_key(k)}: {_scalar(v)}")
    elif isinstance(value, (list, tuple)):
        for item in value:
            if isinstance(item, Mapping) and item:
                sub: list[str] = []
                _emit(item, indent + 1, sub)
                lines.append(f"{pad}- {sub[0].lstrip()}")
                lines.extend(sub[1:])
            elif isinstance(item, (list, tuple, Mapping)):
                lines.append(f"{pad}- {json.dumps(item, ensure_ascii=False)}")
            else:
                lines.append(f"{pad}- {_scalar(item)}")
    else:
        lines.append(pad + _scalar(value))


def load_yaml(text: str) -> Any:
    try:
        import yaml
    except ImportError as exc:
        raise OptionalDependencyError("PyYAML", "yaml", "reading YAML contracts (JSON contracts work without it)") from exc
    try:
        return yaml.safe_load(text)
    except yaml.YAMLError as exc:
        mark = getattr(exc, "problem_mark", None)
        where = f"line {mark.line + 1}, column {mark.column + 1}" if mark is not None else ""
        raise ContractError(f"invalid YAML: {getattr(exc, 'problem', None) or exc}", where) from exc


# validation ------------------------------------------------------------------------------------------------------------------
class _Problems:
    def __init__(self) -> None:
        self.items: list[tuple[str, str]] = []

    def add(self, location: str, message: str) -> None:
        self.items.append((location, message))

    def raise_if_any(self) -> None:
        if self.items:
            first_loc, first_msg = self.items[0]
            extra = "" if len(self.items) == 1 else f" (and {len(self.items) - 1} more: " + "; ".join(f"{loc}: {msg}" for loc, msg in self.items[1:4]) + ")"
            raise ContractError(first_msg + extra, first_loc)


def _suggest(key: str, allowed: tuple[str, ...]) -> str:
    close = difflib.get_close_matches(key, allowed, n=1)
    return f" Did you mean {close[0]!r}?" if close else f" Allowed keys: {', '.join(allowed)}."


def _is_number(v: Any) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def _check_regex(problems: _Problems, where: str, value: Any) -> None:
    """Contract regexes are untrusted input: reject invalid, over-long and backtracking-prone expressions at load time."""
    from veripattern.quality.regex_safety import unsafe_regex_reason
    from veripattern.quality.rules import MAX_PATTERN_LENGTH

    if not isinstance(value, str):
        problems.add(where, f"a regular expression must be a string, got {type(value).__name__}")
        return
    if len(value) > MAX_PATTERN_LENGTH:
        problems.add(where, f"regular expression is {len(value)} characters; the limit is {MAX_PATTERN_LENGTH}")
        return
    try:
        re.compile(value)
    except re.error as exc:
        problems.add(where, f"invalid regular expression: {exc}")
        return
    hazard = unsafe_regex_reason(value)
    if hazard:
        problems.add(where, f"unsafe regular expression: it {hazard}")


def _check_constraints(loc: str, spec: Mapping[str, Any], problems: _Problems) -> None:
    for key, value in spec.items():
        here = f"{loc}.{key}"
        if key == "type":
            if value not in CONTRACT_TYPES:
                problems.add(here, f"type must be one of {list(CONTRACT_TYPES)}, got {value!r}")
        elif key in {"nullable", "unique"}:
            if not isinstance(value, bool):
                problems.add(here, f"{key} must be true or false, got {value!r}")
        elif key in {"pattern", "semantic_type", "prefix", "suffix", "charset"}:
            if not isinstance(value, str):
                problems.add(here, f"{key} must be a string, got {type(value).__name__}")
            elif key == "pattern":
                _check_regex(problems, here, value)
            elif key == "semantic_type":
                from veripattern.patterns import get_registry

                if not get_registry().has(value):
                    problems.add(here, f"unknown semantic type {value!r}")
        elif key == "patterns":
            if not isinstance(value, list) or not value or not all(isinstance(p, str) for p in value):
                problems.add(here, "patterns must be a non-empty list of regular expressions")
            else:
                for i, p in enumerate(value):
                    _check_regex(problems, f"{here}[{i}]", p)
        elif key in {"allowed", "forbidden"}:
            if not isinstance(value, list):
                problems.add(here, f"{key} must be a list of values")
        elif key in {"min", "max", "gt", "lt"}:
            if not (_is_number(value) or isinstance(value, str)):
                problems.add(here, f"{key} must be a number or an ISO date/datetime string, got {type(value).__name__}")
        elif key in {"min_length", "max_length", "length"} and (isinstance(value, bool) or not isinstance(value, int) or value < 0):
            problems.add(here, f"{key} must be a non-negative integer, got {value!r}")
    if _is_number(spec.get("min")) and _is_number(spec.get("max")) and spec["min"] > spec["max"]:
        problems.add(f"{loc}.min", f"min ({spec['min']}) exceeds max ({spec['max']})")
    if isinstance(spec.get("min_length"), int) and isinstance(spec.get("max_length"), int) and spec["min_length"] > spec["max_length"]:
        problems.add(f"{loc}.min_length", f"min_length ({spec['min_length']}) exceeds max_length ({spec['max_length']})")
    if "pattern" in spec and "patterns" in spec:
        problems.add(loc, "use either 'pattern' or 'patterns', not both")


def _parse_column(name: str, raw: Any, problems: _Problems) -> ColumnContract:
    loc = f"columns.{name}"
    if raw is None:
        raw = {}
    if not isinstance(raw, Mapping):
        problems.add(loc, f"a column contract must be a mapping, got {type(raw).__name__}")
        return ColumnContract(name)
    allowed = CONSTRAINT_KEYS + COLUMN_META_KEYS
    for key in raw:
        if key not in allowed:
            problems.add(f"{loc}.{key}", f"unknown key {key!r}." + _suggest(str(key), allowed))
    constraints = {k: raw[k] for k in CONSTRAINT_KEYS if k in raw}
    _check_constraints(loc, constraints, problems)
    inferred: dict[str, Any] = {}
    if "inferred" in raw:
        if not isinstance(raw["inferred"], Mapping):
            problems.add(f"{loc}.inferred", "inferred must be a mapping of constraint -> value")
        else:
            for key in raw["inferred"]:
                if key not in CONSTRAINT_KEYS:
                    problems.add(f"{loc}.inferred.{key}", f"unknown constraint {key!r}." + _suggest(str(key), CONSTRAINT_KEYS))
            inferred = {k: raw["inferred"][k] for k in CONSTRAINT_KEYS if k in raw["inferred"]}
            _check_constraints(f"{loc}.inferred", inferred, problems)
    severity = raw.get("severity", "error")
    try:
        Severity.parse(severity)
    except ValueError:
        problems.add(f"{loc}.severity", f"severity must be one of info, warning, error, critical; got {severity!r}")
        severity = "error"
    required = raw.get("required", True)
    if not isinstance(required, bool):
        problems.add(f"{loc}.required", "required must be true or false")
        required = True
    deprecated = raw.get("deprecated")
    if deprecated is True:
        deprecated = {"message": ""}
    elif deprecated is False:
        deprecated = None
    elif deprecated is not None and not isinstance(deprecated, Mapping):
        problems.add(f"{loc}.deprecated", "deprecated must be true/false or a mapping with since/replacement/message")
        deprecated = None
    tags = raw.get("tags", [])
    if not isinstance(tags, list) or not all(isinstance(t, str) for t in tags):
        problems.add(f"{loc}.tags", "tags must be a list of strings")
        tags = []
    for meta in ("description", "owner"):
        if raw.get(meta) is not None and not isinstance(raw[meta], str):
            problems.add(f"{loc}.{meta}", f"{meta} must be a string")
    observed = raw.get("observed", {})
    if not isinstance(observed, Mapping):
        problems.add(f"{loc}.observed", "observed must be a mapping")
        observed = {}
    return ColumnContract(name, constraints, inferred, raw.get("description"), raw.get("owner"), str(severity), required, dict(deprecated) if deprecated else None, list(tags), dict(observed))


def _check_dataset_constraints(items: Any, columns: Mapping[str, ColumnContract], problems: _Problems) -> list[dict[str, Any]]:
    if items is None:
        return []
    if not isinstance(items, list):
        problems.add("constraints", "constraints must be a list")
        return []
    out: list[dict[str, Any]] = []
    for i, item in enumerate(items):
        loc = f"constraints[{i}]"
        if not isinstance(item, Mapping) or item.get("type") not in DATASET_CONSTRAINT_TYPES:
            problems.add(loc, f"each constraint needs a 'type' of {list(DATASET_CONSTRAINT_TYPES)}; custom predicates are not allowed in contract files")
            continue
        kind = item["type"]
        names: list[Any] = []
        if kind in {"unique", "at_least_one"}:
            cols = item.get("columns")
            if not isinstance(cols, list) or not cols:
                problems.add(f"{loc}.columns", "columns must be a non-empty list of column names")
            else:
                names = cols
        elif kind == "compare":
            if item.get("op") not in {"<", "<=", ">", ">=", "==", "!="}:
                problems.add(f"{loc}.op", "op must be one of <, <=, >, >=, ==, !=")
            if "left" not in item or ("right" in item) == ("value" in item):
                problems.add(loc, "compare needs 'left' and exactly one of 'right' (column) or 'value'")
            names = [item.get("left"), item.get("right")] if item.get("right") else [item.get("left")]
        elif kind == "when":
            cond = item.get("if")
            if not isinstance(cond, Mapping) or "column" not in cond or not any(k in cond for k in ("equals", "in", "not_null", "is_null")):
                problems.add(f"{loc}.if", "if needs 'column' and one of equals/in/not_null/is_null")
            else:
                names = [cond["column"]]
            then = item.get("then")
            if not isinstance(then, Mapping) or not then:
                problems.add(f"{loc}.then", "then must map column names to constraints")
            else:
                for col, spec in then.items():
                    if not isinstance(spec, Mapping):
                        problems.add(f"{loc}.then.{col}", "must be a mapping of constraints")
                    else:
                        _check_constraints(f"{loc}.then.{col}", spec, problems)
                        names.append(col)
        for name in names:
            if name is not None and name not in columns:
                problems.add(loc, f"refers to column {name!r} which is not defined under 'columns'")
        out.append(dict(item))
    return out


def contract_from_dict(data: Any) -> Contract:
    problems = _Problems()
    if not isinstance(data, Mapping):
        raise ContractError(f"a contract must be a mapping, got {type(data).__name__}", "<root>")
    for key in data:
        if key not in CONTRACT_KEYS:
            problems.add(str(key), f"unknown top-level key {key!r}." + _suggest(str(key), CONTRACT_KEYS))
    fmt = data.get("contract_format", CONTRACT_FORMAT)
    if fmt != CONTRACT_FORMAT:
        problems.add("contract_format", f"unsupported contract_format {fmt!r}; this library reads format {CONTRACT_FORMAT}")
    dataset = data.get("dataset", "dataset")
    if not isinstance(dataset, str) or not dataset:
        problems.add("dataset", "dataset must be a non-empty string")
        dataset = "dataset"
    version = data.get("version", 1)
    if isinstance(version, bool) or not isinstance(version, (int, str)):
        problems.add("version", "version must be an integer or string")
        version = 1
    raw_cols = data.get("columns")
    if raw_cols is None:
        problems.add("columns", "a contract needs a 'columns' mapping")
        raw_cols = {}
    elif not isinstance(raw_cols, Mapping):
        problems.add("columns", f"columns must be a mapping of column name -> constraints, got {type(raw_cols).__name__}")
        raw_cols = {}
    columns = {str(name): _parse_column(str(name), raw, problems) for name, raw in raw_cols.items()}
    constraints = _check_dataset_constraints(data.get("constraints"), columns, problems)
    metadata = data.get("metadata", {})
    if not isinstance(metadata, Mapping):
        problems.add("metadata", "metadata must be a mapping")
        metadata = {}
    approvals = data.get("approvals", [])
    if not isinstance(approvals, list):
        problems.add("approvals", "approvals must be a list")
        approvals = []
    problems.raise_if_any()
    return Contract(dataset, version, columns, description=data.get("description"), owner=data.get("owner"), metadata=metadata, constraints=constraints, approvals=approvals)
