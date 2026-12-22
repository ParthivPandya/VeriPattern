"""JSON Schema (draft 2020-12) interoperability for the constraints that can be represented faithfully.

Anything that cannot be translated is listed in the returned report instead of being dropped silently.
"""

from __future__ import annotations

import re
from typing import Any

from veripattern.contract.model import ColumnContract, Contract

SCHEMA_URI = "https://json-schema.org/draft/2020-12/schema"
_TYPE_TO_JS = {"string": "string", "integer": "integer", "number": "number", "boolean": "boolean", "date": "string", "datetime": "string", "decimal": "number"}
_FORMAT_TO_SEMANTIC = {"email": "email", "uuid": "uuid", "date": "date_iso", "date-time": "datetime_iso8601", "time": "time_iso", "uri": "url", "ipv4": "ipv4", "ipv6": "ipv6"}
_SEMANTIC_TO_FORMAT = {v: k for k, v in _FORMAT_TO_SEMANTIC.items()}
_SUPPORTED_KEYWORDS = {
    "type", "properties", "required", "pattern", "enum", "minimum", "maximum", "exclusiveMinimum", "exclusiveMaximum", "minLength", "maxLength", "format",
    "description", "title", "$schema", "$id", "deprecated", "additionalProperties", "default", "examples", "const",
}  # fmt: skip


_ANCHORED = re.compile(r"\^[^|]*\$\Z")


def _search_to_fullmatch(pattern: str) -> str:
    """JSON Schema ``pattern`` is an unanchored search; VeriPattern patterns must match the whole value."""
    return pattern if _ANCHORED.match(pattern) else f"(?s:.*)(?:{pattern})(?s:.*)"


def _fullmatch_to_search(pattern: str, report: list[str], name: str) -> str:
    if _ANCHORED.match(pattern):
        return pattern
    report.append(f"{name}: pattern was anchored (^...$) because VeriPattern patterns match the whole value while JSON Schema patterns search.")
    return f"^(?:{pattern})$"


def to_json_schema(contract: Contract) -> tuple[dict[str, Any], list[str]]:
    """Return ``(schema, report)``. The schema describes one *record*; the report lists lossy or unsupported translations."""
    report: list[str] = []
    props: dict[str, Any] = {}
    required: list[str] = []
    for name, col in contract.columns.items():
        props[name] = _column_schema(name, col, report)
        if col.required and not col.deprecated:
            required.append(name)
    schema: dict[str, Any] = {"$schema": SCHEMA_URI, "title": contract.dataset, "type": "object", "properties": props}
    if required:
        schema["required"] = required
    if contract.description:
        schema["description"] = contract.description
    if contract.constraints:
        report.append(f"{len(contract.constraints)} dataset-level constraint(s) (unique/compare/when/at_least_one) are not representable in record-level JSON Schema and were omitted.")
    pending = contract.pending()
    if pending:
        report.append(f"{len(pending)} inferred (unapproved) constraint(s) were not exported.")
    report.append("Severity levels, owners, tags and approvals have no JSON Schema equivalent and were omitted.")
    return schema, report


def _column_schema(name: str, col: ColumnContract, report: list[str]) -> dict[str, Any]:
    c = col.constraints
    out: dict[str, Any] = {}
    js_type = _TYPE_TO_JS.get(c.get("type", ""), None)
    if js_type:
        out["type"] = [js_type, "null"] if c.get("nullable", True) else js_type
    elif c.get("nullable") is False:
        report.append(f"{name}: nullable=false without a type cannot be expressed; add a type.")
    if c.get("type") == "date":
        out["format"] = "date"
    elif c.get("type") == "datetime":
        out["format"] = "date-time"
    elif c.get("type") == "decimal":
        report.append(f"{name}: decimal exported as 'number' (precision semantics are lost).")
    if "pattern" in c:
        out["pattern"] = _fullmatch_to_search(c["pattern"], report, name)
    if "patterns" in c:
        out["anyOf"] = [{"pattern": _fullmatch_to_search(p, report, name)} for p in c["patterns"]]
    if "semantic_type" in c:
        fmt = _SEMANTIC_TO_FORMAT.get(c["semantic_type"])
        if fmt:
            out["format"] = fmt
        else:
            report.append(f"{name}: semantic_type {c['semantic_type']!r} has no JSON Schema format; omitted.")
    if "allowed" in c:
        out["enum"] = list(c["allowed"])
    for key, js in (("min", "minimum"), ("max", "maximum"), ("gt", "exclusiveMinimum"), ("lt", "exclusiveMaximum")):
        if key in c:
            if isinstance(c[key], str):
                report.append(f"{name}: {key} on a date/time value cannot be expressed in JSON Schema; omitted.")
            else:
                out[js] = c[key]
    for key, js in (("min_length", "minLength"), ("max_length", "maxLength")):
        if key in c:
            out[js] = c[key]
    if "length" in c:
        out["minLength"] = out["maxLength"] = c["length"]
    for key in ("unique", "forbidden", "prefix", "suffix", "charset"):
        if key in c:
            report.append(f"{name}: constraint {key!r} is not representable in JSON Schema and was omitted.")
    if col.description:
        out["description"] = col.description
    if col.deprecated:
        out["deprecated"] = True
    return out


def from_json_schema(schema: dict[str, Any], *, dataset: str | None = None) -> tuple[Contract, list[str]]:
    """Import the supported subset of a record-level JSON Schema. Returns ``(contract, report)``.

    Imported constraints are *approved* (a person authored the schema). Unsupported keywords are listed in the report.
    """
    report: list[str] = []
    if schema.get("type") != "object" or not isinstance(schema.get("properties"), dict):
        raise ValueError("Only object schemas with 'properties' can be imported as a contract.")
    for kw in schema:
        if kw not in _SUPPORTED_KEYWORDS:
            report.append(f"top-level keyword {kw!r} is not supported and was ignored.")
    required = set(schema.get("required", []))
    columns: dict[str, ColumnContract] = {}
    for name, prop in schema["properties"].items():
        constraints: dict[str, Any] = {}
        types = prop.get("type")
        nullable = True
        if isinstance(types, list):
            nullable = "null" in types
            types = next((t for t in types if t != "null"), None)
        elif types is not None:
            nullable = False
        fmt = prop.get("format")
        if types == "string" and fmt == "date":
            constraints["type"] = "date"
        elif types == "string" and fmt == "date-time":
            constraints["type"] = "datetime"
        elif types in {"string", "integer", "number", "boolean"}:
            constraints["type"] = types
        elif types is not None:
            report.append(f"{name}: type {types!r} is not supported and was ignored.")
        if types is not None and not nullable:
            constraints["nullable"] = False
        if fmt in _FORMAT_TO_SEMANTIC and fmt not in {"date", "date-time"}:
            constraints["semantic_type"] = _FORMAT_TO_SEMANTIC[fmt]
        elif fmt and fmt not in {"date", "date-time"}:
            report.append(f"{name}: format {fmt!r} is not supported and was ignored.")
        for js, key in (("minimum", "min"), ("maximum", "max"), ("exclusiveMinimum", "gt"), ("exclusiveMaximum", "lt"), ("minLength", "min_length"), ("maxLength", "max_length")):
            if js in prop:
                constraints[key] = prop[js]
        if "pattern" in prop:
            constraints["pattern"] = _search_to_fullmatch(prop["pattern"])
            if constraints["pattern"] != prop["pattern"]:
                report.append(f"{name}: unanchored JSON Schema pattern converted to a whole-value pattern with equivalent search semantics.")
        if "enum" in prop:
            constraints["allowed"] = list(prop["enum"])
        if "anyOf" in prop and all(isinstance(a, dict) and set(a) == {"pattern"} for a in prop["anyOf"]):
            constraints["patterns"] = [_search_to_fullmatch(a["pattern"]) for a in prop["anyOf"]]
        for kw in prop:
            if kw not in _SUPPORTED_KEYWORDS and kw != "anyOf":
                report.append(f"{name}: keyword {kw!r} is not supported and was ignored.")
        columns[name] = ColumnContract(name, constraints, description=prop.get("description"), required=name in required, deprecated={"message": ""} if prop.get("deprecated") else None)
    return Contract(dataset or schema.get("title", "dataset"), 1, columns, description=schema.get("description")), report
