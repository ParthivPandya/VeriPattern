"""The universal validation engine: one implementation for scalars, columns, records, nested JSON and dataframes."""

from __future__ import annotations

import operator
import os
from collections.abc import Callable, Iterable, Mapping
from typing import Any

from veripattern.core.exceptions import ConfigurationError, UnsupportedInputError
from veripattern.quality.results import IssueCode, ResultBuilder, Severity, ValidationIssue, ValidationResult
from veripattern.quality.rules import RULE_KEYS, CompiledRule, Failure, coerce
from veripattern.quality.table import Table, _as_list, _library, iter_csv_chunks, load_table
from veripattern.quality.values import is_empty, is_missing, summarize

_OPS: dict[str, Callable[[Any, Any], bool]] = {
    "<": operator.lt, "<=": operator.le, ">": operator.gt, ">=": operator.ge, "==": operator.eq, "!=": operator.ne,
}  # fmt: skip
_CONSTRAINT_TYPES = {"unique", "compare", "when", "predicate", "at_least_one"}
_SCALAR_TYPES = (str, bytes, int, float, bool)

_DEFAULT_RECOMMENDATIONS = {
    IssueCode.MISSING_COLUMN: "Add the column to the data or mark the rule with required=False.",
    IssueCode.UNEXPECTED_COLUMN: "Remove the column, add a rule for it, or validate with strict=False.",
    IssueCode.NOT_UNIQUE: "Remove or correct the duplicate values.",
    IssueCode.DUPLICATE_COLUMN: "Rename or drop the duplicated column names.",
    IssueCode.CROSS_FIELD_FAILED: "Review the related fields together.",
}


class Validator:
    """Compiled rules that can be applied to one table or to a stream of table chunks."""

    def __init__(
        self,
        rules: Mapping[str, Mapping[str, Any]] | None = None,
        *,
        constraints: Iterable[Mapping[str, Any]] | None = None,
        strict: bool = False,
        fail_fast: bool = False,
        max_issues: int = 1000,
        sample_limit: int = 20,
        include_values: bool = False,
        registry: Any = None,
        source: str = "validation",
    ) -> None:
        self.strict = strict
        self.include_values = include_values
        self.source = source
        self.rules: dict[str, CompiledRule] = {}
        for column, spec in (rules or {}).items():
            if not isinstance(column, str):
                raise ConfigurationError(f"Rule keys must be column names (str), got {type(column).__name__}.")
            self.rules[column] = column_rule(column, spec, registry)
        self.constraints = [_compile_constraint(i, c, registry) for i, c in enumerate(constraints or [])]
        self.builder = ResultBuilder(max_issues=max_issues, sample_limit=sample_limit, fail_fast=fail_fast)
        self.total_rows = 0
        self._unique_seen: dict[Any, dict[Any, int]] = {}
        self._noted_columns: set[str] = set()
        self._structure_checked = False
        for column, rule in self.rules.items():
            for key in rule.rule_keys:
                self.builder.note_rule(f"{column}.{key}")
            if rule.required:
                self.builder.note_rule(f"{column}.required")
        for con in self.constraints:
            self.builder.note_rule(con["id"])

    # ---------------------------------------------------------------------------------------------------------
    def validate_table(self, table: Table, *, row_offset: int = 0) -> None:
        b = self.builder
        if not self._structure_checked:
            self._check_structure(table)
            self._structure_checked = True
        for column, rule in self.rules.items():
            if b.should_stop:
                break
            if not table.has_column(column):
                continue
            self._check_column(table, column, rule, row_offset)
        for con in self.constraints:
            if b.should_stop:
                break
            self._apply_constraint(table, con, row_offset)
        self.total_rows += table.n_rows

    def _check_structure(self, table: Table) -> None:
        b = self.builder
        dup = table.duplicates
        for name in dup:
            b.add(ValidationIssue(IssueCode.DUPLICATE_COLUMN, f"The column name {name!r} appears more than once; only the first occurrence is validated.", Severity.ERROR, "dataset.unique_column_names", name, None, "unique column names", None, _DEFAULT_RECOMMENDATIONS[IssueCode.DUPLICATE_COLUMN], self.source))
        if dup:
            b.note_rule("dataset.unique_column_names")
        for column, rule in self.rules.items():
            if not table.has_column(column) and rule.required:
                b.add(ValidationIssue(IssueCode.MISSING_COLUMN, f"The required column {column!r} is not present.", rule.severity, f"{column}.required", column, None, "column present", {"available_columns": table.columns[:20]}, _DEFAULT_RECOMMENDATIONS[IssueCode.MISSING_COLUMN], self.source))
        if self.strict and self.rules:
            declared_roots = {c.split(".")[0] for c in self.rules} | set(self.rules)
            for name in table.columns:
                if name not in declared_roots:
                    b.note_rule("dataset.no_unexpected_columns")
                    b.add(ValidationIssue(IssueCode.UNEXPECTED_COLUMN, f"The column {name!r} has no rule and strict mode is enabled.", Severity.ERROR, "dataset.no_unexpected_columns", name, None, sorted(self.rules), None, _DEFAULT_RECOMMENDATIONS[IssueCode.UNEXPECTED_COLUMN], self.source))

    def _check_column(self, table: Table, column: str, rule: CompiledRule, offset: int) -> None:
        b = self.builder
        values = table.column(column)
        want_unique = rule.unique
        seen = self._unique_seen.setdefault(column, {}) if want_unique else None
        label = column
        for i, value in enumerate(values):
            row = offset + i
            for failure in rule.check(value, strict=self.strict):
                b.add(self._issue(rule, failure, label, row, value))
            if seen is not None and not is_missing(value):
                key = _hash_key(value)
                first = seen.get(key)
                if first is None:
                    seen[key] = row
                else:
                    b.add(ValidationIssue(IssueCode.NOT_UNIQUE, "The value duplicates an earlier row.", rule.severity, f"{column}.unique", column, row, "unique values", self._actual(value), _DEFAULT_RECOMMENDATIONS[IssueCode.NOT_UNIQUE], self.source, {"first_row": first}))
            if b.should_stop:
                return

    def _issue(self, rule: CompiledRule, failure: Failure, column: str | None, row: int | None, value: Any) -> ValidationIssue:
        evidence = dict(failure.evidence)
        return ValidationIssue(
            code=failure.code, message=failure.message, severity=failure.severity or rule.severity, rule_id=f"{column or 'value'}.{failure.key}",
            column=column, row=row, expected=failure.expected, actual=self._actual(value), recommendation=failure.recommendation or _DEFAULT_RECOMMENDATIONS.get(failure.code),
            source=self.source, evidence=evidence,
        )  # fmt: skip

    def _actual(self, value: Any) -> dict[str, Any]:
        return summarize(value, include_value=self.include_values)

    # constraints --------------------------------------------------------------------------------------------------
    def _apply_constraint(self, table: Table, con: dict[str, Any], offset: int) -> None:
        kind = con["type"]
        cols = con["columns"]
        missing_cols = [c for c in cols if not table.has_column(c)]
        if missing_cols:
            self.builder.add(ValidationIssue(IssueCode.MISSING_COLUMN, f"Constraint {con['id']} needs missing column(s): {', '.join(missing_cols)}.", con["severity"], con["id"], missing_cols[0], None, "column present", None, _DEFAULT_RECOMMENDATIONS[IssueCode.MISSING_COLUMN], self.source))
            return
        if kind == "unique":
            seen = self._unique_seen.setdefault(con["id"], {})
            data = [table.column(c) for c in cols]
            for i in range(table.n_rows):
                tup = tuple(d[i] for d in data)
                if any(is_missing(v) for v in tup):
                    continue
                key = tuple(_hash_key(v) for v in tup)
                row = offset + i
                if key in seen:
                    self.builder.add(self._cross_issue(con, f"The combination of {', '.join(cols)} duplicates row {seen[key]}.", row, IssueCode.NOT_UNIQUE, {"first_row": seen[key]}))
                else:
                    seen[key] = row
                if self.builder.should_stop:
                    return
        elif kind == "at_least_one":
            data = [table.column(c) for c in cols]
            for i in range(table.n_rows):
                if all(is_missing(d[i]) or is_empty(d[i]) for d in data):
                    self.builder.add(self._cross_issue(con, f"At least one of {', '.join(cols)} must have a value.", offset + i, IssueCode.CROSS_FIELD_FAILED))
                    if self.builder.should_stop:
                        return
        elif kind == "compare":
            self._apply_compare(table, con, offset)
        elif kind == "predicate":
            fn = con["fn"]
            data = [table.column(c) for c in cols]
            for i in range(table.n_rows):
                rec = {c: d[i] for c, d in zip(cols, data, strict=True)}
                try:
                    ok = fn(rec)
                except Exception as exc:  # noqa: BLE001 - user predicates may raise anything
                    self.builder.add(self._cross_issue(con, f"The constraint predicate raised {type(exc).__name__}: {exc}", offset + i, IssueCode.RULE_ERROR))
                    continue
                if not isinstance(ok, bool):
                    self.builder.add(self._cross_issue(con, "The constraint predicate must return True or False.", offset + i, IssueCode.RULE_ERROR))
                elif not ok:
                    self.builder.add(self._cross_issue(con, con["message"] or "The record failed the custom constraint.", offset + i, IssueCode.PREDICATE_FAILED))
                if self.builder.should_stop:
                    return
        elif kind == "when":
            self._apply_when(table, con, offset)

    def _cross_issue(self, con: dict[str, Any], message: str, row: int, code: str, evidence: dict[str, Any] | None = None) -> ValidationIssue:
        return ValidationIssue(code, con["message"] or message if code != IssueCode.RULE_ERROR else message, con["severity"], con["id"], con["columns"][0], row, None, None, _DEFAULT_RECOMMENDATIONS.get(code), self.source, evidence or {"columns": list(con["columns"])})

    def _apply_compare(self, table: Table, con: dict[str, Any], offset: int) -> None:
        left = table.column(con["left"])
        right = table.column(con["right"]) if "right" in con and con["right"] is not None else None
        op = _OPS[con["op"]]
        for i in range(table.n_rows):
            a = left[i]
            b = right[i] if right is not None else con["value"]
            if is_missing(a) or is_missing(b):
                continue
            a, b, ok = _align(a, b)
            if not ok:
                self.builder.add(self._cross_issue(con, f"{con['left']} and {con['right'] or con['value']!r} have types that cannot be compared.", offset + i, IssueCode.CROSS_FIELD_FAILED))
            else:
                try:
                    passed = op(a, b)
                except TypeError:
                    self.builder.add(self._cross_issue(con, "Naive and timezone-aware date-times cannot be compared.", offset + i, IssueCode.TIMEZONE_MISMATCH))
                    continue
                if not passed:
                    self.builder.add(self._cross_issue(con, f"Expected {con['left']} {con['op']} {con['right'] or repr(con['value'])}.", offset + i, IssueCode.CROSS_FIELD_FAILED))
            if self.builder.should_stop:
                return

    def _apply_when(self, table: Table, con: dict[str, Any], offset: int) -> None:
        cond = con["if"]
        cond_col = table.column(cond["column"])
        subrules: dict[str, CompiledRule] = con["then_rules"]
        for i in range(table.n_rows):
            if not _condition_holds(cond, cond_col[i]):
                continue
            for column, rule in subrules.items():
                if not table.has_column(column):
                    self.builder.add(ValidationIssue(IssueCode.MISSING_COLUMN, f"Conditional rule {con['id']} needs column {column!r}.", con["severity"], con["id"], column, None, "column present", None, None, self.source))
                    break
                value = table.column(column)[i]
                for failure in rule.check(value, strict=self.strict):
                    issue = self._issue(rule, failure, column, offset + i, value)
                    self.builder.add(
                        ValidationIssue(issue.code, issue.message, con["severity"] if con["severity_set"] else issue.severity, f"{con['id']}.{column}.{failure.key}", column, offset + i, issue.expected, issue.actual, issue.recommendation, self.source, {**issue.evidence, "condition": f"{cond['column']} {_describe_condition(cond)}"})
                    )
                    self.builder.note_rule(f"{con['id']}.{column}.{failure.key}")
            if self.builder.should_stop:
                return

    def finish(self, *, kind: str = "dataset") -> ValidationResult:
        return self.builder.build(total_records=self.total_rows, kind=kind, source=self.source)


# helpers -------------------------------------------------------------------------------------------------------------
def column_rule(column: str, spec: Mapping[str, Any], registry: Any = None) -> CompiledRule:
    if not isinstance(spec, Mapping):
        raise ConfigurationError(f"The rule for column {column!r} must be a dict such as {{'min': 0}}, got {type(spec).__name__}.")
    return CompiledRule(dict(spec), label=column, registry=registry)


def _hash_key(value: Any) -> Any:
    try:
        hash(value)
        return (isinstance(value, bool), value)
    except TypeError:
        return ("unhashable", repr(value))


def _align(a: Any, b: Any) -> tuple[Any, Any, bool]:
    """Bring two values to a common comparable type: numbers, datetimes/dates, or two strings."""
    for kind in ("number", "datetime"):
        ok_a, ca = coerce(a, kind, strict=False)
        ok_b, cb = coerce(b, kind, strict=False)
        if ok_a and ok_b:
            return ca, cb, True
    if isinstance(a, str) and isinstance(b, str):
        return a, b, True
    return a, b, type(a) is type(b)


def _condition_holds(cond: Mapping[str, Any], value: Any) -> bool:
    if "equals" in cond:
        return not is_missing(value) and value == cond["equals"] and isinstance(value, bool) == isinstance(cond["equals"], bool)
    if "in" in cond:
        return not is_missing(value) and any(value == c and isinstance(value, bool) == isinstance(c, bool) for c in cond["in"])
    if cond.get("not_null"):
        return not is_missing(value)
    if cond.get("is_null"):
        return is_missing(value)
    return False


def _describe_condition(cond: Mapping[str, Any]) -> str:
    for key in ("equals", "in"):
        if key in cond:
            return f"{key} {cond[key]!r}"
    return "not_null" if cond.get("not_null") else "is_null"


def _compile_constraint(index: int, raw: Mapping[str, Any], registry: Any) -> dict[str, Any]:
    if not isinstance(raw, Mapping) or raw.get("type") not in _CONSTRAINT_TYPES:
        raise ConfigurationError(f"constraints[{index}] needs a 'type' of {sorted(_CONSTRAINT_TYPES)}.")
    kind = raw["type"]
    con: dict[str, Any] = {
        "type": kind, "id": str(raw.get("id") or f"{kind}[{index}]"), "message": raw.get("message"),
        "severity": Severity.parse(raw.get("severity", "error")), "severity_set": "severity" in raw,
    }  # fmt: skip
    if kind in {"unique", "at_least_one", "predicate"}:
        cols = raw.get("columns")
        if not isinstance(cols, (list, tuple)) or not cols or not all(isinstance(c, str) for c in cols):
            raise ConfigurationError(f"constraints[{index}] ({kind}) needs 'columns': a non-empty list of column names.")
        con["columns"] = list(cols)
        if kind == "predicate":
            if not callable(raw.get("fn")):
                raise ConfigurationError(f"constraints[{index}] (predicate) needs a callable 'fn' taking a dict of the listed columns.")
            con["fn"] = raw["fn"]
    elif kind == "compare":
        op = raw.get("op")
        if op not in _OPS:
            raise ConfigurationError(f"constraints[{index}] (compare) 'op' must be one of {sorted(_OPS)}.")
        if "left" not in raw or ("right" not in raw) == ("value" not in raw):
            raise ConfigurationError(f"constraints[{index}] (compare) needs 'left' and exactly one of 'right' (column) or 'value'.")
        con.update(op=op, left=raw["left"], right=raw.get("right"), value=raw.get("value"))
        con["columns"] = [raw["left"]] + ([raw["right"]] if raw.get("right") else [])
    elif kind == "when":
        cond = raw.get("if")
        then = raw.get("then")
        if not isinstance(cond, Mapping) or "column" not in cond or not any(k in cond for k in ("equals", "in", "not_null", "is_null")):
            raise ConfigurationError(f"constraints[{index}] (when) needs 'if': {{'column': ..., 'equals'|'in'|'not_null'|'is_null': ...}}.")
        if not isinstance(then, Mapping) or not then:
            raise ConfigurationError(f"constraints[{index}] (when) needs 'then': a mapping of column -> rule.")
        con["if"] = dict(cond)
        con["then_rules"] = {c: column_rule(c, spec, registry) for c, spec in then.items()}
        con["columns"] = [cond["column"], *then]
    return con


def _is_rule_spec(rules: Mapping[str, Any]) -> bool:
    return bool(rules) and all(k in RULE_KEYS for k in rules)


def validate(
    data: Any,
    rules: Mapping[str, Any] | None = None,
    *,
    pattern: Any = None,
    constraints: Iterable[Mapping[str, Any]] | None = None,
    strict: bool = False,
    fail_fast: bool = False,
    max_issues: int = 1000,
    sample_limit: int = 20,
    include_values: bool | None = None,
    registry: Any = None,
    **rule_options: Any,
) -> ValidationResult:
    """Validate a value, a collection of values, records, nested JSON or a dataframe.

    * Scalar / list of values: pass rule options as keywords (``pattern=``, ``min=``, ``nullable=False``, ...) or one
      rule dict as ``rules``.
    * Records / dict of columns / DataFrame: pass ``rules={"column": {...}}``; dotted keys (``"user.age"``) reach into
      nested JSON.
    * ``strict=True`` forbids type coercion (``"5"`` is not an int) and unexpected columns.
    * ``include_values`` controls whether offending values appear in issues; it defaults to True only for a single
      scalar and False for collections (privacy by default).

    Raises :class:`~veripattern.core.exceptions.ConfigurationError` for invalid rules rather than guessing.
    """
    if pattern is not None:
        rule_options["pattern"] = pattern
    kind, payload = _classify_input(data, rules, rule_options)
    source = "validation"
    if kind in {"scalar", "column"}:
        spec = _single_spec(rules, rule_options)
        rule = CompiledRule(spec, label="value", registry=registry)
        builder = ResultBuilder(max_issues=max_issues, sample_limit=sample_limit, fail_fast=fail_fast)
        for key in rule.rule_keys:
            builder.note_rule(f"value.{key}")
        show = include_values if include_values is not None else kind == "scalar"
        values = [payload] if kind == "scalar" else payload
        validator = Validator(None, strict=strict, include_values=show, source=source)
        seen: dict[Any, int] = {}
        for i, value in enumerate(values):
            row = None if kind == "scalar" else i
            for failure in rule.check(value, strict=strict):
                builder.add(validator._issue(rule, failure, None, row, value))
            if rule.unique and not is_missing(value):
                key = _hash_key(value)
                if key in seen:
                    builder.add(ValidationIssue(IssueCode.NOT_UNIQUE, "The value duplicates an earlier value.", rule.severity, "value.unique", None, row, "unique values", summarize(value, include_value=show), _DEFAULT_RECOMMENDATIONS[IssueCode.NOT_UNIQUE], source, {"first_row": seen[key]}))
                else:
                    seen[key] = i
            if builder.should_stop:
                break
        return builder.build(total_records=len(values), kind=kind, source=source)
    # table-like
    if rule_options:
        raise ConfigurationError(
            f"Rule options {sorted(rule_options)} apply to a single value or list of values. For a table or records, pass "
            "per-column rules: rules={'column': {...}}."
        )
    if not rules and not constraints:
        raise ConfigurationError("No rules supplied. Pass rules={'column': {...}} (and optionally constraints=[...]).")
    column_rules = {k: v for k, v in (rules or {}).items()}
    table = Table.from_any(payload, paths=column_rules.keys())
    validator = Validator(column_rules, constraints=constraints, strict=strict, fail_fast=fail_fast, max_issues=max_issues, sample_limit=sample_limit,
                          include_values=bool(include_values), registry=registry, source=source)  # fmt: skip
    validator.validate_table(table)
    return validator.finish(kind="records" if table.origin in {"records", "record", "json", "jsonl"} else "dataset")


def validate_file(
    path: str | os.PathLike[str],
    rules: Mapping[str, Any] | None = None,
    *,
    constraints: Iterable[Mapping[str, Any]] | None = None,
    chunk_size: int | None = None,
    strict: bool = False,
    fail_fast: bool = False,
    max_issues: int = 1000,
    sample_limit: int = 20,
    include_values: bool = False,
    registry: Any = None,
) -> ValidationResult:
    """Validate a CSV/JSON/JSONL/Parquet file. For CSV, ``chunk_size`` bounds memory to one chunk plus the
    uniqueness index (which grows with the number of distinct values of ``unique`` columns).
    """
    if not rules and not constraints:
        raise ConfigurationError("No rules supplied. Pass rules={'column': {...}}.")
    validator = Validator(rules, constraints=constraints, strict=strict, fail_fast=fail_fast, max_issues=max_issues, sample_limit=sample_limit,
                          include_values=include_values, registry=registry)  # fmt: skip
    from veripattern.quality.table import detect_format

    if not os.path.exists(path):
        raise FileNotFoundError(f"File not found: {path}")
    if chunk_size is not None and detect_format(path) == "csv":
        offset = 0
        for chunk in iter_csv_chunks(path, chunk_size):
            validator.validate_table(chunk, row_offset=offset)
            offset += chunk.n_rows
            if validator.builder.should_stop:
                break
    else:
        validator.validate_table(load_table(path))
    return validator.finish()


def _single_spec(rules: Mapping[str, Any] | None, options: dict[str, Any]) -> dict[str, Any]:
    spec: dict[str, Any] = {}
    if rules:
        if not _is_rule_spec(rules):
            raise ConfigurationError(
                "For a single value or list of values, 'rules' must be one rule dict (keys such as 'min', 'pattern'), "
                f"not per-column rules. Got keys: {sorted(map(str, rules))[:8]}."
            )
        spec.update(rules)
    spec.update(options)
    if not spec:
        raise ConfigurationError("No validation rules supplied. Pass pattern=..., min=..., nullable=False, or rules={...}.")
    return spec


def _classify_input(data: Any, rules: Mapping[str, Any] | None, options: dict[str, Any]) -> tuple[str, Any]:
    from veripattern.quality.table import _ADAPTERS

    if any(matches(data) for _name, matches, _conv in _ADAPTERS):
        return "table", data
    lib = _library(data)
    if lib in {"pandas", "polars", "pyarrow"}:
        if type(data).__name__ in {"DataFrame", "Table"}:
            return "table", data
        return "column", _as_list(data)
    if lib == "numpy":
        if getattr(data, "ndim", 0) == 0:
            return "scalar", data.item() if hasattr(data, "item") else data
        if data.ndim != 1:
            raise UnsupportedInputError("Only 1-dimensional NumPy arrays are supported; wrap 2-D data in a DataFrame.")
        return "column", data.tolist()
    if isinstance(data, Table):
        return "table", data
    if isinstance(data, Mapping):
        return "table", data
    if data is None or isinstance(data, _SCALAR_TYPES) or not isinstance(data, Iterable):
        return "scalar", data
    items = list(data)
    if not items and rules and not _is_rule_spec(rules) and not options:
        return "table", items
    if items and all(isinstance(r, Mapping) for r in items):
        return "table", items
    if any(isinstance(r, Mapping) for r in items):
        raise UnsupportedInputError("The list mixes records (dicts) and plain values; validate them separately.")
    if rules and not _is_rule_spec(rules) and not options:
        raise UnsupportedInputError("Per-column rules need records (a list of dicts), a dict of columns or a DataFrame, but a list of plain values was supplied.")
    return "column", items
