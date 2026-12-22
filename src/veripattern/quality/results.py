"""Shared validation result model: stable issue codes, severities and consistent record accounting."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from enum import Enum
from typing import Any

from veripattern.quality.jsonable import to_jsonable


class Severity(str, Enum):
    INFO = "info"
    WARNING = "warning"
    ERROR = "error"
    CRITICAL = "critical"

    @property
    def rank(self) -> int:
        return _RANK[self]

    @classmethod
    def parse(cls, value: Any) -> Severity:
        if isinstance(value, Severity):
            return value
        try:
            return cls(str(value).lower())
        except ValueError as exc:
            raise ValueError(f"Unknown severity {value!r}; use one of {[s.value for s in cls]}.") from exc


_RANK = {Severity.INFO: 0, Severity.WARNING: 1, Severity.ERROR: 2, Severity.CRITICAL: 3}


class IssueCode:
    """Stable machine-readable issue codes. Codes are part of the public contract and are never repurposed."""

    PATTERN_MISMATCH = "PATTERN_MISMATCH"
    SEMANTIC_MISMATCH = "SEMANTIC_MISMATCH"
    MISSING_VALUE = "MISSING_VALUE"
    EMPTY_VALUE = "EMPTY_VALUE"
    TYPE_MISMATCH = "TYPE_MISMATCH"
    BELOW_MINIMUM = "BELOW_MINIMUM"
    ABOVE_MAXIMUM = "ABOVE_MAXIMUM"
    LENGTH_TOO_SHORT = "LENGTH_TOO_SHORT"
    LENGTH_TOO_LONG = "LENGTH_TOO_LONG"
    LENGTH_MISMATCH = "LENGTH_MISMATCH"
    NOT_ALLOWED = "NOT_ALLOWED"
    FORBIDDEN_VALUE = "FORBIDDEN_VALUE"
    NOT_EQUAL = "NOT_EQUAL"
    NOT_UNIQUE = "NOT_UNIQUE"
    NON_FINITE = "NON_FINITE"
    PREFIX_MISMATCH = "PREFIX_MISMATCH"
    SUFFIX_MISMATCH = "SUFFIX_MISMATCH"
    CHARSET_VIOLATION = "CHARSET_VIOLATION"
    PREDICATE_FAILED = "PREDICATE_FAILED"
    ANY_OF_FAILED = "ANY_OF_FAILED"
    CROSS_FIELD_FAILED = "CROSS_FIELD_FAILED"
    TIMEZONE_MISMATCH = "TIMEZONE_MISMATCH"
    MISSING_COLUMN = "MISSING_COLUMN"
    UNEXPECTED_COLUMN = "UNEXPECTED_COLUMN"
    DUPLICATE_COLUMN = "DUPLICATE_COLUMN"
    UNSUPPORTED_INPUT = "UNSUPPORTED_INPUT"
    INVALID_RULE = "INVALID_RULE"
    RULES_NOT_APPROVED = "RULES_NOT_APPROVED"
    DEPRECATED_COLUMN = "DEPRECATED_COLUMN"
    RULE_ERROR = "RULE_ERROR"


@dataclass(frozen=True)
class ValidationIssue:
    """One failed check. ``row`` is a zero-based position in the validated data (``None`` for column/dataset issues)."""

    code: str
    message: str
    severity: Severity = Severity.ERROR
    rule_id: str | None = None
    column: str | None = None
    row: int | None = None
    expected: Any = None
    actual: dict[str, Any] | None = None
    recommendation: str | None = None
    source: str = "validation"
    evidence: dict[str, Any] = field(default_factory=dict)

    def to_dict(self, *, include_values: bool = True) -> dict[str, Any]:
        actual = self.actual
        if actual is not None and not include_values:
            actual = {k: v for k, v in actual.items() if k != "value"}
        out: dict[str, Any] = {
            "code": self.code,
            "severity": self.severity.value,
            "rule_id": self.rule_id,
            "column": self.column,
            "row": self.row,
            "expected": self.expected,
            "actual": actual,
            "message": self.message,
            "recommendation": self.recommendation,
            "source": self.source,
        }
        if self.evidence:
            out["evidence"] = self.evidence
        return to_jsonable(out)


@dataclass
class ValidationResult:
    """Outcome of validating a value, a collection or a dataset.

    Counting rules (no double counting):

    * ``invalid_records`` - distinct rows with at least one error/critical issue.
    * ``issue_occurrences`` - every error/critical/warning/info occurrence, including those not stored (sampling).
    * ``failed_rules`` - distinct rules that produced at least one error/critical occurrence.

    A row with three failed rules is one invalid record and three issue occurrences.
    """

    issues: list[ValidationIssue] = field(default_factory=list)
    total_records: int = 0
    invalid_records: int = 0
    issue_occurrences: int = 0
    failed_rules: int = 0
    rules_evaluated: int = 0
    warnings: int = 0
    infos: int = 0
    errors: int = 0
    dataset_level_errors: int = 0
    issues_by_code: dict[str, int] = field(default_factory=dict)
    issues_truncated: bool = False
    stopped_early: bool = False
    kind: str = "dataset"
    source: str = "validation"
    unenforced_constraints: int = 0  # inferred contract constraints that were NOT enforced because nobody approved them
    _explanation_override: str | None = None

    @property
    def valid(self) -> bool:
        return self.errors == 0

    @property
    def fully_enforced(self) -> bool:
        """False when the checks that ran were incomplete because unapproved (inferred) constraints were skipped."""
        return self.unenforced_constraints == 0

    @property
    def status(self) -> str:
        """``invalid``, ``valid`` or ``valid_with_unenforced_constraints``.

        ``valid`` keeps its original meaning (no error-level issue). ``status`` adds the distinction the review asked for:
        a contract that still has unapproved proposals can report ``valid=True`` only because those checks never ran.
        """
        if self.errors:
            return "invalid"
        return "valid" if self.fully_enforced else "valid_with_unenforced_constraints"

    @property
    def explanation(self) -> str:
        if self._explanation_override is not None:
            return self._explanation_override
        if self.valid:
            extra = f" ({self.warnings} warning(s))" if self.warnings else ""
            if self.kind == "scalar":
                return f"Value satisfied all {self.rules_evaluated} rule(s){extra}."
            return f"All {self.total_records} record(s) satisfied {self.rules_evaluated} rule(s){extra}."
        top = [i for i in self.issues if i.severity.rank >= Severity.ERROR.rank][:3]
        reasons = "; ".join(i.message for i in top)
        if self.kind == "scalar":
            return f"Value is invalid: {reasons}"
        return (
            f"{self.invalid_records} of {self.total_records} record(s) invalid, "
            f"{self.issue_occurrences} issue occurrence(s) across {self.failed_rules} failed rule(s). "
            f"First problems: {reasons}"
        )

    @property
    def summary(self) -> dict[str, Any]:
        return {
            "total_records": self.total_records,
            "valid_records": max(self.total_records - self.invalid_records, 0),
            "invalid_records": self.invalid_records,
            "issue_occurrences": self.issue_occurrences,
            "failed_rules": self.failed_rules,
            "rules_evaluated": self.rules_evaluated,
            "errors": self.errors,
            "warnings": self.warnings,
            "infos": self.infos,
            "dataset_level_errors": self.dataset_level_errors,
            "issues_by_code": dict(sorted(self.issues_by_code.items())),
            "issues_stored": len(self.issues),
            "issues_truncated": self.issues_truncated,
            "stopped_early": self.stopped_early,
            "unenforced_constraints": self.unenforced_constraints,
        }

    def __bool__(self) -> bool:  # `if result:` reads as "is valid"
        return self.valid

    def to_dict(self, *, include_values: bool = False) -> dict[str, Any]:
        return {
            "valid": self.valid,
            "status": self.status,
            "summary": to_jsonable(self.summary),
            "explanation": self.explanation,
            "issues": [i.to_dict(include_values=include_values) for i in self.issues],
        }

    def to_json(self, path: str | None = None, *, include_values: bool = False, indent: int = 2) -> str:
        text = json.dumps(self.to_dict(include_values=include_values), indent=indent, ensure_ascii=False, allow_nan=False)
        if path is not None:
            with open(path, "w", encoding="utf-8") as handle:
                handle.write(text)
        return text

    def to_html(self, path: str | None = None, *, include_values: bool = False) -> str:
        from veripattern.reporting.html import validation_result_to_html

        html = validation_result_to_html(self, include_values=include_values)
        if path is not None:
            with open(path, "w", encoding="utf-8") as handle:
                handle.write(html)
        return html

    def show(self, limit: int = 10) -> None:
        print(self.format(limit=limit))

    def format(self, limit: int = 10) -> str:
        lines = [f"Valid: {self.valid}" + ("" if self.fully_enforced else f" (but {self.unenforced_constraints} inferred constraint(s) were not enforced: status={self.status})"), self.explanation]
        for issue in self.issues[:limit]:
            where = "".join(
                [f" column={issue.column}" if issue.column else "", f" row={issue.row}" if issue.row is not None else ""]
            )
            lines.append(f"  [{issue.severity.value}] {issue.code}{where}: {issue.message}")
        remaining = self.issue_occurrences - min(limit, len(self.issues))
        if remaining > 0:
            lines.append(f"  ... {remaining} more issue occurrence(s)")
        return "\n".join(lines)

    def _repr_html_(self) -> str:
        return self.to_html()

    def __repr__(self) -> str:
        return (
            f"ValidationResult(valid={self.valid}, invalid_records={self.invalid_records}/{self.total_records}, "
            f"issue_occurrences={self.issue_occurrences}, failed_rules={self.failed_rules})"
        )


class ResultBuilder:
    """Accumulates issues with exact counts while storing only a bounded sample."""

    def __init__(self, *, max_issues: int = 1000, sample_limit: int = 20, fail_fast: bool = False) -> None:
        self.max_issues = max_issues
        self.sample_limit = sample_limit
        self.fail_fast = fail_fast
        self.result = ValidationResult()
        self._invalid_rows: set[int] = set()
        self._failed_rules: set[str] = set()
        self._per_key: dict[tuple[str | None, str | None, str], int] = {}
        self._rules: set[str] = set()

    @property
    def should_stop(self) -> bool:
        return self.fail_fast and self.result.errors > 0

    def note_rule(self, rule_id: str) -> None:
        self._rules.add(rule_id)

    def add(self, issue: ValidationIssue) -> None:
        res = self.result
        res.issue_occurrences += 1
        res.issues_by_code[issue.code] = res.issues_by_code.get(issue.code, 0) + 1
        if issue.severity is Severity.WARNING:
            res.warnings += 1
        elif issue.severity is Severity.INFO:
            res.infos += 1
        else:
            res.errors += 1
            if issue.row is not None:
                self._invalid_rows.add(issue.row)
            else:
                res.dataset_level_errors += 1
            if issue.rule_id is not None:
                self._failed_rules.add(issue.rule_id)
        key = (issue.column, issue.rule_id, issue.code)
        seen = self._per_key.get(key, 0)
        self._per_key[key] = seen + 1
        if seen >= self.sample_limit or len(res.issues) >= self.max_issues:
            res.issues_truncated = True
            return
        res.issues.append(issue)

    def build(self, *, total_records: int, kind: str = "dataset", source: str = "validation") -> ValidationResult:
        res = self.result
        res.total_records = total_records
        res.invalid_records = len(self._invalid_rows)
        if kind == "scalar":
            res.invalid_records = 1 if res.errors else 0
            res.dataset_level_errors = 0
        res.failed_rules = len(self._failed_rules)
        res.rules_evaluated = len(self._rules)
        res.kind = kind
        res.source = source
        res.stopped_early = self.should_stop
        res.issues.sort(key=lambda i: (-i.severity.rank, i.row if i.row is not None else -1, i.column or "", i.code))
        return res
