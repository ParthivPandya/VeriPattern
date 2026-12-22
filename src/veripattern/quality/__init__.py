"""Universal validation engine, shared result model and value semantics."""

from veripattern.quality.engine import Validator, validate, validate_file
from veripattern.quality.results import IssueCode, Severity, ValidationIssue, ValidationResult
from veripattern.quality.table import Table, load_table, register_adapter
from veripattern.quality.values import ValueState, classify, is_empty, is_missing

__all__ = [
    "IssueCode",
    "Severity",
    "Table",
    "ValidationIssue",
    "ValidationResult",
    "Validator",
    "ValueState",
    "classify",
    "is_empty",
    "is_missing",
    "load_table",
    "register_adapter",
    "validate",
    "validate_file",
]
