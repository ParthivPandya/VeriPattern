"""Explicit value-state semantics: missing, empty, present, finite. Never relies on truthiness."""

from __future__ import annotations

import datetime as _dt
import decimal
import math
from enum import Enum
from typing import Any


class ValueState(str, Enum):
    MISSING = "missing"  # None, NaN, pandas NA / NaT
    EMPTY = "empty"  # a string that is zero-length or whitespace-only
    PRESENT = "present"


def is_missing(value: Any) -> bool:
    """True for None, float NaN (incl. NumPy), Decimal NaN, pandas ``NA`` and ``NaT``."""
    if value is None:
        return True
    if isinstance(value, (str, bytes, bool, int)):
        return False
    if isinstance(value, float):
        return math.isnan(value)
    if isinstance(value, decimal.Decimal):
        return value.is_nan()
    name = type(value).__name__
    if name in {"NAType", "NaTType"}:
        return True
    if isinstance(value, (list, tuple, dict, set, frozenset, _dt.date, _dt.time)):
        return False
    try:  # NumPy scalars (np.float64 is a float subclass; np.float32/np.datetime64 are not)
        return bool(value != value)  # noqa: PLR0124 - NaN check for NumPy scalar types
    except (TypeError, ValueError):
        return False


def is_empty(value: Any) -> bool:
    return isinstance(value, str) and value.strip() == ""


def classify(value: Any) -> ValueState:
    if is_missing(value):
        return ValueState.MISSING
    if is_empty(value):
        return ValueState.EMPTY
    return ValueState.PRESENT


def is_non_finite(value: Any) -> bool:
    """True for +/- infinity (NaN counts as missing, not non-finite)."""
    if isinstance(value, bool):
        return False
    if isinstance(value, float):
        return math.isinf(value)
    if isinstance(value, decimal.Decimal):
        return value.is_infinite()
    if isinstance(value, int):
        return False
    try:
        return bool(math.isinf(value))
    except (TypeError, ValueError, OverflowError):
        return False


def type_name(value: Any) -> str:
    """A stable, privacy-safe description of a value's type."""
    if isinstance(value, bool):
        return "bool"
    if isinstance(value, int):
        return "int"
    if isinstance(value, float):
        return "float"
    if isinstance(value, decimal.Decimal):
        return "decimal"
    if isinstance(value, str):
        return "str"
    if isinstance(value, _dt.datetime):
        return "datetime"
    if isinstance(value, _dt.date):
        return "date"
    if isinstance(value, (list, tuple)):
        return "list"
    if isinstance(value, dict):
        return "dict"
    name = type(value).__name__
    if name.startswith(("int", "uint")):
        return "int"
    if name.startswith("float"):
        return "float"
    if name.startswith("bool"):
        return "bool"
    if name in {"Timestamp"}:
        return "datetime"
    return name


def summarize(value: Any, *, include_value: bool, max_chars: int = 80) -> dict[str, Any]:
    """Describe a value for an issue. The raw value is included only when explicitly requested."""
    out: dict[str, Any] = {"type": type_name(value)}
    if isinstance(value, str):
        out["length"] = len(value)
    if include_value:
        shown = value
        if isinstance(value, str) and len(value) > max_chars:
            shown = value[:max_chars] + "…"
        out["value"] = shown
    return out
