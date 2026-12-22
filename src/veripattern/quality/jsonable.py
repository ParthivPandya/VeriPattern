"""JSON-safe conversion for results that may contain NumPy scalars, Decimals, dates and non-finite floats."""

from __future__ import annotations

import dataclasses
import datetime as _dt
import decimal
import enum
import math
from pathlib import PurePath
from typing import Any


def to_jsonable(value: Any, *, _depth: int = 0) -> Any:
    """Convert ``value`` into something ``json.dumps`` accepts.

    Non-finite floats become the strings ``"NaN"``, ``"Infinity"`` and ``"-Infinity"`` because strict JSON cannot
    represent them. ``None`` and pandas ``NA``/``NaT`` become ``null``.
    """
    if _depth > 50:
        return repr(value)
    if value is None or isinstance(value, (bool, str)):
        return value
    if isinstance(value, enum.Enum):
        return to_jsonable(value.value, _depth=_depth + 1)
    if isinstance(value, int):
        return int(value)
    if isinstance(value, float):
        return _float(value)
    if isinstance(value, decimal.Decimal):
        if not value.is_finite():
            return "NaN" if value.is_nan() else ("Infinity" if value > 0 else "-Infinity")
        return str(value)
    if isinstance(value, (_dt.datetime, _dt.date, _dt.time)):
        return value.isoformat()
    if isinstance(value, _dt.timedelta):
        return value.total_seconds()
    if isinstance(value, PurePath):
        return str(value)
    if isinstance(value, bytes):
        return f"<{len(value)} bytes>"
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        to_dict = getattr(value, "to_dict", None)
        if callable(to_dict):
            return to_jsonable(to_dict(), _depth=_depth + 1)
        return {f.name: to_jsonable(getattr(value, f.name), _depth=_depth + 1) for f in dataclasses.fields(value)}
    if isinstance(value, dict):
        return {str(k): to_jsonable(v, _depth=_depth + 1) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [to_jsonable(v, _depth=_depth + 1) for v in value]
    if isinstance(value, (set, frozenset)):
        return sorted((to_jsonable(v, _depth=_depth + 1) for v in value), key=repr)
    name = type(value).__name__
    if name in {"NAType", "NaTType"}:
        return None
    item = getattr(value, "item", None)  # NumPy scalars
    if callable(item) and getattr(value, "shape", None) == ():
        return to_jsonable(item(), _depth=_depth + 1)
    tolist = getattr(value, "tolist", None)  # NumPy arrays
    if callable(tolist):
        return to_jsonable(tolist(), _depth=_depth + 1)
    if name == "Timestamp" and hasattr(value, "isoformat"):
        return value.isoformat()
    model_dump = getattr(value, "model_dump", None)  # pydantic
    if callable(model_dump):
        return to_jsonable(model_dump(mode="json"), _depth=_depth + 1)
    return str(value)


def _float(value: float) -> Any:
    if math.isnan(value):
        return "NaN"
    if math.isinf(value):
        return "Infinity" if value > 0 else "-Infinity"
    return value
