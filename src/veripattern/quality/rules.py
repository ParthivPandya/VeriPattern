"""Rule compilation and single-value checking. One implementation serves scalars, columns, records and datasets."""

from __future__ import annotations

import datetime as _dt
import decimal
import difflib
import math
import numbers
import re
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field, replace
from typing import Any

from veripattern.core.exceptions import ConfigurationError
from veripattern.quality.regex_safety import unsafe_regex_reason
from veripattern.quality.results import IssueCode, Severity
from veripattern.quality.values import is_empty, is_missing, is_non_finite, type_name

RULE_KEYS = frozenset(
    {
        "type", "nullable", "allow_empty", "required", "min", "max", "gt", "lt", "min_length", "max_length", "length",
        "pattern", "semantic_type", "prefix", "suffix", "charset", "allowed", "forbidden", "equals", "unique",
        "predicate", "finite", "any_of", "all_of", "severity", "description", "case_insensitive", "message",
    }
)  # fmt: skip

TYPE_ALIASES = {
    "str": "str", "string": "str", "text": "str",
    "int": "int", "integer": "int",
    "float": "float", "double": "float",
    "number": "number", "numeric": "number",
    "decimal": "decimal",
    "bool": "bool", "boolean": "bool",
    "date": "date", "datetime": "datetime", "timestamp": "datetime",
    "any": "any",
}  # fmt: skip

CHARSETS: dict[str, Callable[[str], bool]] = {
    "ascii": lambda s: s.isascii(),
    "ascii_printable": lambda s: s.isascii() and s.isprintable(),
    "printable": lambda s: s.isprintable(),
    "alpha": lambda s: s.isalpha(),
    "digits": lambda s: s.isascii() and s.isdigit(),
    "alnum": lambda s: s.isalnum(),
    "ascii_alnum": lambda s: s.isascii() and s.isalnum(),
    "upper": lambda s: s == s.upper(),
    "lower": lambda s: s == s.lower(),
    "no_whitespace": lambda s: not any(ch.isspace() for ch in s),
}

_INT_RE = re.compile(r"[+-]?[0-9]+")
_FLOAT_RE = re.compile(r"[+-]?(?:[0-9]+\.?[0-9]*|\.[0-9]+)(?:[eE][+-]?[0-9]+)?")
_NAME_RE = re.compile(r"[a-z][a-z0-9_]*(?:\.[a-z][a-z0-9_]*)?")
MAX_PATTERN_LENGTH = 2000
MAX_REGEX_INPUT_LENGTH = 10_000


@dataclass(frozen=True)
class Failure:
    code: str
    message: str
    key: str
    expected: Any = None
    recommendation: str | None = None
    evidence: dict[str, Any] = field(default_factory=dict)
    severity: Severity | None = None  # set when a nested rule carries its own severity


def parse_datetime_text(text: str) -> _dt.datetime | None:
    try:
        return _dt.datetime.fromisoformat(text.strip())
    except ValueError:
        return None


def _is_number(value: Any) -> bool:
    return isinstance(value, numbers.Real) and not isinstance(value, bool) or isinstance(value, decimal.Decimal)


def coerce(value: Any, type_: str, *, strict: bool) -> tuple[bool, Any]:
    """Return ``(ok, coerced)``. Strict mode never converts between types (except int -> float/number widening)."""
    if type_ == "any":
        return True, value
    if type_ == "str":
        return isinstance(value, str), value
    if type_ == "bool":
        if isinstance(value, bool) or type(value).__name__ == "bool_":
            return True, bool(value)
        if not strict and isinstance(value, str) and value.strip().lower() in {"true", "false"}:
            return True, value.strip().lower() == "true"
        return False, value
    if type_ == "int":
        if isinstance(value, bool):
            return False, value
        if isinstance(value, numbers.Integral):
            return True, int(value)
        if not strict:
            if isinstance(value, float) and math.isfinite(value) and value.is_integer():
                return True, int(value)
            if isinstance(value, decimal.Decimal) and value.is_finite() and value == value.to_integral_value():
                return True, int(value)
            if isinstance(value, str) and _INT_RE.fullmatch(value.strip()):
                return True, int(value.strip())
        return False, value
    if type_ in {"float", "number"}:
        if isinstance(value, bool):
            return False, value
        if isinstance(value, decimal.Decimal):
            return (type_ == "number" or not strict), (value if type_ == "number" else float(value))
        if isinstance(value, numbers.Real):
            return True, value if isinstance(value, (int, float)) else (int(value) if isinstance(value, numbers.Integral) else float(value))
        if not strict and isinstance(value, str) and _FLOAT_RE.fullmatch(value.strip()):
            text = value.strip()
            return True, int(text) if _INT_RE.fullmatch(text) and type_ == "number" else float(text)
        return False, value
    if type_ == "decimal":
        if isinstance(value, bool):
            return False, value
        if isinstance(value, decimal.Decimal):
            return True, value
        if not strict:
            try:
                if isinstance(value, float):
                    return True, decimal.Decimal(repr(value))
                if isinstance(value, (int, str)):
                    return True, decimal.Decimal(value.strip() if isinstance(value, str) else value)
            except decimal.InvalidOperation:
                return False, value
        return False, value
    if type_ == "datetime":
        if isinstance(value, _dt.datetime):
            return True, value
        if not strict:
            if isinstance(value, _dt.date):
                return True, _dt.datetime.combine(value, _dt.time())
            if isinstance(value, str):
                parsed = parse_datetime_text(value)
                if parsed is not None:
                    return True, parsed
        return False, value
    if type_ == "date":
        if isinstance(value, _dt.datetime):
            return (not strict), value.date()
        if isinstance(value, _dt.date):
            return True, value
        if not strict and isinstance(value, str):
            parsed_date = _parse_date_only(value)
            if parsed_date is not None:
                return True, parsed_date
        return False, value
    raise ConfigurationError(f"Unknown type {type_!r}.")


def _parse_date_only(text: str) -> _dt.date | None:
    try:
        return _dt.date.fromisoformat(text.strip())
    except ValueError:
        parsed = parse_datetime_text(text)
        return parsed.date() if parsed is not None else None


def _hashable_key(value: Any) -> Any:
    return (isinstance(value, bool), value)


class CompiledRule:
    """A validated, ready-to-run rule specification for one column (or one scalar value)."""

    def __init__(self, spec: dict[str, Any], *, label: str = "value", registry: Any = None) -> None:
        if not isinstance(spec, dict):
            raise ConfigurationError(f"Rule for {label!r} must be a dict, got {type(spec).__name__}.")
        unknown = [k for k in spec if k not in RULE_KEYS]
        if unknown:
            hints = []
            for key in unknown:
                close = difflib.get_close_matches(str(key), sorted(RULE_KEYS), n=1)
                hints.append(f"{key!r}" + (f" (did you mean {close[0]!r}?)" if close else ""))
            raise ConfigurationError(
                f"Unknown rule key(s) for {label!r}: {', '.join(hints)}. Supported keys: {', '.join(sorted(RULE_KEYS))}."
            )
        self.label = label
        self.spec = dict(spec)
        raw_type = spec.get("type")
        if raw_type is None:
            self.type: str | None = None
        else:
            if not isinstance(raw_type, str) or raw_type.lower() not in TYPE_ALIASES:
                raise ConfigurationError(
                    f"Unknown type {raw_type!r} for {label!r}. Use one of: {', '.join(sorted(set(TYPE_ALIASES)))}."
                )
            self.type = TYPE_ALIASES[raw_type.lower()]
        self.nullable = self._flag(spec, "nullable", True)
        self.allow_empty = self._flag(spec, "allow_empty", True)
        self.required = self._flag(spec, "required", True)
        self.finite = spec.get("finite")
        self.severity = Severity.parse(spec.get("severity", "error"))
        self.description = spec.get("description")
        self.custom_message = spec.get("message")
        self.case_insensitive = self._flag(spec, "case_insensitive", False)
        self.unique = self._flag(spec, "unique", False)
        self._bounds = {k: spec[k] for k in ("min", "max", "gt", "lt") if k in spec and spec[k] is not None}
        for key in ("min_length", "max_length", "length"):
            if spec.get(key) is not None:
                val = spec[key]
                if isinstance(val, bool) or not isinstance(val, int) or val < 0:
                    raise ConfigurationError(f"{key!r} for {label!r} must be a non-negative integer, got {val!r}.")
        if "min_length" in spec and "max_length" in spec and None not in (spec["min_length"], spec["max_length"]) and spec["min_length"] > spec["max_length"]:
            raise ConfigurationError(f"min_length ({spec['min_length']}) exceeds max_length ({spec['max_length']}) for {label!r}.")
        if "min" in self._bounds and "max" in self._bounds:
            try:
                if self._bounds["min"] > self._bounds["max"]:
                    raise ConfigurationError(f"min ({self._bounds['min']!r}) exceeds max ({self._bounds['max']!r}) for {label!r}.")
            except TypeError:
                pass
        self._regex: re.Pattern[str] | None = None
        self._pattern_source: str | None = None
        self._semantic: Any = None
        self._compile_pattern(spec, registry)
        self._allowed = self._collection(spec, "allowed")
        self._forbidden = self._collection(spec, "forbidden")
        self._equals_set = "equals" in spec
        self._equals = spec.get("equals")
        predicate = spec.get("predicate")
        if predicate is not None and not callable(predicate):
            raise ConfigurationError(f"'predicate' for {label!r} must be callable, got {type(predicate).__name__}.")
        self._predicate = predicate
        self._charset = self._compile_charset(spec.get("charset"))
        for key in ("prefix", "suffix"):
            if spec.get(key) is not None and not isinstance(spec[key], (str, tuple)):
                raise ConfigurationError(f"{key!r} for {label!r} must be a string (or tuple of strings).")
        self._any_of = [CompiledRule(s, label=f"{label}.any_of[{i}]", registry=registry) for i, s in enumerate(self._subspecs(spec, "any_of"))]
        self._all_of = [CompiledRule(s, label=f"{label}.all_of[{i}]", registry=registry) for i, s in enumerate(self._subspecs(spec, "all_of"))]
        self._bound_cache: dict[str, Any] = {}

    @staticmethod
    def _flag(spec: dict[str, Any], key: str, default: bool) -> bool:
        value = spec.get(key, default)
        if not isinstance(value, bool):
            raise ConfigurationError(f"{key!r} must be True or False, got {value!r}.")
        return value

    @staticmethod
    def _subspecs(spec: dict[str, Any], key: str) -> list[dict[str, Any]]:
        value = spec.get(key)
        if value is None:
            return []
        if not isinstance(value, (list, tuple)) or not value:
            raise ConfigurationError(f"{key!r} must be a non-empty list of rule dicts.")
        return list(value)

    @staticmethod
    def _collection(spec: dict[str, Any], key: str) -> tuple[list[Any], set[Any] | None] | None:
        value = spec.get(key)
        if value is None:
            return None
        if isinstance(value, (str, bytes)) or not isinstance(value, Iterable):
            raise ConfigurationError(f"{key!r} must be a list/set of values, got {type(value).__name__}.")
        items = list(value)
        try:
            return items, {_hashable_key(v) for v in items}
        except TypeError:
            return items, None

    def _compile_charset(self, charset: Any) -> Callable[[str], bool] | None:
        if charset is None:
            return None
        if isinstance(charset, str) and charset in CHARSETS:
            return CHARSETS[charset]
        if isinstance(charset, str) and charset.startswith("[") and charset.endswith("]"):
            try:
                rx = re.compile(f"{charset}*")
            except re.error as exc:
                raise ConfigurationError(f"Invalid charset class {charset!r}: {exc}") from exc
            return lambda s: rx.fullmatch(s) is not None
        raise ConfigurationError(
            f"Unknown charset {charset!r}. Use one of {sorted(CHARSETS)} or a regex character class such as '[A-Za-z0-9_-]'."
        )

    def _compile_pattern(self, spec: dict[str, Any], registry: Any) -> None:
        semantic = spec.get("semantic_type")
        pattern = spec.get("pattern")
        if semantic is not None and pattern is not None:
            raise ConfigurationError(f"Use either 'semantic_type' or 'pattern' for {self.label!r}, not both.")
        if semantic is not None:
            reg = registry or _default_registry()
            self._semantic = reg.get(str(semantic))
            return
        if pattern is None:
            return
        if isinstance(pattern, re.Pattern):
            if isinstance(pattern.pattern, str):  # compiled objects (used by contracts) get the same hazard check as strings
                if len(pattern.pattern) > MAX_PATTERN_LENGTH:
                    raise ConfigurationError(f"Regex for {self.label!r} is {len(pattern.pattern)} characters; the limit is {MAX_PATTERN_LENGTH}.")
                hazard = unsafe_regex_reason(pattern.pattern)
                if hazard:
                    raise ConfigurationError(f"Regex {pattern.pattern!r} for {self.label!r} {hazard}.")
            self._regex, self._pattern_source = pattern, pattern.pattern
            return
        if not isinstance(pattern, str):
            raise ConfigurationError(f"'pattern' for {self.label!r} must be a string or compiled regex, got {type(pattern).__name__}.")
        reg = registry or _default_registry()
        if _NAME_RE.fullmatch(pattern):
            if reg.has(pattern):
                self._semantic = reg.get(pattern)
                return
            close = difflib.get_close_matches(pattern, reg.names(), n=3, cutoff=0.75)
            if close:
                raise ConfigurationError(
                    f"'{pattern}' for {self.label!r} looks like a semantic pattern name but is not registered. "
                    f"Did you mean {', '.join(repr(c) for c in close)}? To match the text literally, use 'equals' or escape it."
                )
        if len(pattern) > MAX_PATTERN_LENGTH:
            raise ConfigurationError(f"Regex for {self.label!r} is {len(pattern)} characters; the limit is {MAX_PATTERN_LENGTH}.")
        hazard = unsafe_regex_reason(pattern)
        if hazard:
            raise ConfigurationError(f"Regex {pattern!r} for {self.label!r} {hazard}.")
        try:
            self._regex = re.compile(pattern)
        except re.error as exc:
            raise ConfigurationError(f"Invalid regex {pattern!r} for {self.label!r}: {exc}") from exc
        self._pattern_source = pattern

    @property
    def expected_pattern(self) -> str | None:
        if self._semantic is not None:
            return self._semantic.name
        return self._pattern_source

    @property
    def rule_keys(self) -> list[str]:
        """The individual checks this rule performs (each is reported as its own rule id)."""
        keys = [k for k in ("type", "nullable", "allow_empty") if k in self.spec]
        keys += [k for k in self._bounds]
        keys += [k for k in ("min_length", "max_length", "length", "prefix", "suffix", "charset", "allowed", "forbidden", "equals", "predicate", "unique") if self.spec.get(k) is not None]
        if self._regex is not None or self._semantic is not None:
            keys.append("pattern" if "pattern" in self.spec else "semantic_type")
        if self._any_of:
            keys.append("any_of")
        if self._all_of:
            keys.append("all_of")
        return keys

    def _bound(self, name: str, kind: str) -> Any:
        """Bounds are converted once per comparison family (numeric/datetime/date/str)."""
        cache_key = f"{name}:{kind}"
        if cache_key in self._bound_cache:
            return self._bound_cache[cache_key]
        raw = self._bounds[name]
        out: Any
        if kind == "datetime":
            ok, out = coerce(raw, "datetime", strict=False)
            if not ok:
                raise ConfigurationError(f"Bound {name}={raw!r} for {self.label!r} is not a valid date/datetime.")
        elif kind == "date":
            ok, out = coerce(raw, "date", strict=False)
            if not ok:
                raise ConfigurationError(f"Bound {name}={raw!r} for {self.label!r} is not a valid date.")
        elif kind == "number":
            ok, out = coerce(raw, "number", strict=False)
            if not ok:
                raise ConfigurationError(f"Bound {name}={raw!r} for {self.label!r} is not numeric.")
        else:
            out = raw
        self._bound_cache[cache_key] = out
        return out

    def _fail(self, code: str, message: str, key: str, expected: Any = None, rec: str | None = None, **evidence: Any) -> Failure:
        return Failure(code, self.custom_message or message, key, expected, rec, dict(evidence))

    def check_missing(self, value: Any) -> list[Failure] | None:
        """Handle missing/empty states. Returns ``None`` if the value is present and checks should continue."""
        if is_missing(value):
            if not self.nullable:
                return [self._fail(IssueCode.MISSING_VALUE, "A value is required but it is missing.", "nullable", {"nullable": False}, "Provide a value or allow nulls with nullable=True.")]
            return []
        if is_empty(value) and not self.allow_empty:
            return [self._fail(IssueCode.EMPTY_VALUE, "The value is an empty string.", "allow_empty", {"allow_empty": False}, "Provide a non-empty value.")]
        return None

    def check(self, value: Any, *, strict: bool = False) -> list[Failure]:
        """Check one value. Missing values return no failure unless ``nullable`` is False."""
        early = self.check_missing(value)
        if early is not None:
            return early
        failures: list[Failure] = []
        working = value
        if self.type is not None:
            ok, coerced = coerce(value, self.type, strict=strict)
            if not ok:
                hint = "" if strict else " Numeric/date text is converted only in permissive mode when it parses unambiguously."
                failures.append(self._fail(IssueCode.TYPE_MISMATCH, f"Expected {self.type} but found {type_name(value)}.", "type", self.type, f"Convert the value to {self.type}.{hint}".strip(), found=type_name(value)))
                return failures  # downstream checks would only produce noise
            working = coerced
        if is_non_finite(working) and self.finite is not False and (self._bounds or self.type in {"float", "number", "decimal"} or self.finite is True):
            return [self._fail(IssueCode.NON_FINITE, "The value is infinite.", "finite", {"finite": True}, "Replace infinite values or set finite=False if they are legitimate.")]
        if self._bounds:
            failures.extend(self._check_bounds(working, strict))
        if self._needs_text():
            failures.extend(self._check_text(working, strict))
        if self._equals_set and not _equal(working, self._equals):
            failures.append(self._fail(IssueCode.NOT_EQUAL, f"Expected a value equal to {self._equals!r}.", "equals", self._equals))
        if self._allowed is not None and not self._member(working, self._allowed):
            failures.append(self._fail(IssueCode.NOT_ALLOWED, "The value is not one of the allowed values.", "allowed", {"count": len(self._allowed[0]), "examples": [_preview(v) for v in self._allowed[0][:5]]}, "Use one of the allowed values or review the allowed list."))
        if self._forbidden is not None and self._member(working, self._forbidden):
            failures.append(self._fail(IssueCode.FORBIDDEN_VALUE, "The value is on the forbidden list.", "forbidden", {"forbidden_count": len(self._forbidden[0])}))
        if self._predicate is not None:
            failures.extend(self._run_predicate(working))
        if self._all_of:
            for sub in self._all_of:
                nested = sub.check(value, strict=strict)
                failures.extend(replace(f, severity=sub.severity) if "severity" in sub.spec and f.severity is None else f for f in nested)
        if self._any_of:
            branches = [sub.check(value, strict=strict) for sub in self._any_of]
            if all(branches):
                codes = sorted({f.code for b in branches for f in b})
                failures.append(self._fail(IssueCode.ANY_OF_FAILED, f"The value satisfied none of the {len(branches)} alternative rules.", "any_of", {"alternatives": len(branches)}, "Satisfy at least one alternative rule.", branch_codes=codes))
        return failures

    def _needs_text(self) -> bool:
        s = self.spec
        return any(s.get(k) is not None for k in ("min_length", "max_length", "length", "prefix", "suffix", "charset")) or self._regex is not None or self._semantic is not None

    def _check_bounds(self, value: Any, strict: bool) -> list[Failure]:
        kind, comparable = self._comparable(value, strict)
        if kind is None:
            return [self._fail(IssueCode.TYPE_MISMATCH, f"A {type_name(value)} value cannot be compared with the configured bounds.", "range", sorted(self._bounds), "Set 'type' on the rule or make the data type match the bound type.", found=type_name(value))]
        out: list[Failure] = []
        try:
            for name, code, op, phrase in (
                ("min", IssueCode.BELOW_MINIMUM, lambda a, b: a < b, "at least"),
                ("gt", IssueCode.BELOW_MINIMUM, lambda a, b: a <= b, "greater than"),
                ("max", IssueCode.ABOVE_MAXIMUM, lambda a, b: a > b, "at most"),
                ("lt", IssueCode.ABOVE_MAXIMUM, lambda a, b: a >= b, "less than"),
            ):
                if name not in self._bounds:
                    continue
                bound = self._bound(name, kind)
                if op(comparable, bound):
                    out.append(self._fail(code, f"The value must be {phrase} {self._bounds[name]!r}.", name, self._bounds[name], f"Provide a value that is {phrase} {self._bounds[name]!r}."))
        except TypeError:
            return [self._fail(IssueCode.TIMEZONE_MISMATCH, "Naive and timezone-aware date-times cannot be compared.", "range", sorted(self._bounds), "Make the data and the bounds both timezone-aware or both naive.")]
        return out

    def _comparable(self, value: Any, strict: bool) -> tuple[str | None, Any]:
        if self.type in {"int", "float", "number", "decimal"} or (self.type is None and _is_number(value)):
            if _is_number(value):
                return "number", value
            ok, coerced = coerce(value, "number", strict=strict)
            return ("number", coerced) if ok else (None, value)
        if self.type == "datetime" or isinstance(value, _dt.datetime):
            ok, coerced = coerce(value, "datetime", strict=strict)
            return ("datetime", coerced) if ok else (None, value)
        if self.type == "date" or isinstance(value, _dt.date):
            ok, coerced = coerce(value, "date", strict=strict)
            return ("date", coerced) if ok else (None, value)
        if isinstance(value, str):
            if any(isinstance(b, numbers.Real) and not isinstance(b, bool) for b in self._bounds.values()) and not strict:
                ok, coerced = coerce(value, "number", strict=False)
                if ok:
                    return "number", coerced
            if all(isinstance(b, str) for b in self._bounds.values()):
                return "str", value
        return None, value

    def _check_text(self, value: Any, strict: bool) -> list[Failure]:
        if isinstance(value, str):
            text = value
        elif strict or isinstance(value, bool) or not _is_number(value):
            return [self._fail(IssueCode.TYPE_MISMATCH, f"String checks require text but found {type_name(value)}.", "type", "str", "Convert the value to text, or use permissive mode for numbers.", found=type_name(value))]
        else:
            text = str(value)
        out: list[Failure] = []
        spec = self.spec
        n = len(text)
        if spec.get("min_length") is not None and n < spec["min_length"]:
            out.append(self._fail(IssueCode.LENGTH_TOO_SHORT, f"The value has {n} characters; at least {spec['min_length']} required.", "min_length", spec["min_length"]))
        if spec.get("max_length") is not None and n > spec["max_length"]:
            out.append(self._fail(IssueCode.LENGTH_TOO_LONG, f"The value has {n} characters; at most {spec['max_length']} allowed.", "max_length", spec["max_length"]))
        if spec.get("length") is not None and n != spec["length"]:
            out.append(self._fail(IssueCode.LENGTH_MISMATCH, f"The value has {n} characters; exactly {spec['length']} required.", "length", spec["length"]))
        for key, code, fn in (("prefix", IssueCode.PREFIX_MISMATCH, str.startswith), ("suffix", IssueCode.SUFFIX_MISMATCH, str.endswith)):
            expected = spec.get(key)
            if expected is not None:
                cmp_text = text.lower() if self.case_insensitive else text
                exp = (expected.lower() if self.case_insensitive else expected) if isinstance(expected, str) else tuple(e.lower() if self.case_insensitive else e for e in expected)
                if not fn(cmp_text, exp):
                    out.append(self._fail(code, f"The value must {'start' if key == 'prefix' else 'end'} with {expected!r}.", key, expected))
        if self._charset is not None and not self._charset(text):
            out.append(self._fail(IssueCode.CHARSET_VIOLATION, "The value contains characters outside the permitted character set.", "charset", spec["charset"], "Remove or replace the unsupported characters."))
        if self._semantic is not None:
            if n > MAX_REGEX_INPUT_LENGTH or not self._semantic.matches(text):
                out.append(self._fail(IssueCode.SEMANTIC_MISMATCH, f"The value is not a valid {self._semantic.name} ({self._semantic.description}).", "semantic_type" if "semantic_type" in spec else "pattern", self._semantic.name, f"Expected a format like {self._semantic.examples[0]!r}." if self._semantic.examples else None, semantic_type=self._semantic.name))
        elif self._regex is not None:
            if n > MAX_REGEX_INPUT_LENGTH:
                out.append(self._fail(IssueCode.PATTERN_MISMATCH, f"The value is longer than {MAX_REGEX_INPUT_LENGTH} characters and was not matched against the pattern.", "pattern", self._pattern_source))
            elif self._regex.fullmatch(text) is None:
                out.append(self._fail(IssueCode.PATTERN_MISMATCH, "The value does not match the required pattern.", "pattern", self._pattern_source, "Review the value format against the expected pattern."))
        return out

    def _member(self, value: Any, coll: tuple[list[Any], set[Any] | None]) -> bool:
        items, hashed = coll
        probe = value
        if self.case_insensitive and isinstance(value, str):
            probe = value.lower()
            items = [i.lower() if isinstance(i, str) else i for i in items]
            hashed = None
        if hashed is not None:
            try:
                return _hashable_key(probe) in hashed
            except TypeError:
                return False
        return any(_equal(probe, item) for item in items)

    def _run_predicate(self, value: Any) -> list[Failure]:
        try:
            outcome = self._predicate(value)  # type: ignore[misc]
        except Exception as exc:  # noqa: BLE001 - user predicates may raise anything; report it as a rule error
            return [self._fail(IssueCode.RULE_ERROR, f"The custom predicate raised {type(exc).__name__}: {exc}", "predicate", None, "Fix the predicate so it handles all inputs.")]
        if not isinstance(outcome, bool):
            return [self._fail(IssueCode.RULE_ERROR, f"The custom predicate must return True or False, got {type(outcome).__name__}.", "predicate", None, "Return an explicit bool from the predicate.")]
        if not outcome:
            return [self._fail(IssueCode.PREDICATE_FAILED, "The custom predicate rejected the value.", "predicate", getattr(self._predicate, "__name__", "predicate"))]
        return []


def _equal(a: Any, b: Any) -> bool:
    if isinstance(a, bool) != isinstance(b, bool):
        return False
    try:
        return bool(a == b)
    except Exception:  # noqa: BLE001 - arbitrary __eq__ implementations may raise
        return False


def _preview(value: Any) -> Any:
    return value if isinstance(value, (str, int, float, bool)) or value is None else str(value)


def _default_registry() -> Any:
    from veripattern.patterns.registry import get_registry

    return get_registry()
