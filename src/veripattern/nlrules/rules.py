"""Natural-language rules -> structured, reviewable contract constraints.

Pipeline: text -> interpretation -> structured rule (schema-validated) -> human review/approval -> deterministic execution.
Interpretation is a documented grammar (deterministic mode) or an explicitly configured, provider-neutral interpreter
(AI-assisted mode). Neither mode executes generated code, evaluates expressions, or approves anything by itself.
"""

from __future__ import annotations

import difflib
import json
import re
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field
from typing import Any, Protocol

from veripattern.contract.io import _check_constraints, _Problems
from veripattern.contract.model import CONSTRAINT_KEYS, ColumnContract, Contract
from veripattern.core.exceptions import ConfigurationError
from veripattern.quality.jsonable import to_jsonable

_NUM_WORDS = {w: i for i, w in enumerate(["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten", "eleven", "twelve", "thirteen", "fourteen", "fifteen", "sixteen", "seventeen", "eighteen", "nineteen", "twenty"])}
_NUM = r"(?:-?\d+(?:\.\d+)?|" + "|".join(sorted((w for w in _NUM_WORDS if w != "zero"), key=len, reverse=True)) + r"|zero)"
_VERB = r"(?:must|should|has to|have to|needs to|need to|shall|will)(?: always)?"
_BE = rf"(?:{_VERB} be|is|are|needs to be|has to be)"
_NEG_BE = r"(?:cannot be|can not be|can't be|must not be|should not be|shall not be|may not be|is not|are not|must never be)"
_SUPPORTED = [
    "<col> must be between <a> and <b>", "<col> must be greater than | at least | less than | at most <number or date>", "<col> must be positive | negative | non-negative",
    "<col> must not be empty | null | missing; <col> is required", "<col> must be one of a, b or c", "<col> must start with <prefix> [followed by <n> digits|letters]",
    "<col> must end with <suffix>", "<col> must contain <n> digits", "<col> must be unique", "<col> must be a valid email | url | uuid | <registered pattern>",
    "<col> must be at least | at most | exactly <n> characters long", "<col> must match the pattern '<regex>'", "<col> must be an integer | number | text | boolean | date",
]  # fmt: skip


class RuleInterpreter(Protocol):
    """Provider-neutral interface for optional AI-assisted interpretation.

    Implementations receive only the instruction text and the *column names* (never data) and must return a JSON-serialisable
    list of ``{"column", "constraints", "assumptions", "ambiguities", "confidence"}`` objects, or a JSON string of the same.
    VeriPattern ships no network client: a user-supplied implementation decides where (if anywhere) the text is sent.
    """

    def interpret(self, text: str, context: Mapping[str, Any]) -> Any: ...


class RuleInterpretationError(ConfigurationError):
    """The interpreter returned something that is not a valid structured rule set."""


@dataclass
class Interpretation:
    """One interpreted statement. ``rule`` is an editable dict of contract constraints."""

    original: str
    column: str | None
    rule: dict[str, Any]
    confidence: str = "high"  # high | low
    assumptions: list[str] = field(default_factory=list)
    ambiguities: list[str] = field(default_factory=list)
    status: str = "pending"  # pending | approved | rejected
    source: str = "deterministic"
    approved_by: str | None = None

    @property
    def needs_review(self) -> bool:
        return self.confidence != "high" or bool(self.ambiguities) or self.source != "deterministic"

    def to_dict(self) -> dict[str, Any]:
        return to_jsonable({"original": self.original, "column": self.column, "rule": self.rule, "confidence": self.confidence, "assumptions": self.assumptions, "ambiguities": self.ambiguities,
                            "status": self.status, "source": self.source, "needs_review": self.needs_review, "approved_by": self.approved_by})  # fmt: skip


@dataclass
class RuleSet:
    """Interpreted statements awaiting review. Only approved statements become enforced contract constraints."""

    statements: list[Interpretation]
    unsupported: list[dict[str, str]] = field(default_factory=list)
    contradictions: list[str] = field(default_factory=list)
    clarifications: list[str] = field(default_factory=list)
    columns: list[str] | None = None
    original_text: str = ""

    def __getitem__(self, i: int) -> Interpretation:
        return self.statements[i]

    def __len__(self) -> int:
        return len(self.statements)

    # review -------------------------------------------------------------------------------------------------------------
    def preview(self) -> None:
        print(self.format())

    def format(self) -> str:
        lines = [f"{len(self.statements)} interpreted rule(s) - NOTHING IS ENFORCED until approved:"]
        for i, s in enumerate(self.statements):
            flag = " [needs individual review]" if s.needs_review else ""
            lines.append(f"[{i}] ({s.status}{flag}) {s.column}: {json.dumps(to_jsonable(s.rule), ensure_ascii=False)}")
            lines.append(f"      from: {s.original!r}")
            lines.extend(f"      assumes: {a}" for a in s.assumptions)
            lines.extend(f"      ambiguous: {a}" for a in s.ambiguities)
        for u in self.unsupported:
            lines.append(f"UNSUPPORTED: {u['text']!r} - {u['reason']}")
        lines.extend(f"CONTRADICTION: {c}" for c in self.contradictions)
        lines.extend(f"CLARIFICATION NEEDED: {c}" for c in self.clarifications)
        if self.unsupported:
            lines.append("Supported statements: " + "; ".join(_SUPPORTED))
        return "\n".join(lines)

    def to_dict(self) -> dict[str, Any]:
        return {"statements": [s.to_dict() for s in self.statements], "unsupported": self.unsupported, "contradictions": self.contradictions, "clarifications": self.clarifications,
                "approval_required": True}  # fmt: skip

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), indent=2, ensure_ascii=False)

    @property
    def pending(self) -> list[int]:
        return [i for i, s in enumerate(self.statements) if s.status == "pending"]

    def approve(self, indices: Iterable[int] | None = None, *, by: str) -> None:
        """Approve specific statements by index (uncertain ones must be named explicitly)."""
        if not by:
            raise ConfigurationError("approve() requires by='<reviewer>'.")
        if self.contradictions:
            raise ConfigurationError("Resolve the contradictions first: " + "; ".join(self.contradictions))
        targets = list(indices) if indices is not None else [i for i, s in enumerate(self.statements) if s.status == "pending" and not s.needs_review]
        for i in targets:
            if not 0 <= i < len(self.statements):
                raise ConfigurationError(f"No statement with index {i}.")
            s = self.statements[i]
            if s.status == "needs_clarification" or not s.rule:
                raise ConfigurationError(f"Statement {i} needs clarification and cannot be approved: " + "; ".join(s.ambiguities))
            s.status, s.approved_by = "approved", by
        _check_set([s for s in self.statements if s.status == "approved"], self)

    def approve_all(self, *, by: str) -> list[int]:
        """Approve every *confident* pending statement; returns the indices that still need individual review."""
        self.approve(None, by=by)
        return [i for i in self.pending if self.statements[i].needs_review]

    def reject(self, index: int) -> None:
        self.statements[index].status = "rejected"

    # execution ----------------------------------------------------------------------------------------------------------
    def to_contract(self, dataset: str = "dataset", version: int | str = 1) -> Contract:
        """Approved statements become enforced constraints; pending ones are carried as unenforced proposals."""
        cols: dict[str, ColumnContract] = {}
        for s in self.statements:
            if s.column is None or s.status in {"rejected", "needs_clarification"} or not s.rule:
                continue
            col = cols.setdefault(s.column, ColumnContract(s.column))
            target = col.constraints if s.status == "approved" else col.inferred
            for key, value in s.rule.items():
                if key in CONSTRAINT_KEYS:
                    target[key] = value
            if s.original:
                col.observed.setdefault("source_statements", []).append(s.original)
        approvals = [{"approved_by": s.approved_by, "statement": s.original} for s in self.statements if s.status == "approved"]
        return Contract(dataset, version, cols, metadata={"origin": "natural-language rules", "review": "approved statements are enforced; pending statements are proposals"}, approvals=approvals)

    def validate(self, data: Any, **kwargs: Any) -> Any:
        """Validate ``data`` with the approved rules (deterministic engine; no model involved)."""
        return self.to_contract().validate(data, **kwargs)


# deterministic grammar -----------------------------------------------------------------------------------------------------------------
def _number(token: str) -> int | float:
    t = token.strip().lower()
    if t in _NUM_WORDS:
        return _NUM_WORDS[t]
    return float(t) if "." in t else int(t)


_CONTINUATION = re.compile(r"^(?:followed by|and then|and|then|with|which|that|where|but|or|only|plus)\b", re.IGNORECASE)


def _split_sentences(text: str) -> list[str]:
    """One statement per line or sentence; a wrapped line that starts with a continuation word joins the previous line."""
    statements: list[str] = []
    for block in re.split(r"\n\s*\n|;", text):
        lines: list[str] = []
        for raw in block.splitlines():
            line = raw.strip()
            if not line:
                continue
            if lines and _CONTINUATION.match(line):
                lines[-1] = f"{lines[-1].rstrip()} {line}"
            else:
                lines.append(line)
        for line in lines:
            statements.extend(p.strip() for p in re.split(r"(?<!\be\.g)(?<!\bi\.e)(?<!\betc)\.\s+(?=[A-Za-z])", line) if p.strip())
    return [re.sub(r"[\s.]+$", "", s) for s in statements if s.strip(" .")]


def _clean_subject(raw: str) -> str:
    s = raw.strip().strip("'\"` ").lower()
    s = re.sub(r"^(?:the|every|each|all|any|a|an)\s+", "", s)
    s = re.sub(r"\s+(?:field|column|value|values)$", "", s) if len(s.split()) > 1 else s
    return s


def _normalise_column(subject: str, columns: list[str] | None) -> tuple[str | None, list[str]]:
    notes: list[str] = []
    base = _clean_subject(subject)
    snake = re.sub(r"[^a-z0-9]+", "_", base).strip("_")
    variants = {snake, re.sub(r"_ids$", "_id", snake), re.sub(r"ids$", "id", snake), re.sub(r"ies$", "y", snake), re.sub(r"s$", "", snake)}
    if columns:
        lowered = {c.lower(): c for c in columns}
        for v in variants:
            if v in lowered:
                return lowered[v], notes
        close = difflib.get_close_matches(snake, list(lowered), n=1, cutoff=0.8)
        if close:
            notes.append(f"column {close[0]!r} was matched to the wording {subject.strip()!r}; confirm it is the intended column")
            return lowered[close[0]], notes
        notes.append(f"no column matches {subject.strip()!r}; known columns: {columns[:12]}")
        return snake or None, notes
    if re.search(r"ids$", snake):
        snake = re.sub(r"_?ids$", "_id", snake)
    notes.append("column name was derived from the wording (pass columns=[...] to map it onto real column names)")
    return snake or None, notes


def _list_items(text: str) -> list[Any]:
    raw = [x.strip().strip("'\"`") for x in re.split(r"\s*(?:,|\bor\b|\band\b)\s*", text) if x.strip()]
    if raw and all(re.fullmatch(r"-?\d+", x) for x in raw):
        return [int(x) for x in raw]
    if raw and all(re.fullmatch(r"-?\d+(?:\.\d+)?", x) for x in raw):
        return [float(x) for x in raw]
    return raw


_NULL_WORDS = frozenset({"empty", "blank", "null", "missing", "none", "nan", "n/a"})
_CLAUSE_START = r"(?:at least|at most|no more than|no less than|greater|more than|less than|fewer than|between|not |an? |positive|negative|non-negative|unique|one of|start|end|contain|match|valid|above|below|over|under|after|before|exactly|required|mandatory|present)"


def _interpret_clause(subject: str, predicate: str, original: str, columns: list[str] | None, negated: bool = False) -> list[Interpretation] | None:
    pred = predicate.strip().rstrip(".")
    low = pred.lower()
    column, notes = _normalise_column(subject, columns)
    if re.fullmatch(r"(?:it|this|that|they|these|those|this field|this column)", _clean_subject(subject)):
        return [Interpretation(original, None, {}, "low", [], ["The subject is a pronoun, so it is unclear which column the rule applies to."])]

    def make(rule: dict[str, Any], confidence: str = "high", assumptions: Iterable[str] = (), ambiguities: Iterable[str] = ()) -> Interpretation:
        amb = list(ambiguities)
        if columns and column not in columns:
            amb.append(f"{column!r} is not one of the known columns")
        return Interpretation(original, column, rule, confidence, [*notes, *assumptions], amb)

    m = re.fullmatch(rf"(?:{_BE}\s+)?between\s+({_NUM}|\d{{4}}-\d{{2}}-\d{{2}})\s+and\s+({_NUM}|\d{{4}}-\d{{2}}-\d{{2}})(?:\s+(?:inclusive|inclusively))?(?:\s+(characters|chars|long))?", low)
    if m and not negated:
        a, b = (m.group(1), m.group(2))
        if m.group(3):
            return [make({"min_length": int(_number(a)), "max_length": int(_number(b))}, assumptions=["The length range is inclusive."])]
        if re.fullmatch(r"\d{4}-\d{2}-\d{2}", a):
            return [make({"type": "date", "min": a, "max": b}, assumptions=["Both dates are inclusive."])]
        return [make({"min": _number(a), "max": _number(b)}, assumptions=["The range is inclusive: both end points are allowed."])]
    m = re.fullmatch(rf"(?:{_BE}\s+)?(?:an?\s+)?(?:(?:a )?date\s+)?(after|on or after|before|on or before)\s+(\d{{4}}-\d{{2}}-\d{{2}})", low)
    if m:
        key = {"after": "gt", "on or after": "min", "before": "lt", "on or before": "max"}[m.group(1)]
        return [make({"type": "date", key: m.group(2)})]
    m = re.fullmatch(rf"(?:{_BE}\s+)?(?:(greater than or equal to|more than or equal to|at least|no less than|a minimum of|minimum of|>=)|(greater than|more than|above|over|exceeds?|>)|(less than or equal to|at most|no more than|a maximum of|maximum of|up to|<=)|(less than|fewer than|below|under|<))\s+({_NUM})(?:\s+(characters|chars|long|characters long))?", low)
    if m and not negated:
        value = _number(m.group(5))
        if m.group(6):
            if m.group(2) or m.group(4):
                return [make({}, "low", ambiguities=["Strict length comparisons are ambiguous; say 'at least' or 'at most' N characters."])]
            return [make({"min_length" if m.group(1) else "max_length": int(value)})]
        key = "min" if m.group(1) else "gt" if m.group(2) else "max" if m.group(3) else "lt"
        return [make({key: value})]
    m = re.fullmatch(rf"(?:{_BE}\s+)?exactly\s+({_NUM})\s+(?:characters|chars|long|characters long)", low)
    if m:
        return [make({"length": int(_number(m.group(1)))})]
    if re.fullmatch(rf"(?:{_BE}\s+)?(?:a\s+)?positive(?: number| value)?", low) and not negated:
        return [make({"gt": 0}, assumptions=["'Positive' means greater than zero (zero is not positive)."])]
    if re.fullmatch(rf"(?:{_BE}\s+)?(?:a\s+)?negative(?: number| value)?", low) and not negated:
        return [make({"lt": 0}, assumptions=["'Negative' means less than zero."])]
    if re.fullmatch(rf"(?:{_BE}\s+)?(?:non-?negative|zero or (?:more|greater)|0 or more)", low):
        return [make({"min": 0})]
    if negated and re.fullmatch(r"(?:empty|blank|null|missing|none|nan|n/a)", low):
        rule: dict[str, Any] = {"nullable": False}
        out_notes = []
        if low in {"empty", "blank"}:
            rule["min_length"] = 1
            out_notes.append("'Empty' is interpreted for text values as a zero-length string; numbers cannot be empty strings.")
        return [make(rule, assumptions=out_notes)]
    if re.fullmatch(r"(?:required|mandatory|present|provided|filled in|filled)", low) or re.fullmatch(rf"(?:{_BE}\s+)?(?:required|mandatory|present|provided)", low):
        return [make({"nullable": False})]
    if re.fullmatch(r"(?:unique|distinct)", low) or (negated is False and re.fullmatch(rf"(?:{_BE}\s+)?(?:unique|distinct)", low)):
        return [make({"unique": True}, assumptions=["Uniqueness is checked within the validated dataset only."])]
    if re.fullmatch(r"(?:duplicated|repeated)", low) and negated:
        return [make({"unique": True})]
    m = re.fullmatch(rf"(?:{_BE}\s+)?(?:one of|either|any of|among)\s+(.+)", low)
    if m:
        items = _list_items(pred[len(pred) - len(m.group(1)):])
        key = "forbidden" if negated else "allowed"
        if len(items) < 2:
            return [make({}, "low", ambiguities=["Fewer than two values were found in the list."])]
        return [make({key: items}, assumptions=["Matching is exact and case-sensitive."])]
    if negated:
        items = _list_items(pred)
        if items and all(item.lower() in _NULL_WORDS for item in items):
            # "cannot be empty or missing" names several kinds of absence; it is not a list of forbidden literal values
            rule = {"nullable": False}
            if any(item.lower() in {"empty", "blank"} for item in items):
                rule["min_length"] = 1
            return [make(rule, assumptions=["'Empty' is interpreted for text values as a zero-length string; 'missing'/'null' mean no value."])]
        m = re.fullmatch(r"(?:one of\s+)?(.+)", low)
        if m and ("," in low or " or " in low):
            return [make({"forbidden": items}, assumptions=["Matching is exact and case-sensitive."])]
    m = re.fullmatch(r"(?:start|begin)s? with\s+['\"`]?(.+?)['\"`]?(?:\s+followed by\s+(" + _NUM + r")\s+(digits?|letters?|characters?|numbers?))?", pred, flags=re.IGNORECASE)
    if m and not negated:
        prefix = m.group(1)
        if m.group(2):
            n = int(_number(m.group(2)))
            cls = {"digit": "[0-9]", "letter": "[A-Za-z]", "character": ".", "number": "[0-9]"}[m.group(3).lower().rstrip("s")]
            return [make({"type": "string", "pattern": f"^{re.escape(prefix).replace(chr(92) + '-', '-')}{cls}{{{n}}}$"}, assumptions=[f"The value is exactly {prefix!r} followed by {n} {m.group(3).lower()} and nothing else (ASCII digits/letters)."], ambiguities=[] if cls != "." else ["'characters' allows any character."])]
        return [make({"prefix": prefix}, assumptions=["The prefix match is case-sensitive."])]
    m = re.fullmatch(r"(?:end)s? with\s+['\"`]?(.+?)['\"`]?", pred, flags=re.IGNORECASE)
    if m and not negated:
        return [make({"suffix": m.group(1)}, assumptions=["The suffix match is case-sensitive."])]
    m = re.fullmatch(rf"(?:contain|have|consist of|be made of)s?\s+(?:exactly\s+)?({_NUM})\s+(digits?|letters?)(?:\s+only)?", low)
    if m and not negated:
        n = int(_number(m.group(1)))
        cls = "[0-9]" if m.group(2).startswith("digit") else "[A-Za-z]"
        return [make({"type": "string", "pattern": f"^{cls}{{{n}}}$"}, "low", [f"Interpreted as exactly {n} {m.group(2)} and nothing else."], ["'Contain' could also mean 'at least that many' or 'among other characters'; confirm the exact format."])]
    m = re.fullmatch(r"(?:match|matches|conform to)\s+(?:the\s+)?(?:pattern|regex|regular expression)\s+['\"`](.+)['\"`]", pred, flags=re.IGNORECASE)
    if m and not negated:
        try:
            re.compile(m.group(1))
        except re.error as exc:
            return [make({}, "low", ambiguities=[f"The regular expression is invalid: {exc}"])]
        from veripattern.quality.regex_safety import unsafe_regex_reason

        hazard = unsafe_regex_reason(m.group(1))
        if hazard:
            return [make({}, "low", ambiguities=[f"The regular expression is not accepted: it {hazard}."])]
        return [make({"pattern": m.group(1)}, assumptions=["The pattern must match the whole value."])]
    m = re.fullmatch(rf"(?:{_BE}\s+)?(?:a\s+|an\s+)?valid\s+(.+)", low)
    if m and not negated:
        from veripattern.patterns import get_registry

        name = m.group(1).strip().replace(" ", "_")
        reg = get_registry()
        hits = [p.full_name for p in reg.search(m.group(1))]
        if reg.has(name):
            return [make({"semantic_type": reg.get(name).full_name}, assumptions=["Semantic types check format only, not that the thing exists."])]
        if len(hits) == 1:
            return [make({"semantic_type": hits[0]}, "low", [f"Matched the wording to semantic type {hits[0]!r}; format-only check."], [f"Confirm {hits[0]!r} is the intended type."])]
        return [make({}, "low", ambiguities=[f"'{m.group(1)}' matches " + (f"several semantic types {hits[:5]}" if hits else "no registered semantic type") + "; name one explicitly."])]
    m = re.fullmatch(rf"(?:{_BE}\s+)?(?:an?\s+)?(integers?|whole numbers?|numbers?|numeric|texts?|strings?|booleans?|dates?|datetimes?|timestamps?)", low)
    if m and not negated:
        word = m.group(1).rstrip("s") if m.group(1) not in {"numeric"} else "numeric"
        mapping = {"integer": "integer", "whole number": "integer", "number": "number", "numeric": "number", "text": "string", "string": "string", "boolean": "boolean", "date": "date", "datetime": "datetime", "timestamp": "datetime"}
        return [make({"type": mapping.get(word, "number")})]
    return None


_NEG_RE = re.compile(rf"^(?P<subj>.+?)\s+{_NEG_BE}\s+(?P<pred>.+)$", re.IGNORECASE)
_POS_RE = re.compile(rf"^(?P<subj>.+?)\s+(?:{_BE}|{_VERB})\s+(?P<pred>.+)$", re.IGNORECASE)


def _interpret_sentence(sentence: str, columns: list[str] | None) -> list[Interpretation] | None:
    s = sentence.strip()
    neg = _NEG_RE.match(s)
    negated = neg is not None
    match = neg or _POS_RE.match(s)
    if match is None:
        return None
    subject, predicate = match.group("subj"), match.group("pred")
    out: list[Interpretation] = []
    for position, part in enumerate(_split_clauses(predicate)):
        got = _interpret_clause(subject, part, s, columns, negated and position == 0)
        if got is None:
            return None
        out.extend(got)
    return out


def _split_clauses(predicate: str) -> list[str]:
    pieces = re.split(rf"\s+and\s+(?=(?:{_BE}\s+)?{_CLAUSE_START})|,\s*(?:and\s+)?(?=(?:{_BE}\s+)?{_CLAUSE_START})", predicate, flags=re.IGNORECASE)
    cleaned = [p.strip() for p in pieces if p.strip()]
    if len(cleaned) > 1 and re.match(r"between\s+\S+$", cleaned[0], flags=re.IGNORECASE):  # 'between 18 and 100' must stay together
        return [predicate]
    return cleaned or [predicate]


def _check_set(statements: list[Interpretation], ruleset: RuleSet | None = None) -> list[str]:
    """Detect contradictions among the given statements (per column)."""
    by_col: dict[str, dict[str, Any]] = {}
    problems: list[str] = []
    for s in statements:
        if s.column is None:
            continue
        merged = by_col.setdefault(s.column, {})
        for key, value in s.rule.items():
            if key in merged and merged[key] != value and key in {"min", "max", "gt", "lt", "length", "min_length", "max_length", "type", "prefix", "suffix", "pattern", "allowed", "semantic_type"}:
                problems.append(f"{s.column}: conflicting {key} values {merged[key]!r} and {value!r}")
            merged[key] = value
    for col, r in by_col.items():
        lo = r.get("min", r.get("gt"))
        hi = r.get("max", r.get("lt"))
        try:
            if lo is not None and hi is not None and (lo > hi or (lo == hi and ("gt" in r or "lt" in r))):
                problems.append(f"{col}: the lower bound {lo!r} is not below the upper bound {hi!r}, so no value can satisfy both")
        except TypeError:
            pass
        if r.get("min_length") is not None and r.get("max_length") is not None and r["min_length"] > r["max_length"]:
            problems.append(f"{col}: min_length {r['min_length']} exceeds max_length {r['max_length']}")
        allowed = r.get("allowed")
        if allowed:
            try:
                kept = [v for v in allowed if (lo is None or v >= lo) and (hi is None or v <= hi)]
                if not kept:
                    problems.append(f"{col}: none of the allowed values satisfy the numeric bounds")
            except TypeError:
                pass
    if ruleset is not None:
        for p in problems:
            if p not in ruleset.contradictions:
                ruleset.contradictions.append(p)
    return problems


def _validate_ai_item(item: Any, columns: list[str] | None, index: int) -> Interpretation:
    if not isinstance(item, Mapping):
        raise RuleInterpretationError(f"Interpreter output item {index} must be an object, got {type(item).__name__}.")
    allowed_keys = {"column", "constraints", "assumptions", "ambiguities", "confidence", "original"}
    extra = set(item) - allowed_keys
    if extra:
        raise RuleInterpretationError(f"Interpreter output item {index} has unsupported keys {sorted(extra)}; allowed: {sorted(allowed_keys)}.")
    column = item.get("column")
    constraints = item.get("constraints")
    if not isinstance(column, str) or not column:
        raise RuleInterpretationError(f"Interpreter output item {index} needs a non-empty 'column'.")
    if not isinstance(constraints, Mapping) or not constraints:
        raise RuleInterpretationError(f"Interpreter output item {index} needs a non-empty 'constraints' object.")
    unsupported = [k for k in constraints if k not in CONSTRAINT_KEYS]
    if unsupported:
        raise RuleInterpretationError(f"Interpreter output item {index} uses unsupported rule types {unsupported}. Supported: {list(CONSTRAINT_KEYS)}.")
    problems = _Problems()
    _check_constraints(f"item[{index}].constraints", constraints, problems)
    if problems.items:
        loc, msg = problems.items[0]
        raise RuleInterpretationError(f"Interpreter output is invalid at {loc}: {msg}")
    for key in ("assumptions", "ambiguities"):
        if not isinstance(item.get(key, []), list) or not all(isinstance(x, str) for x in item.get(key, [])):
            raise RuleInterpretationError(f"Interpreter output item {index}: {key} must be a list of strings.")
    ambiguities = list(item.get("ambiguities", []))
    if columns and column not in columns:
        ambiguities.append(f"{column!r} is not one of the known columns")
    return Interpretation(str(item.get("original", "")), column, dict(constraints), "low" if item.get("confidence") != "high" else "high", list(item.get("assumptions", [])), ambiguities, "pending", "ai")


def from_text(
    text: str,
    *,
    columns: Iterable[str] | None = None,
    mode: str = "deterministic",
    interpreter: RuleInterpreter | Callable[[str, Mapping[str, Any]], Any] | None = None,
    use_ai_for_unsupported: bool = False,
) -> RuleSet:
    """Interpret plain-English validation statements into a reviewable :class:`RuleSet`.

    ``mode="deterministic"`` uses the documented grammar (see ``docs/data-quality/nl-rules.md``); unsupported clauses are
    reported, not guessed. ``mode="ai"`` requires an explicit ``interpreter`` (nothing is sent anywhere by default); it
    receives only the text and column names, must return schema-valid structured rules, and every result still requires
    individual human approval. With ``use_ai_for_unsupported=True`` the deterministic parser runs first and only the
    sentences it could not interpret are given to the interpreter.
    """
    if mode not in {"deterministic", "ai"}:
        raise ConfigurationError("mode must be 'deterministic' or 'ai'.")
    cols = list(columns) if columns is not None else None
    ruleset = RuleSet([], columns=cols, original_text=text)
    if not isinstance(text, str) or not text.strip():
        raise ConfigurationError("Provide the rules as non-empty text.")
    sentences = _split_sentences(text)
    if mode == "ai":
        _run_interpreter(text, cols, interpreter, ruleset)
    else:
        leftovers: list[str] = []
        for sentence in sentences:
            got = _interpret_sentence(sentence, cols)
            if got is None:
                leftovers.append(sentence)
                ruleset.unsupported.append({"text": sentence, "reason": "This statement is not in the supported grammar and was not guessed."})
                continue
            for item in got:
                if not item.rule:
                    ruleset.clarifications.append(f"{sentence!r}: " + "; ".join(item.ambiguities))
                ruleset.statements.append(item)
        if leftovers and use_ai_for_unsupported:
            ruleset.unsupported = []
            _run_interpreter("\n".join(leftovers), cols, interpreter, ruleset)
    ruleset.statements = [s for s in ruleset.statements if s.rule or s.ambiguities]
    for s in ruleset.statements:
        if not s.rule:
            s.status = "needs_clarification"
    _check_set([s for s in ruleset.statements if s.rule], ruleset)
    return ruleset


def _run_interpreter(text: str, cols: list[str] | None, interpreter: Any, ruleset: RuleSet) -> None:
    if interpreter is None:
        raise ConfigurationError(
            "mode='ai' needs an explicit interpreter=. VeriPattern includes no AI client and sends nothing anywhere by default; "
            "pass an object with .interpret(text, context) (or a callable) that you control."
        )
    context = {"columns": cols or [], "supported_constraints": list(CONSTRAINT_KEYS), "note": "only this text and the column names are provided; no data"}
    raw = interpreter.interpret(text, context) if hasattr(interpreter, "interpret") else interpreter(text, context)
    if isinstance(raw, str):
        try:
            raw = json.loads(raw)
        except json.JSONDecodeError as exc:
            raise RuleInterpretationError(f"The interpreter must return JSON; got unparseable text ({exc.msg}). Request structured output from your provider.") from exc
    if isinstance(raw, Mapping):
        if "rules" not in raw:
            raise RuleInterpretationError("The interpreter must return a list of rule objects (or {'rules': [...], 'clarifications': [...]}).")
        ruleset.clarifications.extend(str(c) for c in raw.get("clarifications", []))
        raw = raw["rules"]
    if not isinstance(raw, list):
        raise RuleInterpretationError("The interpreter must return a list of rule objects (or {'rules': [...], 'clarifications': [...]}).")
    for i, item in enumerate(raw):
        ruleset.statements.append(_validate_ai_item(item, cols, i))
