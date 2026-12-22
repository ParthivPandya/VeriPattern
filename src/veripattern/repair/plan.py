"""Explainable, non-destructive data repair.

``suggest_repairs`` only *proposes* transformations (a dry run). Nothing changes until ``plan.apply(approved=[...])`` is
called with explicit approvals, and the original data object is never modified. Repairs never invent values, never
remove leading zeros from identifiers, never treat ambiguous dates as an established format and never discard records.
"""

from __future__ import annotations

import datetime as dt
import json
import re
import unicodedata
from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from typing import Any

from veripattern.core.exceptions import ConfigurationError, UnsupportedInputError
from veripattern.quality.jsonable import to_jsonable
from veripattern.quality.results import ValidationResult
from veripattern.quality.table import Table, _library
from veripattern.quality.values import is_missing

REVERSIBLE = "reversible_normalization"
LOSSY = "potentially_lossy_transformation"
BUSINESS = "requires_explicit_business_knowledge"
MANUAL = "requires_manual_review"
UNSUPPORTED = "unsupported_automatic_repair"
CLASSIFICATIONS = (REVERSIBLE, LOSSY, BUSINESS, MANUAL, UNSUPPORTED)

ORDER = [
    "normalize_unicode", "trim_whitespace", "collapse_whitespace", "standardize_missing_tokens", "normalize_semantic_format", "normalize_category_case",
    "convert_numeric_strings", "convert_boolean_strings", "standardize_dates", "convert_units", "flag_duplicate_rows", "quarantine_invalid_records",
]  # fmt: skip
DEFAULT_MISSING_TOKENS = ("n/a", "N/A", "null", "NULL", "None", "none", "nan", "NaN")
_BOOL_PAIRS = ({"true", "false"}, {"yes", "no"}, {"y", "n"}, {"t", "f"}, {"on", "off"})
_INT = re.compile(r"-?(?:0|[1-9][0-9]*)")
_FLOAT = re.compile(r"-?(?:0|[1-9][0-9]*)\.[0-9]+")
_ISO_DATE = re.compile(r"[0-9]{4}-[0-9]{2}-[0-9]{2}")
_SLASH_DATE = re.compile(r"([0-9]{1,2})([/.-])([0-9]{1,2})\2([0-9]{4})")


class RepairNotApplicable(ConfigurationError):
    """The requested operation cannot be applied automatically."""


@dataclass
class RepairOperation:
    operation: str
    column: str | None
    description: str
    reason: str
    classification: str
    affected: int
    examples: list[tuple[Any, Any]] = field(default_factory=list)
    impact: str = ""
    information_loss: str | None = None
    reversible: bool = True
    requires_confirmation: bool = False
    assumptions: list[str] = field(default_factory=list)
    params: dict[str, Any] = field(default_factory=dict)
    depends_on: list[str] = field(default_factory=list)
    automatic: bool = True

    @property
    def op_id(self) -> str:
        return f"{self.operation}:{self.column}" if self.column else self.operation

    def to_dict(self, *, include_examples: bool = True) -> dict[str, Any]:
        out: dict[str, Any] = {
            "id": self.op_id, "operation": self.operation, "column": self.column, "description": self.description, "reason": self.reason,
            "classification": self.classification, "affected_records": self.affected, "estimated_impact": self.impact,
            "potential_information_loss": self.information_loss, "reversible": self.reversible, "requires_confirmation": self.requires_confirmation,
            "assumptions": list(self.assumptions), "automatic": self.automatic, "depends_on": list(self.depends_on), "params": self.params,
        }  # fmt: skip
        if include_examples:
            out["examples"] = [{"before": b, "after": a} for b, a in self.examples]
        return to_jsonable(out)


@dataclass(frozen=True)
class RepairConfig:
    missing_tokens: tuple[str, ...] = DEFAULT_MISSING_TOKENS
    max_examples: int = 3
    category_max_distinct: int = 50
    category_max_ratio: float = 0.5
    unit_conversions: tuple[Mapping[str, Any], ...] = ()  # e.g. {"column": "price", "multiply": 0.01, "name": "cents_to_dollars"}
    date_formats: Mapping[str, str] | None = None  # explicit per-column strptime format, e.g. {"signup": "%d/%m/%Y"}
    max_audit_rows: int = 200_000


# detection -------------------------------------------------------------------------------------------------------------------------
def _strings(values: list[Any]) -> list[tuple[int, str]]:
    return [(i, v) for i, v in enumerate(values) if isinstance(v, str)]


def _examples(pairs: Iterable[tuple[Any, Any]], n: int) -> list[tuple[Any, Any]]:
    out: list[tuple[Any, Any]] = []
    seen: set[Any] = set()
    for b, a in pairs:
        if b not in seen:
            seen.add(b)
            out.append((b, a))
        if len(out) >= n:
            break
    return out


def _simple_op(name: str, column: str, values: list[Any], fn: Any, description: str, reason: str, classification: str, cfg: RepairConfig, *, loss: str | None, reversible: bool = True, assumptions: Iterable[str] = (), confirm: bool = False, depends: Iterable[str] = ()) -> tuple[RepairOperation | None, list[Any]]:  # fmt: skip
    new = list(values)
    changed = 0
    ex: list[tuple[str, str]] = []
    for i, v in enumerate(values):
        if isinstance(v, str):
            r = fn(v)
            if r != v:
                new[i] = r
                changed += 1
                ex.append((v, r))
    if not changed:
        return None, values
    op = RepairOperation(name, column, description, reason, classification, changed, _examples(ex, cfg.max_examples), f"{changed} value(s) change; no rows are added or removed.", loss, reversible, confirm, list(assumptions), {}, list(depends))
    return op, new


def _detect_column(name: str, values: list[Any], cfg: RepairConfig, registry: Any) -> list[RepairOperation]:
    ops: list[RepairOperation] = []
    cur = values

    def take(res: tuple[RepairOperation | None, list[Any]]) -> None:
        nonlocal cur
        op, new = res
        if op is not None:
            ops.append(op)
            cur = new

    if not _strings(cur):
        return ops
    take(_simple_op("normalize_unicode", name, cur, lambda s: unicodedata.normalize("NFC", s), "Normalise Unicode to NFC", "Equivalent characters are stored with different code-point sequences (e.g. 'é' as e + combining accent), which breaks matching.", REVERSIBLE, cfg, loss="None for canonically equivalent text; compatibility forms (NFKC) are never applied."))  # fmt: skip
    take(_simple_op("trim_whitespace", name, cur, lambda s: s.strip(), "Strip leading and trailing whitespace", "Invisible leading/trailing spaces make equal values compare as different.", REVERSIBLE, cfg, loss="The removed whitespace is not retained in the data (it is kept in the audit log).", assumptions=["Surrounding whitespace carries no meaning in this column."]))  # fmt: skip
    if not any("\n" in v for _, v in _strings(cur)):
        take(_simple_op("collapse_whitespace", name, cur, lambda s: re.sub(r"\s{2,}", " ", s), "Collapse repeated whitespace into one space", "Repeated inner spaces are usually typing or export artefacts.", REVERSIBLE, cfg, loss="Original spacing is lost (kept in the audit log).", assumptions=["Column holds single-line values."], depends=["trim_whitespace"]))  # fmt: skip
    ops.extend(_missing_tokens(name, cur, cfg))
    if ops and ops[-1].operation == "standardize_missing_tokens":
        mapping = ops[-1].params["tokens"]
        cur = [None if isinstance(v, str) and v in mapping else v for v in cur]
    sem = _semantic_normalizer(name, cur, cfg, registry)
    if sem is not None:
        ops.append(sem[0])
        cur = sem[1]
    cat = _category_case(name, cur, cfg)
    if cat is not None:
        ops.append(cat[0])
        cur = cat[1]
    for detector in (_numeric_strings, _boolean_strings, _dates):
        found = detector(name, cur, cfg)
        ops.extend(found[0])
        if found[1] is not None:
            cur = found[1]
    return ops


def _missing_tokens(name: str, values: list[Any], cfg: RepairConfig) -> list[RepairOperation]:
    tokens = set(cfg.missing_tokens)
    counts = Counter(v for v in values if isinstance(v, str) and v in tokens)
    if not counts:
        return []
    affected = sum(counts.values())
    return [RepairOperation("standardize_missing_tokens", name, f"Replace placeholder text {sorted(counts)} with a real missing value", "Placeholders such as 'N/A' hide missing data from null checks and statistics.", BUSINESS, affected,
                            [(t, "<missing>") for t in sorted(counts)[: cfg.max_examples]], f"{affected} value(s) become missing.", "The placeholder text is replaced by a null; if it was a genuine value (e.g. a code), meaning is lost.", True, True,
                            ["The listed tokens never denote real values in this column."], {"tokens": sorted(counts)}, ["trim_whitespace"])]  # fmt: skip


def _semantic_normalizer(name: str, values: list[Any], cfg: RepairConfig, registry: Any) -> tuple[RepairOperation, list[Any]] | None:
    present = [v for v in values if isinstance(v, str) and v.strip()]
    if len(present) < 3:
        return None
    reg = registry
    best = None
    for p in reg.list():
        if p.normalizer is None or p.category == "business_identifier":
            continue
        share = sum(1 for v in present if p.matches(v.strip())) / len(present)
        if share >= 0.9:
            best = p
            break
    if best is None:
        return None
    new = list(values)
    ex: list[tuple[str, str]] = []
    changed = 0
    for i, v in enumerate(values):
        if isinstance(v, str) and best.matches(v.strip()):
            r = best.normalize(v.strip()) if v == v.strip() else v  # whitespace is handled by trim_whitespace
            if r != v:
                new[i] = r
                changed += 1
                ex.append((v, r))
    if not changed:
        return None
    lossy = best.name == "email"
    op = RepairOperation("normalize_semantic_format", name, f"Normalise {best.name} values to their canonical form", f"Values of type {best.name} appear in several textual forms.", LOSSY if lossy else REVERSIBLE, changed, _examples(ex, cfg.max_examples),
                         f"{changed} value(s) change.", ("Letter case of the original value is lost (kept in the audit log). Strictly, the local part of an email address may be case-sensitive." if lossy else None), True, lossy,
                         [f"The column holds {best.name} values."], {"semantic_type": best.name}, ["trim_whitespace"])  # fmt: skip
    return op, new


def _category_case(name: str, values: list[Any], cfg: RepairConfig) -> tuple[RepairOperation, list[Any]] | None:
    strs = [v for v in values if isinstance(v, str)]
    if len(strs) < 4:
        return None
    counts = Counter(strs)
    if len(counts) > cfg.category_max_distinct or (len(strs) >= 20 and len(counts) / len(strs) > cfg.category_max_ratio):
        return None
    groups: dict[str, Counter[str]] = defaultdict(Counter)
    for v, c in counts.items():
        groups[v.strip().casefold()][v] += c
    mapping: dict[str, str] = {}
    for variants in groups.values():
        if len(variants) > 1:
            canonical = min(variants.items(), key=lambda kv: (-kv[1], kv[0]))[0]
            mapping.update({v: canonical for v in variants if v != canonical})
    if not mapping:
        return None
    new = [mapping.get(v, v) if isinstance(v, str) else v for v in values]
    changed = sum(1 for a, b in zip(values, new, strict=True) if a != b)
    op = RepairOperation("normalize_category_case", name, "Unify category spellings that differ only by letter case", "The same category is written in several capitalisations, splitting its counts.", LOSSY, changed, _examples(((k, v) for k, v in mapping.items()), cfg.max_examples),
                         f"{len(mapping)} variant(s) merge into their most frequent spelling.", "Original capitalisation of the merged variants is lost (kept in the audit log).", True, True,
                         ["Variants differing only by case denote the same category (not true for e.g. units 'Mb' vs 'MB' or case-sensitive codes)."], {"mapping": mapping}, ["trim_whitespace"])  # fmt: skip
    return op, new


def _numeric_strings(name: str, values: list[Any], cfg: RepairConfig) -> tuple[list[RepairOperation], list[Any] | None]:
    strs = [v for _, v in _strings(values) if v != ""]
    if not strs or any(not isinstance(v, str) for v in values if not is_missing(v)):
        return [], None
    ops: list[RepairOperation] = []
    if all(_INT.fullmatch(v) for v in strs):
        new = [int(v) if isinstance(v, str) and v != "" else v for v in values]
        return [RepairOperation("convert_numeric_strings", name, "Convert text integers to integers", "Numbers stored as text sort and aggregate incorrectly.", REVERSIBLE, len(strs), _examples(((v, int(v)) for v in strs), cfg.max_examples),
                                f"{len(strs)} value(s) change type from text to integer.", "None: every value is a plain integer without leading zeros or signs that would be lost.", True, False, ["Digits denote a quantity, not an identifier."], {"kind": "int"}, ["trim_whitespace"])], new  # fmt: skip
    if all(_FLOAT.fullmatch(v) or _INT.fullmatch(v) for v in strs):
        lossy = any(repr(float(v)) != v for v in strs)
        new = [float(v) if isinstance(v, str) and v != "" else v for v in values]
        return [RepairOperation("convert_numeric_strings", name, "Convert text numbers to floating-point numbers", "Numbers stored as text sort and aggregate incorrectly.", LOSSY if lossy else REVERSIBLE, len(strs), _examples(((v, float(v)) for v in strs), cfg.max_examples),
                                f"{len(strs)} value(s) change type from text to float.", "Trailing zeros / precision beyond float64 are not preserved." if lossy else None, True, lossy, ["Values are measurements, not identifiers."], {"kind": "float"}, ["trim_whitespace"])], new  # fmt: skip
    leading = [v for v in strs if re.fullmatch(r"[0-9]+", v) and len(v) > 1 and v.startswith("0")]
    if leading and all(re.fullmatch(r"[0-9]+", v) for v in strs):
        ops.append(RepairOperation("keep_text_identifiers", name, "Keep digit strings with leading zeros as text", "Leading zeros are significant in identifiers (zip codes, account numbers); converting would corrupt them.", MANUAL, len(leading), [(leading[0], leading[0])], "No change proposed.", None, True, False, [], {}, [], False))  # fmt: skip
    if all(re.fullmatch(r"-?[0-9]{1,3}(,[0-9]{3})+(\.[0-9]+)?|-?[0-9]+([.,][0-9]+)?", v) for v in strs) and any("," in v for v in strs):
        ops.append(RepairOperation("review_decimal_separators", name, "Review numbers containing commas", "'1,234' is a thousands separator in some locales and a decimal comma in others; the locale cannot be inferred from values.", MANUAL, sum(1 for v in strs if "," in v), [], "No change proposed.", None, True, False, [], {}, [], False))  # fmt: skip
    return ops, None


def _boolean_strings(name: str, values: list[Any], cfg: RepairConfig) -> tuple[list[RepairOperation], list[Any] | None]:
    strs = [v for _, v in _strings(values)]
    if not strs or any(not isinstance(v, str) for v in values if not is_missing(v)):
        return [], None
    lowered = {v.strip().casefold() for v in strs}
    pair = next((p for p in _BOOL_PAIRS if lowered <= p and len(lowered) >= 1), None)
    if pair is None or len(strs) < 2:
        return [], None
    truthy = {"true", "yes", "y", "t", "on"}
    new = [(v.strip().casefold() in truthy) if isinstance(v, str) else v for v in values]
    return [RepairOperation("convert_boolean_strings", name, "Convert text flags to booleans", f"All values come from the closed vocabulary {sorted(pair)}.", REVERSIBLE, len(strs), _examples(((v, v.strip().casefold() in truthy) for v in strs), cfg.max_examples),
                            f"{len(strs)} value(s) change type from text to boolean.", "The original spelling ('Yes', 'Y', ...) is not kept in the data (kept in the audit log).", True, False, ["Values from this vocabulary mean true/false; '1'/'0' are deliberately excluded as ambiguous."], {"truthy": sorted(truthy & pair)}, ["trim_whitespace"])], new  # fmt: skip


def _parse_slash(v: str) -> tuple[int, int, int, str] | None:
    m = _SLASH_DATE.fullmatch(v)
    return (int(m.group(1)), int(m.group(3)), int(m.group(4)), m.group(2)) if m else None


def _dates(name: str, values: list[Any], cfg: RepairConfig) -> tuple[list[RepairOperation], list[Any] | None]:
    strs = [v for _, v in _strings(values) if v != ""]
    if not strs or any(not isinstance(v, str) for v in values if not is_missing(v)):
        return [], None
    explicit = (cfg.date_formats or {}).get(name)
    if explicit:
        try:
            parsed = [dt.datetime.strptime(v, explicit).date() for v in strs]
        except ValueError:
            return [RepairOperation("review_date_format", name, f"Values do not all match the configured format {explicit!r}", "Some values do not parse with the format you configured.", MANUAL, len(strs), [], "No change proposed.", None, True, False, [], {}, [], False)], None
        fmt = explicit
        new = [dt.datetime.strptime(v, fmt).date().isoformat() if isinstance(v, str) and v != "" else v for v in values]
        return [RepairOperation("standardize_dates", name, f"Convert dates from {fmt!r} to ISO 8601", "A single, explicitly configured format was supplied.", REVERSIBLE, len(strs), _examples(((v, p.isoformat()) for v, p in zip(strs, parsed, strict=True)), cfg.max_examples),
                                f"{len(strs)} value(s) rewritten as YYYY-MM-DD.", "Original text format is not kept in the data.", True, False, [f"All values use {fmt!r} (you configured it)."], {"format": fmt}, ["trim_whitespace"])], new  # fmt: skip
    if all(_ISO_DATE.fullmatch(v) for v in strs):
        return [], None
    slash = [(_parse_slash(v), v) for v in strs]
    if all(p is not None for p, _ in slash):
        seps = {p[3] for p, _ in slash if p}
        first_gt12 = any(p[0] > 12 for p, _ in slash if p)
        second_gt12 = any(p[1] > 12 for p, _ in slash if p)
        if len(seps) == 1 and first_gt12 != second_gt12:
            sep = seps.pop()
            order = "%d" + sep + "%m" + sep + "%Y" if first_gt12 else "%m" + sep + "%d" + sep + "%Y"
            try:
                new = [dt.datetime.strptime(v, order).date().isoformat() if isinstance(v, str) and v != "" else v for v in values]
            except ValueError:
                return [], None
            return [RepairOperation("standardize_dates", name, f"Convert dates from {order!r} to ISO 8601", "The day/month order is established by values whose first or second field exceeds 12.", REVERSIBLE, len(strs), _examples(((v, dt.datetime.strptime(v, order).date().isoformat()) for v in strs), cfg.max_examples),
                                    f"{len(strs)} value(s) rewritten as YYYY-MM-DD.", "Original text format is not kept in the data.", True, False, [f"Every value follows {order!r}; the order was inferred from values greater than 12."], {"format": order}, ["trim_whitespace"])], new  # fmt: skip
        reason = "Both day-first and month-first readings are possible" if not (first_gt12 or second_gt12) else "Values contradict each other: some have a first field > 12 and others a second field > 12"
        return [RepairOperation("review_date_format", name, "Dates cannot be standardised automatically", f"{reason}; guessing would silently swap days and months.", MANUAL, len(strs), [], "No change proposed. Configure RepairConfig(date_formats={column: format}) if you know the format.", None, True, False, [], {}, [], False)], None  # fmt: skip
    return [], None


# plan ----------------------------------------------------------------------------------------------------------------------------------
@dataclass
class AuditEntry:
    sequence: int
    operation: str
    column: str | None
    rows_changed: int
    approved_by: str | None

    def to_dict(self) -> dict[str, Any]:
        return {"sequence": self.sequence, "operation": self.operation, "column": self.column, "rows_changed": self.rows_changed, "approved_by": self.approved_by}


class RepairPlan:
    """A reviewable set of proposed repairs. Applying it returns a *new* dataset of the same kind."""

    def __init__(self, operations: list[RepairOperation], data: Any, table: Table, config: RepairConfig, warnings: list[str] | None = None, contract: Any = None) -> None:
        self.operations = operations
        self.warnings = warnings or []
        self.config = config
        self._data = data
        self._table = table
        self._contract = contract
        self.audit_log: list[AuditEntry] = []
        self.originals: dict[tuple[str, str], dict[int, Any]] = {}
        self.quarantined: Any = None
        self.last_validation: dict[str, ValidationResult] | None = None
        self._unrecoverable: set[str] = set()

    @property
    def automatic(self) -> list[RepairOperation]:
        return [o for o in self.operations if o.automatic]

    def by_name(self, name: str) -> list[RepairOperation]:
        return [o for o in self.operations if o.operation == name or o.op_id == name]

    def summary(self) -> str:
        if not self.operations:
            return "No repairs suggested."
        lines = [f"{len(self.operations)} suggested repair(s) (dry run: nothing has been changed):"]
        for o in self.operations:
            flag = "" if o.automatic else " [review only]"
            lines.append(f"- {o.op_id}{flag}: {o.description} ({o.affected} record(s)); {o.classification.replace('_', ' ')}" + (" - needs explicit approval" if o.requires_confirmation else ""))
            lines.append(f"    why: {o.reason}")
            if o.information_loss:
                lines.append(f"    potential loss: {o.information_loss}")
            if o.examples:
                lines.append("    e.g.: " + "; ".join(f"{b!r} -> {a!r}" for b, a in o.examples))
            lines.extend(f"    assumes: {a}" for a in o.assumptions)
        lines.extend(f"warning: {w}" for w in self.warnings)
        lines.append("Apply with plan.apply(approved=[...]); operations that need confirmation must be named explicitly.")
        return "\n".join(lines)

    def show(self) -> None:
        print(self.summary())

    def dry_run(self) -> dict[str, Any]:
        return self.to_dict()

    def to_dict(self, *, include_examples: bool = True) -> dict[str, Any]:
        return {"format": "veripattern.repair-plan", "format_version": 1, "dry_run_default": True, "operations": [o.to_dict(include_examples=include_examples) for o in self.operations], "warnings": self.warnings,
                "audit_log": [a.to_dict() for a in self.audit_log]}  # fmt: skip

    def to_json(self, *, include_examples: bool = False, indent: int = 2) -> str:
        return json.dumps(self.to_dict(include_examples=include_examples), indent=indent, ensure_ascii=False, allow_nan=False)

    def _expand(self, approved: Iterable[str] | str) -> list[RepairOperation]:
        if isinstance(approved, str):
            if approved == "reversible":
                return [o for o in self.automatic if o.classification == REVERSIBLE and not o.requires_confirmation]
            approved = [approved]
        selected: list[RepairOperation] = []
        for token in approved:
            matches = self.by_name(token)
            if not matches:
                known = sorted({o.operation for o in self.operations} | {o.op_id for o in self.operations})
                raise ConfigurationError(f"No suggested repair matches {token!r}. Suggested: {known}.")
            for op in matches:
                if not op.automatic:
                    raise RepairNotApplicable(f"{op.op_id} is review-only ({op.classification.replace('_', ' ')}): {op.reason} It cannot be applied automatically.")
                if op not in selected:
                    selected.append(op)
        return selected

    def apply(self, approved: Iterable[str] | str, *, data: Any = None, by: str | None = None, validate_with: Any = None) -> Any:
        """Apply approved operations and return the repaired dataset (a new object; the input is untouched).

        ``approved`` names operations (``"trim_whitespace"`` = every column) or exact ids (``"trim_whitespace:email"``). The
        string ``"reversible"`` approves every proposed reversible normalisation that needs no confirmation.
        ``validate_with`` (contract or rules dict) records before/after validation in ``last_validation``.
        """
        chosen = self._expand(approved)
        base = self._table if data is None else _as_table(data)
        source = self._data if data is None else data
        selected = sorted(chosen, key=lambda o: (ORDER.index(o.operation) if o.operation in ORDER else 99, o.column or ""))
        for op in selected:
            missing = [d for d in op.depends_on if not any(o in selected for o in self.operations if o.operation == d and o.column == op.column)]
            if missing and any(o.operation == d and o.column == op.column for d in missing for o in self.operations):
                self.warnings.append(f"{op.op_id} was proposed assuming {missing} would also be applied; fewer values may change without it.")
        columns = {n: list(base.column(n)) for n in base.columns}
        extra: dict[str, list[Any]] = {}
        quarantine_rows: list[int] = []
        for seq, op in enumerate(selected, 1):
            if op.operation == "flag_duplicate_rows":
                extra["_vp_duplicate_row"] = _duplicate_flags(columns)
                self.audit_log.append(AuditEntry(seq, op.operation, None, sum(extra["_vp_duplicate_row"]), by))
                continue
            if op.operation == "quarantine_invalid_records":
                quarantine_rows = list(op.params["rows"])
                self.audit_log.append(AuditEntry(seq, op.operation, None, len(quarantine_rows), by))
                continue
            col = op.column
            if col is None or col not in columns:
                raise ConfigurationError(f"{op.op_id} refers to a column that is not in the data being repaired.")
            before = columns[col]
            after, changed = _run(op, before)
            if changed and len(before) <= self.config.max_audit_rows:
                store = self.originals.setdefault((op.operation, col), {})
                store.update({i: before[i] for i in range(len(before)) if before[i] is not after[i] and before[i] != after[i]})
            elif changed:
                self._unrecoverable.add(op.op_id)
                self.warnings.append(
                    f"{op.op_id}: {changed} value(s) changed but the original values were not retained ({len(before)} rows exceed "
                    f"max_audit_rows={self.config.max_audit_rows}); revert() cannot restore this operation."
                )
            columns[col] = after
            self.audit_log.append(AuditEntry(seq, op.operation, col, changed, by))
        columns.update(extra)
        result = _rebuild(source, base, columns)
        if quarantine_rows:
            keep = [i for i in range(base.n_rows) if i not in set(quarantine_rows)]
            moved = [i for i in range(base.n_rows) if i in set(quarantine_rows)]
            self.quarantined = _rebuild(source, base, {n: [v[i] for i in moved] for n, v in columns.items()}, reindex=moved)
            result = _rebuild(source, base, {n: [v[i] for i in keep] for n, v in columns.items()}, reindex=keep)
        if validate_with is not None:
            self.last_validation = {"before": _validate(validate_with, source), "after": _validate(validate_with, result)}
        return result

    def revert(self, repaired: Any) -> Any:
        """Restore original values recorded during ``apply`` (only for rows that were changed).

        Raises :class:`RepairNotApplicable` if an applied operation could not retain its originals (datasets larger than
        ``RepairConfig.max_audit_rows``): a partial restore would silently return still-repaired data.
        """
        if self._unrecoverable:
            raise RepairNotApplicable(
                f"Cannot revert {sorted(self._unrecoverable)}: original values were not retained because the data exceeds "
                f"max_audit_rows={self.config.max_audit_rows}. Keep the source data, or raise max_audit_rows before applying."
            )
        table = _as_table(repaired)
        columns = {n: list(table.column(n)) for n in table.columns}
        for (_op, col), saved in reversed(list(self.originals.items())):
            if col in columns:
                for i, v in saved.items():
                    if i < len(columns[col]):
                        columns[col][i] = v
        return _rebuild(repaired, table, columns)

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any], data: Any) -> RepairPlan:
        """Rebuild a plan from ``to_dict()`` output so it can be reviewed and re-applied reproducibly."""
        if payload.get("format") != "veripattern.repair-plan":
            raise UnsupportedInputError("Not a VeriPattern repair plan.")
        ops = []
        for o in payload["operations"]:
            ops.append(RepairOperation(o["operation"], o["column"], o["description"], o["reason"], o["classification"], o["affected_records"], [(e["before"], e["after"]) for e in o.get("examples", [])], o.get("estimated_impact", ""),
                                       o.get("potential_information_loss"), o["reversible"], o["requires_confirmation"], o.get("assumptions", []), o.get("params", {}), o.get("depends_on", []), o.get("automatic", True)))  # fmt: skip
        return cls(ops, data, _as_table(data), RepairConfig(), list(payload.get("warnings", [])))

    @classmethod
    def from_json(cls, text: str, data: Any) -> RepairPlan:
        return cls.from_dict(json.loads(text), data)

    def __repr__(self) -> str:
        return f"RepairPlan(operations={len(self.operations)}, automatic={len(self.automatic)})"


# execution ---------------------------------------------------------------------------------------------------------------------------------
def _run(op: RepairOperation, values: list[Any]) -> tuple[list[Any], int]:
    new = list(values)
    changed = 0
    name, p = op.operation, op.params
    for i, v in enumerate(values):
        if not isinstance(v, str) and name != "convert_units":
            continue
        r: Any = v
        if name == "normalize_unicode":
            r = unicodedata.normalize("NFC", v)
        elif name == "trim_whitespace":
            r = v.strip()
        elif name == "collapse_whitespace":
            r = re.sub(r"\s{2,}", " ", v) if "\n" not in v else v
        elif name == "standardize_missing_tokens":
            r = None if v in p["tokens"] else v
        elif name == "normalize_semantic_format":
            from veripattern.patterns import get_registry

            pat = get_registry().get(p["semantic_type"])
            r = pat.normalize(v) if v == v.strip() and pat.matches(v) else v
        elif name == "normalize_category_case":
            r = p["mapping"].get(v, v)
        elif name == "convert_numeric_strings":
            r = int(v) if p["kind"] == "int" and _INT.fullmatch(v) else float(v) if p["kind"] == "float" and (_FLOAT.fullmatch(v) or _INT.fullmatch(v)) else v
        elif name == "convert_boolean_strings":
            key = v.strip().casefold()
            r = (key in p["truthy"]) if key in {*p["truthy"], "false", "no", "n", "f", "off"} and v == v.strip() else v
        elif name == "standardize_dates":
            try:
                r = dt.datetime.strptime(v, p["format"]).date().isoformat()
            except ValueError:
                r = v
        elif name == "convert_units":
            continue
        else:
            raise ConfigurationError(f"Unknown repair operation {name!r}.")
        if r is not v and not (r == v and type(r) is type(v)):
            new[i] = r
            changed += 1
    if name == "convert_units":
        factor = p["multiply"]
        for i, v in enumerate(values):
            if isinstance(v, (int, float)) and not isinstance(v, bool) and not is_missing(v):
                new[i] = v * factor
                changed += 1
    return new, changed


def _duplicate_flags(columns: Mapping[str, list[Any]]) -> list[bool]:
    names = list(columns)
    n = len(columns[names[0]]) if names else 0
    seen: set[Any] = set()
    flags = []
    for i in range(n):
        if all(is_missing(columns[c][i]) for c in names):
            flags.append(False)  # entirely empty rows are "empty records", not duplicates
            continue
        key = tuple(repr(columns[c][i]) for c in names)
        flags.append(key in seen)
        seen.add(key)
    return flags


def _as_table(data: Any) -> Table:
    from veripattern.inference.discovery import _to_table

    return data if isinstance(data, Table) else _to_table(data)


def _rebuild(source: Any, table: Table, columns: Mapping[str, list[Any]], reindex: list[int] | None = None) -> Any:
    lib = _library(source)
    if lib == "pandas" and type(source).__name__ == "DataFrame":
        import pandas as pd

        index = source.index if reindex is None else source.index[reindex]
        if len(set(source.columns)) != len(list(source.columns)):
            raise UnsupportedInputError("Repairs need unique column names.")
        out: dict[str, Any] = {}
        for n, v in columns.items():
            if reindex is None and n in source.columns and v == table.column(n):
                out[n] = source[n].copy()
            elif reindex is not None and n in source.columns and v == [table.column(n)[i] for i in reindex]:
                out[n] = source[n].iloc[reindex].copy()
            else:
                out[n] = pd.Series(v, index=index)
        return pd.DataFrame(out, index=index)
    if lib == "polars":
        import polars as pl

        return pl.DataFrame({n: v for n, v in columns.items()}, strict=False)
    if lib == "pyarrow":
        import pyarrow as pa

        return pa.table({n: v for n, v in columns.items()})
    if isinstance(source, Table):
        return Table.from_columns(columns)
    if isinstance(source, Mapping) and source and all(isinstance(v, (list, tuple)) for v in source.values()):
        return {n: list(v) for n, v in columns.items()}
    names = list(columns)
    n = len(columns[names[0]]) if names else 0
    return [{c: columns[c][i] for c in names} for i in range(n)]


def _validate(spec: Any, data: Any) -> ValidationResult:
    if hasattr(spec, "validate") and not isinstance(spec, Mapping):
        return spec.validate(data)
    from veripattern.quality.engine import validate

    return validate(data, rules=spec)


def suggest_repairs(
    data: Any,
    *,
    columns: Iterable[str] | None = None,
    config: RepairConfig | None = None,
    contract: Any = None,
    registry: Any = None,
    **options: Any,
) -> RepairPlan:
    """Propose non-destructive repairs for ``data``. Returns a :class:`RepairPlan` (dry run); nothing is modified.

    ``contract`` (a :class:`~veripattern.contract.Contract` or a rules dict) additionally enables
    ``quarantine_invalid_records`` (invalid rows moved aside, never discarded) for rows that fail validation.
    """
    if config is not None and options:
        raise ConfigurationError("Pass either config= or individual options, not both.")
    cfg = config or RepairConfig(**options)
    table = _as_table(data)
    if table.duplicates:
        raise UnsupportedInputError(f"Repairs need unique column names; duplicated: {table.duplicates}.")
    names = list(columns) if columns is not None else table.columns
    unknown = [c for c in names if not table.has_column(c)]
    if unknown:
        raise ConfigurationError(f"Unknown column(s) {unknown}. Available: {table.columns}")
    if registry is None:
        from veripattern.patterns import get_registry

        registry = get_registry()
    ops: list[RepairOperation] = []
    warnings: list[str] = []
    for name in names:
        ops.extend(_detect_column(name, table.column(name), cfg, registry))
        if any(isinstance(v, str) for v in table.column(name)) and any(isinstance(v, (int, float)) and not isinstance(v, bool) and not is_missing(v) for v in table.column(name)):
            ops.append(RepairOperation("review_mixed_types", name, "The column mixes text and numbers", "Mixed types usually come from inconsistent parsing; the correct type depends on the column's meaning.", MANUAL, sum(1 for v in table.column(name) if isinstance(v, str)), [], "No change proposed.", None, True, False, [], {}, [], False))  # fmt: skip
    for conv in cfg.unit_conversions:
        col = conv.get("column")
        if col in names and "multiply" in conv:
            vals = [v for v in table.column(col) if isinstance(v, (int, float)) and not isinstance(v, bool) and not is_missing(v)]
            if vals:
                ops.append(RepairOperation("convert_units", col, f"Convert units ({conv.get('name', 'user-configured factor')}): multiply by {conv['multiply']}", "You configured this conversion explicitly.", BUSINESS, len(vals), [(vals[0], vals[0] * conv["multiply"])], f"{len(vals)} numeric value(s) are scaled.",
                                           "Precision may change with floating-point rounding.", True, True, [f"Every numeric value in {col!r} is currently in the source unit."], {"multiply": conv["multiply"], "name": conv.get("name")}))  # fmt: skip
    if table.n_rows and table.columns:
        flags = _duplicate_flags({c: table.column(c) for c in table.columns})
        dups = sum(flags)
        if dups:
            ops.append(RepairOperation("review_duplicate_rows", None, f"{dups} row(s) exactly duplicate an earlier row", "Duplicate records may be genuine repeats (e.g. two identical purchases) or accidental copies; only the data owner can tell.", MANUAL, dups, [], "No rows are removed.", None, True, False, [], {}, [], False))  # fmt: skip
            ops.append(RepairOperation("flag_duplicate_rows", None, "Add a boolean column '_vp_duplicate_row' marking repeated rows", "Marking duplicates lets you review or filter them without deleting anything.", REVERSIBLE, dups, [], f"{dups} row(s) are flagged; one column is added.", None, True, True, ["You will review the flagged rows yourself."], {}))  # fmt: skip
    if contract is not None:
        result = _validate(contract, data)
        bad = sorted({i.row for i in result.issues if i.row is not None and i.severity.rank >= 2})
        if result.issues_truncated:
            warnings.append("Validation issues were truncated; the quarantine list may be incomplete.")
        if bad:
            ops.append(RepairOperation("quarantine_invalid_records", None, f"Move {len(bad)} record(s) that fail validation into a separate quarantine dataset", "Invalid records can be reviewed or corrected separately; they are kept, not discarded.", BUSINESS, len(bad), [], f"{len(bad)} row(s) leave the main dataset and are kept in plan.quarantined.",
                                       "Rows are separated, not lost: they remain available as plan.quarantined.", True, True, ["Failing records should not be used downstream until reviewed."], {"rows": bad}))  # fmt: skip
    ops.sort(key=lambda o: (names.index(o.column) if o.column in names else len(names), ORDER.index(o.operation) if o.operation in ORDER else 99, o.operation))
    return RepairPlan(ops, data, table, cfg, warnings, contract)
