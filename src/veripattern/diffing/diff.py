"""F17 - dataset diff: what changed between two versions of a dataset, and which changes can break consumers.

``vp.diff("v1.csv", "v2.csv", key="customer_id")`` compares rows (added, removed, modified), columns (added, removed, type
changes), formats (the dominant discovered pattern per column) and null rates, and classifies the schema-level changes.

Rules worth knowing:

* Values are compared by a canonical form: missing values are equal to each other, ``1`` equals ``1.0`` and ``"1"``, text is
  never reinterpreted as a number (``"007"`` stays different from ``7``). Compare data from one source type where you can.
* With a ``key``, rows are matched by key (the first occurrence when a key repeats, which is reported); without one, rows are
  compared as multisets of their values over the common columns and "modified" cannot be determined (it is ``None``).
* Format and type changes come from VeriPattern's discovery on at most ``sample`` rows per side; row counts are exact.
* Output contains no values or keys unless ``include_values=True``.
"""

from __future__ import annotations

import json
import math
import re
from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass, field
from typing import Any

from veripattern.core.exceptions import ConfigurationError
from veripattern.quality.jsonable import to_jsonable
from veripattern.quality.values import is_missing

_BREAKING, _POTENTIAL = "breaking", "potentially_breaking"
_NUMERIC_WIDENING = {("integer", "float")}


def _canon(value: Any) -> Any:
    """Canonical comparison form (see the module notes)."""
    if is_missing(value):
        return None
    if isinstance(value, bool | int):
        return str(value)
    if isinstance(value, float):
        return str(int(value)) if math.isfinite(value) and value.is_integer() else repr(value)
    return str(value)


def _as_table(data: Any) -> Any:
    import os

    from veripattern.inference.discovery import _to_table

    if isinstance(data, str | os.PathLike):
        from veripattern.quality.table import load_table

        if not os.path.exists(data):
            raise FileNotFoundError(f"File not found: {os.fspath(data)}")
        return load_table(data)
    return _to_table(data)


@dataclass
class ColumnChange:
    column: str
    kind: str  # type_change | pattern_change | null_rate_change
    before: Any
    after: Any
    severity: str  # info | potentially_breaking | breaking
    explanation: str
    evidence: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return to_jsonable({"column": self.column, "kind": self.kind, "before": self.before, "after": self.after, "severity": self.severity,
                            "explanation": self.explanation, "evidence": self.evidence})  # fmt: skip


@dataclass
class DatasetDiff:
    """Result of :func:`diff`. ``rows_modified`` is ``None`` when no key was given."""

    rows_a: int
    rows_b: int
    key: list[str] | None
    rows_added: int
    rows_removed: int
    rows_modified: int | None
    rows_unchanged: int
    columns_added: list[str]
    columns_removed: list[str]
    changes: list[ColumnChange]
    modified_by_column: dict[str, int] = field(default_factory=dict)
    duplicate_keys_a: int = 0
    duplicate_keys_b: int = 0
    unkeyed_rows_a: int = 0
    unkeyed_rows_b: int = 0
    warnings: list[str] = field(default_factory=list)
    examples: dict[str, list[Any]] = field(default_factory=dict)
    notes: list[str] = field(default_factory=list)

    # classification -----------------------------------------------------------------------------------------------------
    @property
    def pattern_changes(self) -> list[ColumnChange]:
        return [c for c in self.changes if c.kind == "pattern_change"]

    @property
    def type_changes(self) -> list[ColumnChange]:
        return [c for c in self.changes if c.kind == "type_change"]

    @property
    def breaking_changes(self) -> list[dict[str, Any]]:
        """Every breaking change: removed columns plus column changes graded ``breaking``."""
        out = [{"column": c, "kind": "column_removed", "explanation": f"Column {c!r} no longer exists; consumers that read it will fail."} for c in self.columns_removed]
        out.extend({"column": c.column, "kind": c.kind, "explanation": c.explanation} for c in self.changes if c.severity == _BREAKING)
        return out

    @property
    def potentially_breaking_changes(self) -> list[dict[str, Any]]:
        return [{"column": c.column, "kind": c.kind, "explanation": c.explanation} for c in self.changes if c.severity == _POTENTIAL]

    @property
    def has_breaking(self) -> bool:
        return bool(self.breaking_changes)

    @property
    def identical(self) -> bool:
        """No row, column, type or format differences (null-rate shifts alone do not count)."""
        return (not self.rows_added and not self.rows_removed and not self.rows_modified and not self.columns_added and not self.columns_removed
                and not [c for c in self.changes if c.kind != "null_rate_change"])  # fmt: skip

    @property
    def summary(self) -> dict[str, Any]:
        return {
            "rows_a": self.rows_a, "rows_b": self.rows_b, "rows_added": self.rows_added, "rows_removed": self.rows_removed, "rows_modified": self.rows_modified,
            "rows_unchanged": self.rows_unchanged, "columns_added": len(self.columns_added), "columns_removed": len(self.columns_removed),
            "type_changes": len(self.type_changes), "pattern_changes": len(self.pattern_changes), "breaking_changes": len(self.breaking_changes),
            "potentially_breaking_changes": len(self.potentially_breaking_changes),
        }  # fmt: skip

    # output -------------------------------------------------------------------------------------------------------------
    def to_dict(self, *, include_values: bool = False) -> dict[str, Any]:
        out: dict[str, Any] = {
            "summary": self.summary, "key": self.key, "columns_added": self.columns_added, "columns_removed": self.columns_removed,
            "changes": [c.to_dict() for c in self.changes], "breaking_changes": self.breaking_changes,
            "potentially_breaking_changes": self.potentially_breaking_changes, "modified_by_column": dict(self.modified_by_column),
            "duplicate_keys": {"a": self.duplicate_keys_a, "b": self.duplicate_keys_b}, "rows_without_key": {"a": self.unkeyed_rows_a, "b": self.unkeyed_rows_b},
            "warnings": list(self.warnings), "notes": list(self.notes),
        }  # fmt: skip
        if include_values:
            out["examples"] = self.examples
        return to_jsonable(out)

    def to_json(self, *, include_values: bool = False, indent: int = 2) -> str:
        return json.dumps(self.to_dict(include_values=include_values), indent=indent, ensure_ascii=False, allow_nan=False)

    def format(self, *, include_values: bool = False) -> str:
        def row(label: str, value: Any) -> str:
            return f"{label:<24}{'n/a' if value is None else format(value, ','):>10}"

        s = self.summary
        lines = ["Dataset Changes", "-" * 34, row("Rows added", s["rows_added"]), row("Rows removed", s["rows_removed"]), row("Rows modified", s["rows_modified"]),
                 row("Columns added", s["columns_added"]), row("Columns removed", s["columns_removed"]), row("Type changes", s["type_changes"]),
                 row("Pattern changes", s["pattern_changes"]), row("Breaking changes", s["breaking_changes"]),
                 row("Potentially breaking", s["potentially_breaking_changes"])]  # fmt: skip
        lines.append("")
        lines.append(f"Rows: {self.rows_a:,} -> {self.rows_b:,}; unchanged: {self.rows_unchanged:,}" + (f"; key: {', '.join(self.key)}" if self.key else "; no key (rows compared as multisets)"))
        if self.columns_added:
            lines.append("Columns added: " + ", ".join(self.columns_added))
        if self.columns_removed:
            lines.append("Columns removed: " + ", ".join(self.columns_removed))
        if self.modified_by_column:
            top = sorted(self.modified_by_column.items(), key=lambda kv: -kv[1])[:8]
            lines.append("Most modified columns: " + ", ".join(f"{c} ({n:,})" for c, n in top))
        lines.extend(f"[{change.severity}] {change.column}: {change.explanation}" for change in self.changes)
        lines.extend(f"[breaking] {c}: column removed" for c in self.columns_removed)
        lines.extend(f"! {w}" for w in self.warnings)
        lines.extend(f"note: {n}" for n in self.notes)
        if include_values and self.examples:
            lines.append("Examples: " + json.dumps(to_jsonable(self.examples), ensure_ascii=False)[:2000])
        return "\n".join(lines)

    def show(self, *, include_values: bool = False) -> None:
        print(self.format(include_values=include_values))

    def to_markdown(self) -> str:
        s = self.summary
        rows = [("Rows added", s["rows_added"]), ("Rows removed", s["rows_removed"]), ("Rows modified", "n/a" if s["rows_modified"] is None else s["rows_modified"]),
                ("Columns added", s["columns_added"]), ("Columns removed", s["columns_removed"]), ("Type changes", s["type_changes"]),
                ("Pattern changes", s["pattern_changes"]), ("Breaking changes", s["breaking_changes"]), ("Potentially breaking", s["potentially_breaking_changes"])]  # fmt: skip
        out = ["## Dataset changes", "", "| Change | Count |", "|---|---|", *[f"| {k} | {v} |" for k, v in rows], ""]
        out.extend(f"* **{c.severity}** `{c.column}` - {c.explanation}" for c in self.changes)
        out.extend(f"* **breaking** `{c}` - column removed" for c in self.columns_removed)
        out.extend(f"* {w}" for w in self.warnings)
        return "\n".join(out)

    def __repr__(self) -> str:
        return f"DatasetDiff(added={self.rows_added}, removed={self.rows_removed}, modified={self.rows_modified}, breaking={len(self.breaking_changes)})"


# --------------------------------------------------------------------------------------------------------------------------
def _key_list(key: str | Iterable[str] | None) -> list[str] | None:
    if key is None:
        return None
    keys = [key] if isinstance(key, str) else list(key)
    if not keys or not all(isinstance(k, str) and k for k in keys):
        raise ConfigurationError("key must be a column name or a non-empty list of column names.")
    return keys


def _row_diff(ta: Any, tb: Any, key: list[str] | None, common: list[str], max_examples: int) -> dict[str, Any]:
    cols_a = {c: ta.column(c) for c in common}
    cols_b = {c: tb.column(c) for c in common}
    n_a, n_b = ta.n_rows, tb.n_rows
    out: dict[str, Any] = {"examples": {}, "warnings": []}
    if key is None:
        count_a = Counter(tuple(_canon(cols_a[c][i]) for c in common) for i in range(n_a))
        count_b = Counter(tuple(_canon(cols_b[c][i]) for c in common) for i in range(n_b))
        out.update(added=sum((count_b - count_a).values()), removed=sum((count_a - count_b).values()), unchanged=sum((count_a & count_b).values()), modified=None,
                   modified_by_column={}, dup_a=0, dup_b=0, unkeyed_a=0, unkeyed_b=0)  # fmt: skip
        return out
    for side, cols in (("A", cols_a), ("B", cols_b)):
        missing = [k for k in key if k not in cols]
        if missing:
            raise ConfigurationError(f"key column(s) {missing} are not present in dataset {side}.")

    def index(cols: dict[str, list[Any]], n: int) -> tuple[dict[tuple[Any, ...], int], int, int]:
        seen: dict[tuple[Any, ...], int] = {}
        duplicates = unkeyed = 0
        for i in range(n):
            k = tuple(_canon(cols[c][i]) for c in key)
            if any(part is None for part in k):
                unkeyed += 1
            elif k in seen:
                duplicates += 1
            else:
                seen[k] = i
        return seen, duplicates, unkeyed

    idx_a, dup_a, unkeyed_a = index(cols_a, n_a)
    idx_b, dup_b, unkeyed_b = index(cols_b, n_b)
    added_keys = [k for k in idx_b if k not in idx_a]
    removed_keys = [k for k in idx_a if k not in idx_b]
    compare_cols = [c for c in common if c not in key]
    modified = 0
    by_column: Counter[str] = Counter()
    examples_modified: list[Any] = []
    for k, i in idx_a.items():
        j = idx_b.get(k)
        if j is None:
            continue
        changed = [c for c in compare_cols if _canon(cols_a[c][i]) != _canon(cols_b[c][j])]
        if changed:
            modified += 1
            by_column.update(changed)
            if len(examples_modified) < max_examples:
                examples_modified.append({"key": list(k), "changes": {c: {"before": cols_a[c][i], "after": cols_b[c][j]} for c in changed[:5]}})
    out.update(added=len(added_keys) + unkeyed_b, removed=len(removed_keys) + unkeyed_a, modified=modified, unchanged=len(idx_a) - len(removed_keys) - modified,
               modified_by_column=dict(by_column), dup_a=dup_a, dup_b=dup_b, unkeyed_a=unkeyed_a, unkeyed_b=unkeyed_b)  # fmt: skip
    out["examples"] = {"added_keys": [list(k) for k in added_keys[:max_examples]], "removed_keys": [list(k) for k in removed_keys[:max_examples]], "modified": examples_modified}
    if dup_a or dup_b:
        out["warnings"].append(f"The key is not unique (duplicates: {dup_a:,} in A, {dup_b:,} in B); the first row per key was compared and later duplicates were ignored.")
    if unkeyed_a or unkeyed_b:
        out["warnings"].append(f"Rows with a missing key cannot be matched ({unkeyed_a:,} in A counted as removed, {unkeyed_b:,} in B counted as added).")
    return out


def _column_changes(ta: Any, tb: Any, common: list[str], sample: int | None, patterns: bool) -> list[ColumnChange]:
    from veripattern.inference.discovery import DiscoveryConfig, discover_column

    cfg = DiscoveryConfig(sample=sample, semantic=False, alternatives=False, max_examples=0)
    changes: list[ColumnChange] = []
    for name in common:
        va, vb = ta.column(name), tb.column(name)
        da, db = discover_column(name, va, cfg), discover_column(name, vb, cfg)
        type_changed = da.inferred_type != db.inferred_type and "empty" not in (da.inferred_type, db.inferred_type)
        if type_changed:
            widening = (da.inferred_type, db.inferred_type) in _NUMERIC_WIDENING
            hint = " (a widening: integers are still valid floats, but integer consumers may break)" if widening else "; consumers that parse this column may break"
            changes.append(ColumnChange(name, "type_change", da.inferred_type, db.inferred_type, _POTENTIAL if widening else _BREAKING,
                                        f"type changed from {da.inferred_type} to {db.inferred_type}{hint}"))  # fmt: skip
        rate_a = da.n_missing / da.n_rows if da.n_rows else 0.0
        rate_b = db.n_missing / db.n_rows if db.n_rows else 0.0
        if abs(rate_b - rate_a) >= 0.05 or (rate_a == 0 and rate_b > 0):
            introduced = rate_a == 0 and rate_b > 0
            hint = "; the column was complete before, so non-nullable consumers may break" if introduced else ""
            changes.append(ColumnChange(name, "null_rate_change", round(rate_a, 4), round(rate_b, 4), _POTENTIAL if introduced else "info",
                                        f"missing values went from {rate_a:.1%} to {rate_b:.1%}{hint}"))  # fmt: skip
        if type_changed or not patterns or not da.patterns or not db.patterns:
            continue  # a type change already explains a format change on the same column
        old, new = da.patterns[0], db.patterns[0]
        if old.regex == new.regex:
            continue
        compiled = re.compile(old.regex)
        present = [str(v) for v in vb if not is_missing(v) and str(v) != ""]
        share_old_in_new = sum(1 for v in present if compiled.fullmatch(v)) / len(present) if present else 1.0
        if share_old_in_new >= 0.99:
            continue  # the old format still describes (almost) everything: the new pattern is only a different generalisation
        changes.append(ColumnChange(
            name, "pattern_change", old.regex, new.regex, _BREAKING if share_old_in_new < 0.5 else _POTENTIAL,
            f"the dominant format changed; the previous format ({old.regex}) now matches {share_old_in_new:.1%} of the new values",
            {"previous_format_share_in_new": round(share_old_in_new, 4), "previous_dominant_share": round(old.support / old.total, 4) if old.total else None},
        ))  # fmt: skip
    return changes


def diff(
    a: Any,
    b: Any,
    *,
    key: str | Iterable[str] | None = None,
    columns: Iterable[str] | None = None,
    sample: int | None = 20_000,
    patterns: bool = True,
    max_examples: int = 5,
) -> DatasetDiff:
    """Compare two datasets (paths, DataFrames, records, dicts of columns). See the module notes for the comparison rules.

    ``sample`` limits the rows used for format/type discovery per side (row counts and row changes always use every row);
    ``patterns=False`` skips format discovery. ``columns`` restricts the comparison to those columns.
    """
    keys = _key_list(key)
    ta, tb = _as_table(a), _as_table(b)
    cols_a, cols_b = list(ta.columns), list(tb.columns)
    if columns is not None:
        wanted = list(columns)
        unknown = [c for c in wanted if c not in cols_a and c not in cols_b]
        if unknown:
            raise ConfigurationError(f"columns {unknown} are not present in either dataset.")
        if keys and [k for k in keys if k not in wanted]:
            raise ConfigurationError(f"key column(s) {[k for k in keys if k not in wanted]} must be included in columns.")
        cols_a, cols_b = [c for c in cols_a if c in wanted], [c for c in cols_b if c in wanted]
    set_a, set_b = set(cols_a), set(cols_b)
    common = [c for c in cols_a if c in set_b]
    removed = [c for c in cols_a if c not in set_b]
    added = [c for c in cols_b if c not in set_a]
    if keys:
        missing_keys = [k for k in keys if k not in common]
        if missing_keys:
            where = ("exist in A but not in B" if all(k in removed for k in missing_keys) else "exist in B but not in A" if all(k in added for k in missing_keys)
                     else "are not present in both datasets")  # fmt: skip
            raise ConfigurationError(f"key column(s) {missing_keys} {where}, so rows cannot be matched.")
    rows = _row_diff(ta, tb, keys, common, max_examples)
    changes = _column_changes(ta, tb, common, sample, patterns)
    notes: list[str] = []
    if keys is None:
        notes.append("No key was given: rows were compared as multisets of their values over the common columns, so a changed row counts as one removed and one added; pass key=... to count modifications.")
    if sample is not None and patterns and max(ta.n_rows, tb.n_rows) > sample:
        notes.append(f"Type and format changes were detected on a sample of {sample:,} rows per side; row-level counts use every row.")
    if not common:
        notes.append("The datasets share no columns, so rows cannot be compared.")
    return DatasetDiff(
        rows_a=ta.n_rows, rows_b=tb.n_rows, key=keys, rows_added=rows["added"], rows_removed=rows["removed"], rows_modified=rows["modified"], rows_unchanged=rows["unchanged"],
        columns_added=added, columns_removed=removed, changes=changes, modified_by_column=rows["modified_by_column"], duplicate_keys_a=rows["dup_a"], duplicate_keys_b=rows["dup_b"],
        unkeyed_rows_a=rows["unkeyed_a"], unkeyed_rows_b=rows["unkeyed_b"], warnings=rows["warnings"], examples=rows["examples"], notes=notes,
    )  # fmt: skip
