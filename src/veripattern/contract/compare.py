"""Contract comparison with change categories and migration guidance.

Perspective: a contract is the producer's promise to consumers. Removing or loosening a guarantee can break consumers;
tightening one cannot. Regular expressions cannot be compared for subset relations in general, so any pattern change is
"requires_review".
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any

from veripattern.contract.model import ColumnContract, Contract
from veripattern.quality.jsonable import to_jsonable

CATEGORIES = ("breaking", "potentially_breaking", "requires_review", "compatible", "informational")
_RANK = {c: i for i, c in enumerate(CATEGORIES)}


@dataclass
class ContractChange:
    category: str
    column: str | None
    constraint: str | None
    old: Any
    new: Any
    message: str
    guidance: str = ""

    def to_dict(self) -> dict[str, Any]:
        return to_jsonable({"category": self.category, "column": self.column, "constraint": self.constraint, "old": self.old, "new": self.new, "message": self.message, "guidance": self.guidance})


@dataclass
class ContractDiff:
    old_version: Any
    new_version: Any
    changes: list[ContractChange] = field(default_factory=list)

    @property
    def breaking(self) -> list[ContractChange]:
        return [c for c in self.changes if c.category == "breaking"]

    @property
    def has_breaking(self) -> bool:
        return bool(self.breaking)

    @property
    def worst(self) -> str | None:
        return min((c.category for c in self.changes), key=_RANK.__getitem__, default=None)

    def by_category(self, category: str) -> list[ContractChange]:
        return [c for c in self.changes if c.category == category]

    def to_dict(self) -> dict[str, Any]:
        counts = {c: len(self.by_category(c)) for c in CATEGORIES}
        return {"old_version": self.old_version, "new_version": self.new_version, "worst": self.worst, "counts": counts, "changes": [c.to_dict() for c in self.changes]}

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), indent=2, ensure_ascii=False)

    def format(self) -> str:
        if not self.changes:
            return f"No differences between contract versions {self.old_version} and {self.new_version}."
        lines = [f"Contract changes {self.old_version} -> {self.new_version} (worst: {self.worst})"]
        for cat in CATEGORIES:
            items = self.by_category(cat)
            if items:
                lines.append(f"\n{cat.replace('_', ' ').upper()} ({len(items)})")
                for c in items:
                    where = f"{c.column}.{c.constraint}" if c.column and c.constraint else (c.column or "")
                    lines.append(f"  - {where}: {c.message}" + (f"\n      migration: {c.guidance}" if c.guidance else ""))
        return "\n".join(lines)

    def show(self) -> None:
        print(self.format())


def _lower_is_looser(key: str) -> bool:
    return key in {"min", "gt", "min_length"}


def _compare_constraint(col: str, key: str, old: Any, new: Any, out: list[ContractChange]) -> None:
    def add(cat: str, msg: str, guidance: str = "") -> None:
        out.append(ContractChange(cat, col, key, old, new, msg, guidance))

    if old == new:
        return
    if old is None:
        add("compatible", f"new constraint {key}={new!r} (tightens the guarantee)", "Producers must satisfy it; consumers need no change.")
        return
    if new is None:
        add("breaking" if key in {"type", "nullable", "unique", "pattern", "patterns", "semantic_type"} else "potentially_breaking", f"constraint {key} removed (was {old!r}); consumers can no longer rely on it", "Notify consumers; keep the constraint or version the change.")
        return
    if key == "type":
        widening = (old, new) == ("integer", "number")
        add("potentially_breaking" if widening else "breaking", f"type changed {old} -> {new}", "Consumers may need to handle the wider type." if widening else "Migrate consumers and publish a new contract major version.")
    elif key == "nullable":
        add("breaking" if (old is False and new is True) else "compatible", f"nullable {old} -> {new}", "Consumers must now handle missing values." if new else "Producers must always supply a value.")
    elif key == "unique":
        add("breaking" if (old and not new) else "compatible", f"unique {old} -> {new}", "Consumers that join or deduplicate on this column will break." if not new else "")
    elif key in {"min", "gt", "max", "lt", "min_length", "max_length", "length"}:
        try:
            looser = new < old if _lower_is_looser(key) else new > old
            if key == "length":
                looser = True
        except TypeError:
            add("requires_review", f"{key} changed {old!r} -> {new!r} (values not comparable)")
            return
        add("potentially_breaking" if looser else "compatible", f"{key} {'loosened' if looser else 'tightened'}: {old!r} -> {new!r}", "Consumers assuming the old bound must be reviewed." if looser else "")
    elif key == "allowed":
        added, removed = sorted(map(str, set(new) - set(old))), sorted(map(str, set(old) - set(new)))
        if added:
            add("potentially_breaking", f"allowed values added: {added}" + (f"; removed: {removed}" if removed else ""), "Consumers with exhaustive switches/enums must handle the new values.")
        else:
            add("compatible", f"allowed values removed: {removed}", "")
    elif key == "forbidden":
        add("requires_review", f"forbidden values changed {old!r} -> {new!r}")
    elif key in {"pattern", "patterns"}:
        add("requires_review", f"{key} changed {old!r} -> {new!r}; regular-expression languages cannot be compared automatically", "Check that every previously valid value is still produced, and re-validate sample data.")
    elif key == "semantic_type":
        add("potentially_breaking", f"semantic type changed {old} -> {new}", "Verify the column's meaning is unchanged for consumers.")
    else:
        add("requires_review", f"{key} changed {old!r} -> {new!r}")


def _compare_column(name: str, a: ColumnContract, b: ColumnContract, out: list[ContractChange]) -> None:
    for key in sorted(set(a.constraints) | set(b.constraints)):
        _compare_constraint(name, key, a.constraints.get(key), b.constraints.get(key), out)
    if a.required != b.required:
        out.append(ContractChange("potentially_breaking" if a.required else "compatible", name, "required", a.required, b.required, f"required {a.required} -> {b.required}", "Consumers must tolerate the column being absent." if a.required else ""))
    if a.severity != b.severity:
        out.append(ContractChange("requires_review", name, "severity", a.severity, b.severity, f"severity {a.severity} -> {b.severity}", "Check alerting and CI gates that depend on the severity."))
    if bool(a.deprecated) != bool(b.deprecated):
        replacement = (b.deprecated or {}).get("replacement")
        out.append(ContractChange("informational" if replacement or not b.deprecated else "potentially_breaking", name, "deprecated", a.deprecated, b.deprecated, "column deprecation changed" + (f"; replacement {replacement!r}" if replacement else ""), "Plan consumer migration before removal."))
    for meta in ("description", "owner"):
        if getattr(a, meta) != getattr(b, meta):
            out.append(ContractChange("informational", name, meta, getattr(a, meta), getattr(b, meta), f"{meta} changed"))
    if a.inferred != b.inferred:
        out.append(ContractChange("informational", name, "inferred", a.inferred, b.inferred, "unapproved (inferred) observations differ; they are not enforced"))


def compare_contracts(old: Contract, new: Contract) -> ContractDiff:
    diff = ContractDiff(old.version, new.version)
    out = diff.changes
    for name, col in old.columns.items():
        if name not in new.columns:
            enforced = bool(col.constraints)
            out.append(ContractChange("breaking" if enforced or col.required else "potentially_breaking", name, None, "present", None, f"column {name!r} was removed", "Keep the column (possibly deprecated) until consumers have migrated."))
        else:
            _compare_column(name, col, new.columns[name], out)
    for name, col in new.columns.items():
        if name not in old.columns:
            out.append(ContractChange("compatible", name, None, None, "present", f"column {name!r} was added", "Existing consumers ignore unknown columns; strict consumers must allow it." if col.required else ""))
    if old.constraints != new.constraints:
        out.append(ContractChange("requires_review", None, "constraints", old.constraints, new.constraints, "dataset-level constraints changed", "Review cross-column and uniqueness rules."))
    if old.dataset != new.dataset:
        out.append(ContractChange("requires_review", None, "dataset", old.dataset, new.dataset, f"dataset name changed {old.dataset!r} -> {new.dataset!r}"))
    for meta in ("description", "owner", "version"):
        if getattr(old, meta) != getattr(new, meta):
            out.append(ContractChange("informational", None, meta, getattr(old, meta), getattr(new, meta), f"{meta} changed"))
    out.sort(key=lambda c: (_RANK[c.category], c.column or "", c.constraint or ""))
    return diff
