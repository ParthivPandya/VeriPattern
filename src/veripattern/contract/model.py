"""Data contract model: approved constraints are enforced; inferred observations are not, until a person approves them.

Contracts are plain data (dict/JSON/YAML). Loading a contract never executes code; custom predicates are therefore not
part of the contract format.
"""

from __future__ import annotations

import difflib
import json
import os
import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from veripattern.core.exceptions import ConfigurationError, ContractError
from veripattern.quality.jsonable import to_jsonable
from veripattern.quality.results import IssueCode, Severity, ValidationIssue, ValidationResult

CONTRACT_FORMAT = 1
CONSTRAINT_KEYS = ("type", "nullable", "unique", "pattern", "patterns", "semantic_type", "allowed", "forbidden", "min", "max", "gt", "lt", "min_length", "max_length", "length", "prefix", "suffix", "charset")  # fmt: skip
COLUMN_META_KEYS = ("description", "owner", "severity", "required", "deprecated", "tags", "inferred", "observed")
CONTRACT_KEYS = ("dataset", "version", "description", "owner", "metadata", "columns", "constraints", "approvals", "contract_format")
CONTRACT_TYPES = ("string", "integer", "number", "boolean", "date", "datetime", "decimal")
_ENGINE_TYPE = {"string": "str", "integer": "int", "number": "number", "boolean": "bool", "date": "date", "datetime": "datetime", "decimal": "decimal"}
DATASET_CONSTRAINT_TYPES = ("unique", "compare", "when", "at_least_one")


@dataclass
class ColumnContract:
    """Constraints for one column. ``constraints`` are approved and enforced; ``inferred`` are observations only."""

    name: str
    constraints: dict[str, Any] = field(default_factory=dict)
    inferred: dict[str, Any] = field(default_factory=dict)
    description: str | None = None
    owner: str | None = None
    severity: str = "error"
    required: bool = True
    deprecated: dict[str, Any] | None = None
    tags: list[str] = field(default_factory=list)
    observed: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for key in CONSTRAINT_KEYS:
            if key in self.constraints:
                out[key] = self.constraints[key]
        if self.description:
            out["description"] = self.description
        if self.owner:
            out["owner"] = self.owner
        if self.severity != "error":
            out["severity"] = self.severity
        if not self.required:
            out["required"] = False
        if self.deprecated:
            out["deprecated"] = self.deprecated
        if self.tags:
            out["tags"] = list(self.tags)
        if self.inferred:
            out["inferred"] = {k: self.inferred[k] for k in CONSTRAINT_KEYS if k in self.inferred}
        if self.observed:
            out["observed"] = self.observed
        return to_jsonable(out)


class Contract:
    """A versioned, reviewable set of column and dataset constraints."""

    def __init__(
        self,
        dataset: str = "dataset",
        version: int | str = 1,
        columns: Mapping[str, ColumnContract] | None = None,
        *,
        description: str | None = None,
        owner: str | None = None,
        metadata: Mapping[str, Any] | None = None,
        constraints: Iterable[Mapping[str, Any]] | None = None,
        approvals: Iterable[Mapping[str, Any]] | None = None,
    ) -> None:
        self.dataset = dataset
        self.version = version
        self.columns: dict[str, ColumnContract] = dict(columns or {})
        self.description = description
        self.owner = owner
        self.metadata: dict[str, Any] = dict(metadata or {})
        self.constraints: list[dict[str, Any]] = [dict(c) for c in (constraints or [])]
        self.approvals: list[dict[str, Any]] = [dict(a) for a in (approvals or [])]

    # serialisation -----------------------------------------------------------------------------------------------------
    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {"contract_format": CONTRACT_FORMAT, "dataset": self.dataset, "version": self.version}
        if self.description:
            out["description"] = self.description
        if self.owner:
            out["owner"] = self.owner
        if self.metadata:
            out["metadata"] = self.metadata
        out["columns"] = {n: c.to_dict() for n, c in self.columns.items()}
        if self.constraints:
            out["constraints"] = self.constraints
        if self.approvals:
            out["approvals"] = self.approvals
        return to_jsonable(out)

    def to_json(self, path: str | os.PathLike[str] | None = None, *, indent: int = 2) -> str:
        text = json.dumps(self.to_dict(), indent=indent, ensure_ascii=False, allow_nan=False)
        if path is not None:
            Path(path).write_text(text + "\n", encoding="utf-8")
        return text

    def to_yaml(self, path: str | os.PathLike[str] | None = None) -> str:
        from veripattern.contract.io import dump_yaml

        text = dump_yaml(self.to_dict())
        if path is not None:
            Path(path).write_text(text, encoding="utf-8")
        return text

    def save(self, path: str | os.PathLike[str]) -> None:
        suffix = Path(path).suffix.lower()
        if suffix in {".yaml", ".yml"}:
            self.to_yaml(path)
        elif suffix == ".json":
            self.to_json(path)
        else:
            raise ConfigurationError(f"Unsupported contract extension {suffix!r}; use .yaml, .yml or .json.")

    @classmethod
    def from_dict(cls, data: Any) -> Contract:
        from veripattern.contract.io import contract_from_dict

        return contract_from_dict(data)

    @classmethod
    def from_json(cls, text: str) -> Contract:
        try:
            return cls.from_dict(json.loads(text))
        except json.JSONDecodeError as exc:
            raise ContractError(f"invalid JSON: {exc.msg}", f"line {exc.lineno}, column {exc.colno}") from exc

    @classmethod
    def from_yaml(cls, text: str) -> Contract:
        from veripattern.contract.io import load_yaml

        return cls.from_dict(load_yaml(text))

    @classmethod
    def load(cls, path: str | os.PathLike[str]) -> Contract:
        p = Path(path)
        if not p.exists():
            raise FileNotFoundError(f"Contract file not found: {p}")
        text = p.read_text(encoding="utf-8-sig")
        suffix = p.suffix.lower()
        try:
            if suffix in {".yaml", ".yml"}:
                return cls.from_yaml(text)
            if suffix == ".json":
                return cls.from_json(text)
        except ContractError as exc:
            raise ContractError(exc.detail, f"{p.name}: {exc.location}" if exc.location else p.name) from exc
        raise ConfigurationError(f"Unsupported contract extension {suffix!r}; use .yaml, .yml or .json.")

    # approval workflow --------------------------------------------------------------------------------------------------
    def pending(self) -> list[tuple[str, str, Any]]:
        """Inferred, not-yet-enforced constraints as ``(column, key, value)``."""
        return [(c.name, k, v) for c in self.columns.values() for k, v in c.inferred.items()]

    def approve(self, columns: Iterable[str] | str | None = None, keys: Iterable[str] | None = None, *, by: str, reason: str = "") -> int:
        """Promote inferred constraints to approved (enforced) constraints. Returns the number promoted.

        ``by`` names the reviewer and is recorded in ``approvals``. Nothing is approved implicitly.
        """
        if not by:
            raise ConfigurationError("approve() requires by='<reviewer>' so the decision is attributable.")
        names = [columns] if isinstance(columns, str) else list(columns) if columns is not None else list(self.columns)
        unknown = [n for n in names if n not in self.columns]
        if unknown:
            close = difflib.get_close_matches(unknown[0], list(self.columns), n=1)
            raise ConfigurationError(f"Unknown column(s) {unknown}." + (f" Did you mean {close[0]!r}?" if close else "") + f" Available: {list(self.columns)}")
        wanted = set(keys) if keys is not None else None
        moved = 0
        approved: dict[str, list[str]] = {}
        for name in names:
            col = self.columns[name]
            for key in [k for k in col.inferred if wanted is None or k in wanted]:
                col.constraints[key] = col.inferred.pop(key)
                approved.setdefault(name, []).append(key)
                moved += 1
        if moved:
            self.approvals.append({"approved_by": by, "constraints": approved, **({"reason": reason} if reason else {})})
        return moved

    def approve_all(self, *, by: str, reason: str = "") -> int:
        return self.approve(None, None, by=by, reason=reason)

    def reject(self, column: str, key: str | None = None) -> int:
        """Discard inferred observations (all of a column's, or one key)."""
        col = self._column(column)
        keys = [key] if key else list(col.inferred)
        for k in keys:
            col.inferred.pop(k, None)
        return len(keys)

    def _column(self, name: str) -> ColumnContract:
        if name not in self.columns:
            close = difflib.get_close_matches(name, list(self.columns), n=1)
            raise ConfigurationError(f"Unknown column {name!r}." + (f" Did you mean {close[0]!r}?" if close else ""))
        return self.columns[name]

    # validation ----------------------------------------------------------------------------------------------------------
    def engine_rules(self, *, include_inferred: bool = False) -> dict[str, dict[str, Any]]:
        """Translate the contract into rules for :func:`veripattern.validate` (inferred rules become warnings)."""
        rules: dict[str, dict[str, Any]] = {}
        for name, col in self.columns.items():
            spec = _engine_spec(col.constraints)
            spec["severity"] = col.severity
            if not col.required or col.deprecated:
                spec["required"] = False
            if include_inferred and col.inferred:
                extra = _engine_spec({k: v for k, v in col.inferred.items() if k not in col.constraints})
                if extra:
                    spec["all_of"] = [*spec.get("all_of", []), {**extra, "severity": "warning"}]
            rules[name] = spec
        return rules

    def validate(self, data: Any, *, strict: bool = False, include_inferred: bool = False, chunk_size: int | None = None, fail_fast: bool = False,
                 max_issues: int = 1000, sample_limit: int = 20, include_values: bool = False, require_approved: bool = False) -> ValidationResult:  # fmt: skip
        """Validate data (DataFrame, records, columns, or a CSV/JSON/JSONL/Parquet path) against approved constraints.

        Unapproved (inferred) constraints are never enforced. By default they add a ``RULES_NOT_APPROVED`` warning and the
        result reports ``status == "valid_with_unenforced_constraints"`` while ``valid`` stays True (unchanged behaviour).
        With ``require_approved=True`` the same condition is an error, so ``valid`` is False until every proposal is approved or rejected.
        """
        from veripattern.inference.discovery import _to_table
        from veripattern.quality.engine import Validator
        from veripattern.quality.table import Table, detect_format, iter_csv_chunks, load_table

        validator = Validator(self.engine_rules(include_inferred=include_inferred), constraints=_engine_constraints(self.constraints), strict=strict,
                              fail_fast=fail_fast, max_issues=max_issues, sample_limit=sample_limit, include_values=include_values, source=f"contract:{self.dataset}")  # fmt: skip
        if isinstance(data, (str, os.PathLike)):
            path = os.fspath(data)
            if not os.path.exists(path):
                raise FileNotFoundError(f"File not found: {path}")
            if chunk_size is not None and detect_format(path) == "csv":
                offset = 0
                for chunk in iter_csv_chunks(path, chunk_size):
                    if offset == 0:
                        self._note_deprecated(validator, chunk.columns)
                    validator.validate_table(chunk, row_offset=offset)
                    offset += chunk.n_rows
                    if validator.builder.should_stop:
                        break
            else:
                table = load_table(path)
                self._note_deprecated(validator, table.columns)
                validator.validate_table(table)
        else:
            table = data if isinstance(data, Table) else _to_table(data) if not isinstance(data, Mapping) else Table.from_any(data)
            self._note_deprecated(validator, table.columns)
            validator.validate_table(table)
        self._post_checks(validator, require_approved)
        result = validator.finish()
        result.unenforced_constraints = len(self.pending())
        return result

    def _note_deprecated(self, validator: Any, present: list[str]) -> None:
        for name, col in self.columns.items():
            if col.deprecated and name in present:
                hint = col.deprecated.get("replacement")
                validator.builder.add(
                    ValidationIssue(IssueCode.DEPRECATED_COLUMN, f"The column {name!r} is deprecated" + (f"; use {hint!r} instead" if hint else "") + ".", Severity.WARNING, f"{name}.deprecated", name, None,
                                    None, None, col.deprecated.get("message") or "Migrate consumers off this column.", f"contract:{self.dataset}", dict(col.deprecated))
                )
                validator.builder.note_rule(f"{name}.deprecated")

    def _post_checks(self, validator: Any, require_approved: bool = False) -> None:
        pending = self.pending()
        if pending:
            validator.builder.add(
                ValidationIssue(IssueCode.RULES_NOT_APPROVED, f"{len(pending)} inferred constraint(s) were not enforced because they have not been approved.",
                                Severity.ERROR if require_approved else Severity.WARNING,
                                "contract.approval", None, None, None, None, "Review the inferred constraints and call contract.approve(...), or validate with include_inferred=True for warnings only.",
                                f"contract:{self.dataset}", {"pending": [f"{c}.{k}" for c, k, _ in pending][:20], "count": len(pending)})
            )

    # comparison / interop --------------------------------------------------------------------------------------------------
    def compare(self, other: Contract) -> Any:
        from veripattern.contract.compare import compare_contracts

        return compare_contracts(self, other)

    def to_json_schema(self) -> tuple[dict[str, Any], list[str]]:
        from veripattern.contract.jsonschema import to_json_schema

        return to_json_schema(self)

    def summary(self) -> str:
        lines = [f"Contract {self.dataset} v{self.version}: {len(self.columns)} column(s), {len(self.constraints)} dataset constraint(s)"]
        for col in self.columns.values():
            enforced = ", ".join(f"{k}={_short(v)}" for k, v in col.constraints.items()) or "(nothing enforced)"
            lines.append(f"  {col.name}: {enforced}")
            if col.inferred:
                lines.append("    inferred (not enforced): " + ", ".join(f"{k}={_short(v)}" for k, v in col.inferred.items()))
        return "\n".join(lines)

    def preview(self) -> None:
        print(self.summary())

    def __repr__(self) -> str:
        return f"Contract(dataset={self.dataset!r}, version={self.version!r}, columns={len(self.columns)}, pending={len(self.pending())})"


def _short(value: Any, limit: int = 60) -> str:
    text = json.dumps(to_jsonable(value), ensure_ascii=False)
    return text if len(text) <= limit else text[: limit - 1] + "…"


def _engine_spec(constraints: Mapping[str, Any]) -> dict[str, Any]:
    spec: dict[str, Any] = {}
    has_semantic = "semantic_type" in constraints
    for key, value in constraints.items():
        if key == "type":
            spec["type"] = _ENGINE_TYPE[value]
        elif key == "pattern":
            if has_semantic:
                spec.setdefault("all_of", []).append({"pattern": re.compile(value)})
            else:
                spec["pattern"] = re.compile(value)
        elif key == "patterns":
            alternatives = {"any_of": [{"pattern": re.compile(p)} for p in value]}
            if has_semantic:
                spec.setdefault("all_of", []).append(alternatives)
            else:
                spec.update(alternatives)
        elif key in {"nullable", "unique", "semantic_type", "allowed", "forbidden", "min", "max", "gt", "lt", "min_length", "max_length", "length", "prefix", "suffix", "charset", "severity", "required"}:
            spec[key] = value
    return spec


def _engine_constraints(constraints: list[dict[str, Any]]) -> list[dict[str, Any]]:
    out = []
    for c in constraints:
        item = dict(c)
        if item.get("type") == "when" and "then" in item:
            item["then"] = {col: _engine_spec(spec) for col, spec in item["then"].items()}
        out.append(item)
    return out
