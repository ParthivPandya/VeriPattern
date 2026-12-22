"""Automatic pattern discovery: learn *candidate* structures from examples. Nothing discovered is ever enforced
until a person approves it (see :mod:`veripattern.contract`)."""

from __future__ import annotations

import datetime as _dt
import decimal
import json
import numbers
import os
import re
from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass, field
from typing import Any

from veripattern.core.exceptions import ConfigurationError, UnsupportedInputError
from veripattern.inference.regex import LEVELS, infer_regex
from veripattern.quality.jsonable import to_jsonable
from veripattern.quality.table import Table, _library, detect_format, load_table
from veripattern.quality.values import is_empty, is_missing

_INT = re.compile(r"[-+]?(?:0|[1-9][0-9]*)")
_FLOAT = re.compile(r"[-+]?(?:[0-9]+\.[0-9]*|\.[0-9]+|[0-9]+)(?:[eE][-+]?[0-9]+)?")
_BOOL = {"true", "false"}


@dataclass(frozen=True)
class DiscoveryConfig:
    level: str = "balanced"
    min_samples: int = 10  # below this many non-missing values the result is flagged as limited evidence
    max_patterns: int = 5
    sample: int | None = 100_000  # rows per table; ``None`` uses everything
    seed: int = 0
    semantic: bool = True
    semantic_min_coverage: float = 0.8
    max_examples: int = 3
    max_value_length: int = 256
    alternatives: bool = True
    noise_floor: float | None = 0.02  # see infer_regex: rare formats beside a dominant one are reported as unclassified

    def __post_init__(self) -> None:
        if self.level not in LEVELS:
            raise ConfigurationError(f"level must be one of {LEVELS}, got {self.level!r}.")
        if self.max_patterns < 1 or self.min_samples < 1:
            raise ConfigurationError("max_patterns and min_samples must be at least 1.")


@dataclass
class PatternCandidate:
    """An observed structure proposed as a pattern. ``status`` is always ``candidate``: never an approved rule."""

    regex: str
    description: str
    support: int
    total: int
    role: str  # dominant (>=50%), secondary (>=5%), minor
    examples: list[str]
    assumptions: list[str] = field(default_factory=list)
    alternatives: list[dict[str, str]] = field(default_factory=list)
    status: str = "candidate"

    @property
    def coverage(self) -> float:
        return self.support / self.total if self.total else 0.0

    def to_dict(self, *, include_examples: bool = True) -> dict[str, Any]:
        out = {
            "regex": self.regex, "description": self.description, "support": self.support, "total": self.total,
            "coverage": round(self.coverage, 6), "role": self.role, "status": self.status,
            "assumptions": list(self.assumptions), "alternatives": list(self.alternatives),
        }  # fmt: skip
        if include_examples:
            out["examples"] = list(self.examples)
        return out


@dataclass
class ColumnDiscovery:
    name: str
    inferred_type: str  # integer | float | boolean | date | datetime | string | mixed | empty
    n_rows: int
    n_missing: int
    n_empty: int
    n_distinct: int
    patterns: list[PatternCandidate]
    unclassified: int
    unclassified_examples: list[str]
    semantic_candidates: list[dict[str, Any]]
    ambiguity: list[str]
    limitations: list[str]
    numeric: dict[str, Any] | None = None
    stored_as_text: bool = False
    sampled_from: int | None = None
    leading_zeros: bool = False

    @property
    def n_present(self) -> int:
        return self.n_rows - self.n_missing - self.n_empty

    @property
    def null_pct(self) -> float:
        return self.n_missing / self.n_rows if self.n_rows else 0.0

    @property
    def unclassified_pct(self) -> float:
        return self.unclassified / self.n_present if self.n_present else 0.0

    def to_dict(self, *, include_examples: bool = True) -> dict[str, Any]:
        out = {
            "name": self.name, "inferred_type": self.inferred_type, "stored_as_text": self.stored_as_text, "n_rows": self.n_rows,
            "n_missing": self.n_missing, "n_empty": self.n_empty, "null_pct": round(self.null_pct, 6), "n_distinct": self.n_distinct,
            "patterns": [p.to_dict(include_examples=include_examples) for p in self.patterns], "unclassified": self.unclassified,
            "unclassified_pct": round(self.unclassified_pct, 6), "semantic_candidates": self.semantic_candidates,
            "ambiguity": self.ambiguity, "limitations": self.limitations, "numeric": self.numeric, "leading_zeros": self.leading_zeros,
            "sampled_from": self.sampled_from,
        }  # fmt: skip
        if include_examples:
            out["unclassified_examples"] = list(self.unclassified_examples)
        return to_jsonable(out)


@dataclass
class DiscoveryProfile:
    columns: dict[str, ColumnDiscovery]
    config: DiscoveryConfig
    source: str = "data"

    @property
    def patterns(self) -> list[PatternCandidate] | dict[str, list[PatternCandidate]]:
        """Candidate patterns: a list for single-column input, otherwise ``{column: [patterns]}``."""
        if len(self.columns) == 1:
            return next(iter(self.columns.values())).patterns
        return {name: col.patterns for name, col in self.columns.items()}

    def column(self, name: str) -> ColumnDiscovery:
        try:
            return self.columns[name]
        except KeyError:
            raise KeyError(f"No column {name!r}. Available: {list(self.columns)}") from None

    def summary(self, *, include_examples: bool = True) -> str:
        lines: list[str] = []
        for name, col in self.columns.items():
            lines.append(f"Column: {name}  (type: {col.inferred_type}{', stored as text' if col.stored_as_text else ''}; rows={col.n_rows}, null={col.null_pct:.1%})")
            for i, p in enumerate(col.patterns):
                letter = chr(ord("A") + i)
                lines.append(f"  Pattern {letter}: {p.regex}")
                lines.append(f"    {p.description}")
                lines.append(f"    Coverage: {p.coverage:.1%} ({p.support}/{p.total}); role: {p.role}; status: {p.status}")
                if include_examples and p.examples:
                    lines.append(f"    Examples: {', '.join(p.examples)}")
            if col.unclassified:
                lines.append(f"  Unclassified: {col.unclassified_pct:.1%} ({col.unclassified} value(s) in formats not listed above; not necessarily invalid)")
            for sem in col.semantic_candidates:
                lines.append(f"  Semantic candidate: {sem['pattern']} ({sem['coverage']:.1%} of values)")
            lines.extend(f"  Ambiguity: {a}" for a in col.ambiguity)
            lines.extend(f"  Limitation: {lim}" for lim in col.limitations)
        return "\n".join(lines)

    def show(self) -> None:
        print(self.summary())

    def to_dict(self, *, include_examples: bool = True) -> dict[str, Any]:
        return {
            "veripattern_discovery_version": 1, "source": self.source, "level": self.config.level,
            "columns": {n: c.to_dict(include_examples=include_examples) for n, c in self.columns.items()},
        }  # fmt: skip

    def to_json(self, path: str | None = None, *, include_examples: bool = False, indent: int = 2) -> str:
        text = json.dumps(self.to_dict(include_examples=include_examples), indent=indent, ensure_ascii=False, allow_nan=False)
        if path is not None:
            with open(path, "w", encoding="utf-8") as handle:
                handle.write(text)
        return text

    def to_html(self, path: str | None = None, *, include_examples: bool = False) -> str:
        from veripattern.reporting.html import discovery_to_html

        html = discovery_to_html(self, include_examples=include_examples)
        if path is not None:
            with open(path, "w", encoding="utf-8") as handle:
                handle.write(html)
        return html

    def _repr_html_(self) -> str:
        return self.to_html()

    def to_contract(self, *, dataset: str = "dataset", include_candidates: bool = True) -> Any:
        """Convert observations into an *unapproved* data contract. Review and ``approve`` rules before enforcing."""
        from veripattern.contract.infer import contract_from_discovery

        return contract_from_discovery(self, dataset=dataset, include_candidates=include_candidates)

    def generate(self, rows: int, *, seed: int = 0, reference: Any = None, avoid_originals: bool = True, columns: list[str] | None = None) -> Any:
        """Generate synthetic records from the discovered formats. Not a privacy guarantee; see :mod:`veripattern.synthesis`.

        Pass the original data as ``reference`` to check (and avoid) exact copies of original rows.
        """
        from veripattern.synthesis.generate import generate_from_profile

        return generate_from_profile(self, rows, seed=seed, reference=reference, avoid_originals=avoid_originals, columns=columns)


# discovery -----------------------------------------------------------------------------------------------------------------
def _role(share: float) -> str:
    return "dominant" if share >= 0.5 else "secondary" if share >= 0.05 else "minor"


def _py_kind(value: Any) -> str:
    if isinstance(value, bool) or type(value).__name__ == "bool_":
        return "bool"
    if isinstance(value, numbers.Integral):
        return "int"
    if isinstance(value, (float, decimal.Decimal, numbers.Real)):
        return "float"
    if isinstance(value, str):
        return "str"
    if isinstance(value, _dt.datetime) or type(value).__name__ == "Timestamp":
        return "datetime"
    if isinstance(value, _dt.date):
        return "date"
    return "other"


def _text_type(values: list[str]) -> tuple[str, bool]:
    """Type of text values and whether leading zeros make them identifiers rather than numbers."""
    if all(v.strip().lower() in _BOOL for v in values):
        return "boolean", False
    if all(_INT.fullmatch(v) for v in values):
        return "integer", False
    if all(re.fullmatch(r"[-+]?[0-9]+", v) for v in values):
        return "string", True  # digits with leading zeros: an identifier, never silently a number
    if all(_FLOAT.fullmatch(v) for v in values):
        return "float", False
    from veripattern.patterns.registry import get_registry

    reg = get_registry()
    if all(reg.get("date_iso").matches(v) for v in values):
        return "date", False
    if all(reg.get("datetime_iso8601").matches(v) for v in values):
        return "datetime", False
    return "string", False


def discover_column(name: str, values: list[Any], config: DiscoveryConfig | None = None) -> ColumnDiscovery:
    """Discover candidate patterns for one column of values."""
    cfg = config or DiscoveryConfig()
    n_rows = len(values)
    sampled_from: int | None = None
    if cfg.sample is not None and n_rows > cfg.sample:
        import random

        keep = sorted(random.Random(cfg.seed).sample(range(n_rows), cfg.sample))  # nosec B311
        values = [values[i] for i in keep]
        sampled_from = n_rows
        n_rows = len(values)
    present = [v for v in values if not is_missing(v)]
    n_missing = n_rows - len(present)
    empties = [v for v in present if is_empty(v)]
    present = [v for v in present if not is_empty(v)]
    limitations: list[str] = []
    ambiguity: list[str] = []
    if sampled_from:
        limitations.append(f"Discovered from a deterministic sample of {n_rows} of {sampled_from} rows (seed={cfg.seed}).")
    if not present:
        return ColumnDiscovery(name, "empty", n_rows, n_missing, len(empties), 0, [], 0, [], [], [], ["No non-missing values were available."], sampled_from=sampled_from)
    if len(present) < cfg.min_samples:
        limitations.append(f"Only {len(present)} non-missing value(s) (minimum {cfg.min_samples}): patterns are tentative.")
    kinds = Counter(_py_kind(v) for v in present)
    n_distinct = len({repr(v) if not isinstance(v, (str, int, float, bool)) else v for v in present})
    numeric: dict[str, Any] | None = None
    stored_as_text = False
    leading_zeros = False
    if len(kinds) > 1 and set(kinds) - {"int", "float"}:
        inferred = "mixed"
        ambiguity.append("Mixed Python types: " + ", ".join(f"{k}={v}" for k, v in sorted(kinds.items())) + ". Patterns describe the text form of every value.")
        texts = [str(v) for v in present]
    elif set(kinds) <= {"int", "float"}:
        nums = [float(v) for v in present]
        inferred = "integer" if kinds.keys() == {"int"} else "float"
        finite = [x for x in nums if x not in (float("inf"), float("-inf"))]
        numeric = {"min": min(finite) if finite else None, "max": max(finite) if finite else None, "infinite": len(nums) - len(finite)}
        texts = [str(v) for v in present] if inferred == "integer" else []
        if inferred == "float":
            limitations.append("Float columns are described by their numeric range only; no text pattern is inferred.")
    elif set(kinds) == {"bool"}:
        inferred, texts = "boolean", []
    elif set(kinds) <= {"date", "datetime"}:
        inferred = "datetime" if "datetime" in kinds else "date"
        texts = []
        iso = sorted(v.isoformat() for v in present)
        numeric = {"min": iso[0], "max": iso[-1]}
    elif set(kinds) == {"str"}:
        texts = [v for v in present]
        inferred, leading_zeros = _text_type(texts)
        stored_as_text = inferred in {"integer", "float", "boolean", "date", "datetime"}
        if leading_zeros:
            ambiguity.append("All values are digits but some have leading zeros; treated as text identifiers, not integers.")
    else:
        inferred, texts = "mixed", [str(v) for v in present]
    patterns: list[PatternCandidate] = []
    unclassified = 0
    unclassified_examples: list[str] = []
    semantic: list[dict[str, Any]] = []
    if texts:
        res = infer_regex(texts, level=cfg.level, max_alternatives=cfg.max_patterns, max_value_length=cfg.max_value_length, min_samples=cfg.min_samples, noise_floor=cfg.noise_floor)
        total = res.total
        for alt in res.alternatives:
            share = alt.support / total if total else 0.0
            cand = PatternCandidate(f"^{alt.regex}$", alt.description, alt.support, total, _role(share), list(alt.examples)[: cfg.max_examples], list(res.assumptions))
            patterns.append(cand)
        covered = sum(p.support for p in patterns)
        unclassified = max(total - covered, 0) + res.excluded.get("too_long", 0)
        if unclassified:
            pat_res = [re.compile(p.regex) for p in patterns]
            seen: list[str] = []
            for t in dict.fromkeys(texts):
                if not any(p.fullmatch(t) for p in pat_res):
                    seen.append(t)
                    if len(seen) >= cfg.max_examples:
                        break
            unclassified_examples = seen
        if cfg.alternatives and patterns:
            patterns[0].alternatives = _level_alternatives(texts, cfg, patterns[0].regex)
        if res.warnings:
            limitations.extend(w for w in res.warnings if w not in limitations)
        if cfg.semantic and set(kinds) == {"str"} and inferred in {"string", "date", "datetime", "boolean"}:
            from veripattern.patterns.registry import get_registry

            found = get_registry().detect(texts, min_coverage=cfg.semantic_min_coverage)
            semantic = [{"pattern": d.pattern, "category": d.category, "coverage": d.coverage} for d in found]
            if len(semantic) > 1:
                ambiguity.append("Several semantic types fit these values: " + ", ".join(s["pattern"] for s in semantic) + ". Choose the one that reflects business meaning.")
    if len(patterns) > 1:
        ambiguity.append(f"{len(patterns)} distinct structural formats were found; multiple valid formats may legitimately coexist.")
    limitations.append("Coverage is the share of sampled values matching a format; it is not statistical confidence that future data will match.")
    return ColumnDiscovery(name, inferred, n_rows, n_missing, len(empties), n_distinct, patterns, unclassified, unclassified_examples, semantic, ambiguity, limitations, numeric, stored_as_text, sampled_from, leading_zeros)


def _level_alternatives(texts: list[str], cfg: DiscoveryConfig, current: str) -> list[dict[str, str]]:
    out: list[dict[str, str]] = []
    for level in LEVELS:
        if level == cfg.level:
            continue
        other = infer_regex(texts, level=level, max_alternatives=1, max_value_length=cfg.max_value_length, noise_floor=cfg.noise_floor)
        if other.regex and other.regex != current:
            out.append({"level": level, "regex": other.regex})
    return out


def discover(
    data: Any,
    *,
    columns: Iterable[str] | None = None,
    config: DiscoveryConfig | None = None,
    **options: Any,
) -> DiscoveryProfile:
    """Discover candidate patterns in a list of values, records, a DataFrame/Series or a CSV/JSON/JSONL/Parquet file path.

    A plain ``str`` is interpreted as a file path (a single string is not a collection). Options are those of
    :class:`DiscoveryConfig` (``level``, ``min_samples``, ``max_patterns``, ``sample``, ``seed``, ...).
    """
    cfg = config or DiscoveryConfig(**options)
    if config is not None and options:
        raise ConfigurationError("Pass either config= or individual options, not both.")
    source = "data"
    if isinstance(data, (str, os.PathLike)):
        path = os.fspath(data)
        if not os.path.exists(path):
            raise FileNotFoundError(f"File not found: {path}. (A plain string is read as a path; pass a list for example values.)")
        detect_format(path)
        table = load_table(path)
        source = os.path.basename(path)
    else:
        table = _to_table(data)
    selected = list(columns) if columns is not None else table.columns
    unknown = [c for c in selected if not table.has_column(c)]
    if unknown:
        raise ConfigurationError(f"Unknown column(s) {unknown}. Available: {table.columns}")
    out: dict[str, ColumnDiscovery] = {}
    for name in selected:
        out[name] = discover_column(name, table.column(name), cfg)
        table.release(name)
    return DiscoveryProfile(out, cfg, source)


def _to_table(data: Any) -> Table:
    lib = _library(data)
    if lib in {"pandas", "polars", "pyarrow"} and type(data).__name__ in {"Series", "ChunkedArray", "Array"}:
        name = str(getattr(data, "name", None) or "values")
        values = data.tolist() if hasattr(data, "tolist") else data.to_list() if hasattr(data, "to_list") else data.to_pylist()
        return Table.from_columns({name: values})
    if lib == "numpy":
        if getattr(data, "ndim", 1) != 1:
            raise UnsupportedInputError("Only 1-dimensional NumPy arrays are supported.")
        return Table.from_columns({"values": data.tolist()})
    if isinstance(data, Table) or lib in {"pandas", "polars", "pyarrow"} or hasattr(data, "keys"):
        return Table.from_any(data)
    if isinstance(data, Iterable):
        items = list(data)
        if items and all(hasattr(r, "keys") for r in items):
            return Table.from_any(items)
        return Table.from_columns({"values": items})
    raise UnsupportedInputError(f"Cannot discover patterns in {type(data).__name__}. Pass a list, records, a DataFrame or a file path.")
