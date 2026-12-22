"""Automatic data-quality profiling with documented thresholds, an explainable quality score and safe exports."""

from __future__ import annotations

import json
import math
import os
import statistics
import sys
from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass, field
from typing import Any

from veripattern.core.exceptions import ConfigurationError
from veripattern.inference.discovery import _py_kind, _text_type
from veripattern.quality.jsonable import to_jsonable
from veripattern.quality.results import Severity, ValidationIssue
from veripattern.quality.table import Table, detect_format, load_table
from veripattern.quality.values import is_empty, is_missing

MODES = ("quick", "standard", "detailed")
DEFAULT_WEIGHTS = {"completeness": 0.35, "uniqueness": 0.20, "consistency": 0.30, "type_purity": 0.15}


@dataclass(frozen=True)
class ProfileConfig:
    mode: str = "standard"
    sample: int | None = None  # rows; ``None`` profiles every row
    seed: int = 0
    weights: dict[str, float] = field(default_factory=lambda: dict(DEFAULT_WEIGHTS))
    missing_warn: float = 0.5  # share of missing values that raises a warning
    near_constant: float = 0.99  # share held by the most common value
    outlier_iqr: float = 1.5
    correlation: float = 0.95
    rare_format_share: float = 0.01
    max_relationship_columns: int = 30
    critical_score_cap: float = 0.5

    def __post_init__(self) -> None:
        if self.mode not in MODES:
            raise ConfigurationError(f"mode must be one of {MODES}, got {self.mode!r}.")
        unknown = set(self.weights) - set(DEFAULT_WEIGHTS)
        if unknown or not self.weights or any(w < 0 for w in self.weights.values()) or sum(self.weights.values()) <= 0:
            raise ConfigurationError(f"weights must be non-negative, sum to more than 0, and only use {sorted(DEFAULT_WEIGHTS)}.")


@dataclass
class ColumnProfile:
    name: str
    dtype: str
    count: int
    missing: int
    empty: int
    unique: int | None
    stats: dict[str, Any] = field(default_factory=dict)
    top_formats: list[dict[str, Any]] = field(default_factory=list)
    rare_formats: list[dict[str, Any]] = field(default_factory=list)
    top_values: list[tuple[Any, int]] = field(default_factory=list)
    approximate: bool = False

    @property
    def missing_pct(self) -> float:
        return self.missing / self.count if self.count else 0.0

    @property
    def cardinality(self) -> float | None:
        present = self.count - self.missing
        return self.unique / present if self.unique is not None and present else None

    def to_dict(self, *, include_values: bool = False) -> dict[str, Any]:
        out: dict[str, Any] = {
            "name": self.name, "dtype": self.dtype, "count": self.count, "missing": self.missing, "missing_pct": round(self.missing_pct, 6),
            "empty": self.empty, "unique": self.unique, "cardinality": None if self.cardinality is None else round(self.cardinality, 6),
            "approximate": self.approximate, "stats": self.stats, "top_formats": self.top_formats, "rare_formats": self.rare_formats,
        }  # fmt: skip
        if include_values:
            out["top_values"] = [{"value": v, "count": c} for v, c in self.top_values]
        return to_jsonable(out)


@dataclass
class DataProfile:
    """Result of :func:`profile`. All statistics are computed locally; exports exclude raw values unless asked."""

    n_rows: int
    n_columns: int
    columns: dict[str, ColumnProfile]
    dataset: dict[str, Any]
    issues: list[ValidationIssue]
    relationships: dict[str, Any]
    score: dict[str, Any]
    config: ProfileConfig
    source: str = "data"
    sampled_from: int | None = None

    @property
    def approximate(self) -> bool:
        return self.sampled_from is not None

    def to_dict(self, *, include_values: bool = False) -> dict[str, Any]:
        return {
            "veripattern_profile_version": 1, "source": self.source, "mode": self.config.mode, "approximate": self.approximate,
            "sampled_from": self.sampled_from, "dataset": self.dataset, "score": self.score,
            "issues": [i.to_dict(include_values=include_values) for i in self.issues],
            "columns": {n: c.to_dict(include_values=include_values) for n, c in self.columns.items()},
            "relationships": self.relationships,
        }  # fmt: skip

    def to_json(self, path: str | None = None, *, include_values: bool = False, indent: int = 2) -> str:
        text = json.dumps(to_jsonable(self.to_dict(include_values=include_values)), indent=indent, ensure_ascii=False, allow_nan=False)
        if path is not None:
            with open(path, "w", encoding="utf-8") as handle:
                handle.write(text)
        return text

    def format(self, *, include_values: bool = False) -> str:
        d = self.dataset
        lines = [
            f"Profile of {self.source}: {self.n_rows} rows x {self.n_columns} columns (mode={self.config.mode}"
            + (f"; APPROXIMATE: sampled {self.n_rows} of {self.sampled_from} rows" if self.approximate else "") + ")",
            f"Quality score: {self.score['score']:.1%} ({self.score['status']}); components: "
            + ", ".join(f"{k}={v:.1%}" for k, v in self.score["components"].items()),
            f"Missing cells: {d['missing_cells']} ({d['missing_cell_pct']:.1%}); duplicate rows: {d.get('duplicate_rows', 'n/a')}; empty records: {d['empty_records']}",
            "Types: " + ", ".join(f"{k}={v}" for k, v in sorted(d["dtype_distribution"].items())),
            f"Estimated memory: {d['memory_bytes_estimate']:,} bytes ({d['memory_method']})",
            "", "Column               type      missing   unique  notes",
        ]  # fmt: skip
        for col in self.columns.values():
            notes = []
            if col.stats.get("constant"):
                notes.append("constant")
            if col.top_formats:
                notes.append(f"top format {col.top_formats[0]['mask']} ({col.top_formats[0]['share']:.0%})")
            uniq = "n/a" if col.unique is None else str(col.unique)
            lines.append(f"{col.name[:20]:<20} {col.dtype:<9} {col.missing_pct:>7.1%} {uniq:>8}  {'; '.join(notes)}")
        if self.issues:
            lines += ["", f"Issues ({len(self.issues)}):"]
            lines += [f"  [{i.severity.value}] {i.code}" + (f" ({i.column})" if i.column else "") + f": {i.message}" for i in self.issues[:25]]
        return "\n".join(lines)

    def show(self) -> None:
        print(self.format())

    def to_markdown(self, path: str | None = None) -> str:
        from veripattern.reporting.html import table_md

        d = self.dataset
        parts = [f"# Data profile: {self.source}", "", f"- Rows: {self.n_rows}; columns: {self.n_columns}; mode: {self.config.mode}"
                 + (f"; **approximate** (sample of {self.sampled_from})" if self.approximate else ""),
                 f"- Quality score: **{self.score['score']:.1%}** ({self.score['status']})",
                 f"- Missing cells: {d['missing_cells']} ({d['missing_cell_pct']:.1%}); duplicate rows: {d.get('duplicate_rows', 'n/a')}", "",
                 "## Columns", "",
                 table_md(["column", "type", "missing", "unique", "top format"],
                          [(c.name, c.dtype, f"{c.missing_pct:.1%}", c.unique, c.top_formats[0]["mask"] if c.top_formats else "") for c in self.columns.values()]),
                 "", "## Issues", "",
                 table_md(["severity", "code", "column", "message"], [(i.severity.value, i.code, i.column, i.message) for i in self.issues]) if self.issues else "_none_"]  # fmt: skip
        text = "\n".join(parts) + "\n"
        if path is not None:
            with open(path, "w", encoding="utf-8") as handle:
                handle.write(text)
        return text

    def to_html(self, path: str | None = None, *, include_values: bool = False) -> str:
        from veripattern.reporting.html import profile_to_html

        html = profile_to_html(self, include_values=include_values)
        if path is not None:
            with open(path, "w", encoding="utf-8") as handle:
                handle.write(html)
        return html

    def _repr_html_(self) -> str:
        return self.to_html()


# helpers -------------------------------------------------------------------------------------------------------------------
def mask(value: str, limit: int = 40) -> str:
    """Shape of a string with run-length compression: ``AB-1234`` -> ``A{2}-9{4}``. Contains no raw characters except
    punctuation, so it is safe to show in reports."""
    out: list[str] = []
    prev = ""
    run = 0

    def flush() -> None:
        if prev:
            out.append(prev if run == 1 else f"{prev}{{{run}}}")

    for ch in value:
        if ch.isalpha():
            sym = "A" if ch.isupper() else "a"
        elif ch.isdigit():
            sym = "9"
        elif ch.isspace():
            sym = "_"
        else:
            sym = ch
        if sym == prev:
            run += 1
        else:
            flush()
            prev, run = sym, 1
    flush()
    text = "".join(out)
    return text if len(text) <= limit else text[:limit] + "…"


def _quantile(sorted_vals: list[float], q: float) -> float:
    if not sorted_vals:
        return math.nan
    pos = (len(sorted_vals) - 1) * q
    lo, hi = math.floor(pos), math.ceil(pos)
    return sorted_vals[lo] + (sorted_vals[hi] - sorted_vals[lo]) * (pos - lo)


def _numeric_stats(vals: list[float], cfg: ProfileConfig) -> dict[str, Any]:
    finite = sorted(v for v in vals if math.isfinite(v))
    stats: dict[str, Any] = {"infinite": len(vals) - len(finite)}
    if not finite:
        return stats
    stats.update(min=finite[0], max=finite[-1], mean=statistics.fmean(finite), median=_quantile(finite, 0.5))
    stats["std"] = statistics.stdev(finite) if len(finite) > 1 else 0.0
    qs = (0.05, 0.25, 0.5, 0.75, 0.95) if cfg.mode != "detailed" else (0.01, 0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95, 0.99)
    if cfg.mode != "quick":
        stats["quantiles"] = {f"{q:g}": _quantile(finite, q) for q in qs}
        q1, q3 = _quantile(finite, 0.25), _quantile(finite, 0.75)
        iqr = q3 - q1
        lo, hi = q1 - cfg.outlier_iqr * iqr, q3 + cfg.outlier_iqr * iqr
        stats["potential_outliers"] = sum(1 for v in finite if v < lo or v > hi) if iqr > 0 else 0
        stats["outlier_rule"] = f"outside [{lo:.6g}, {hi:.6g}] (Tukey {cfg.outlier_iqr}*IQR); a heuristic, not proof of error"
    return stats


def _hashable(value: Any) -> Any:
    if is_missing(value):
        return (False, None)  # NaN != NaN, so distinct NaN objects would otherwise hide duplicate rows and columns
    try:
        hash(value)
        return (isinstance(value, bool), value)
    except TypeError:
        return ("unhashable", repr(value))


def _profile_column(name: str, values: list[Any], cfg: ProfileConfig, approximate: bool) -> ColumnProfile:
    n = len(values)
    present = [v for v in values if not is_missing(v)]
    missing = n - len(present)
    empty = sum(1 for v in present if is_empty(v))
    nonempty = [v for v in present if not is_empty(v)]
    kinds = Counter(_py_kind(v) for v in nonempty)
    stats: dict[str, Any] = {}
    if not nonempty:
        dtype = "empty"
    elif len(kinds) > 1 and not set(kinds) <= {"int", "float"}:
        dtype = "mixed"
        stats["type_counts"] = dict(sorted(kinds.items()))
    elif set(kinds) <= {"int", "float"}:
        dtype = "integer" if set(kinds) == {"int"} else "float"
    elif set(kinds) == {"bool"}:
        dtype = "boolean"
    elif set(kinds) <= {"date", "datetime"}:
        dtype = "datetime" if "datetime" in kinds else "date"
    elif set(kinds) == {"str"}:
        dtype, leading = _text_type([str(v) for v in nonempty])
        stats["stored_as_text"] = dtype != "string"
        if leading:
            stats["leading_zeros"] = True
    else:
        dtype = "mixed"
    counter: Counter[Any] = Counter(_hashable(v) for v in nonempty)
    unique = len(counter)
    top = [(_unkey(k), c) for k, c in counter.most_common(10)]
    if nonempty:
        stats["constant"] = unique == 1
        share = counter.most_common(1)[0][1] / len(nonempty)
        stats["top_share"] = round(share, 6)
        stats["near_constant"] = share >= cfg.near_constant and unique > 1
    numbers_: list[float] = []
    if dtype in {"integer", "float"}:
        numbers_ = [float(str(v)) if isinstance(v, str) else float(v) for v in nonempty]
    if numbers_:
        stats.update(_numeric_stats(numbers_, cfg))
    if dtype in {"date", "datetime"} and nonempty:
        iso = sorted(v if isinstance(v, str) else v.isoformat() for v in nonempty)
        stats["range"] = {"min": iso[0], "max": iso[-1]}
    top_formats: list[dict[str, Any]] = []
    rare: list[dict[str, Any]] = []
    if dtype in {"string", "mixed"} or stats.get("stored_as_text"):
        texts = [v if isinstance(v, str) else str(v) for v in nonempty]
        lengths = [len(t) for t in texts]
        stats.update(min_length=min(lengths), max_length=max(lengths), mean_length=round(statistics.fmean(lengths), 4))
        if cfg.mode != "quick":
            masks = Counter(mask(t) for t in texts)
            total = len(texts)
            top_formats = [{"mask": m, "count": c, "share": c / total} for m, c in masks.most_common(5)]
            rare = [{"mask": m, "count": c, "share": c / total} for m, c in masks.items() if c / total < cfg.rare_format_share][:5]
            stats["distinct_formats"] = len(masks)
            stats["leading_trailing_whitespace"] = sum(1 for t in texts if t != t.strip())
            stats["repeated_inner_whitespace"] = sum(1 for t in texts if "  " in t.strip())
            lowered: dict[str, set[str]] = {}
            for t in counter_texts(counter):
                lowered.setdefault(t.strip().lower(), set()).add(t.strip())
            stats["case_variants"] = sum(1 for variants in lowered.values() if len(variants) > 1)
    if cfg.mode == "detailed" and 0 < unique <= max(20, int(0.05 * len(nonempty))) and dtype in {"string", "mixed", "integer"}:
        total = len(nonempty)
        stats["rare_categories"] = [{"count": c, "share": c / total} for _k, c in counter.items() if c / total < cfg.rare_format_share][:10]
    return ColumnProfile(name, dtype, n, missing, empty, unique, stats, top_formats, rare, top, approximate)


def _unkey(key: Any) -> Any:
    return key[1]


def counter_texts(counter: Counter[Any]) -> Iterable[str]:
    for key in counter:
        value = _unkey(key)
        if isinstance(value, str):
            yield value


def _issue(code: str, severity: Severity, message: str, column: str | None = None, **evidence: Any) -> ValidationIssue:
    return ValidationIssue(code, message, severity, rule_id=f"profile.{code.lower()}", column=column, source="profiling", evidence=evidence)


def _approx_memory(table: Table, n: int) -> tuple[int, str]:
    total = 0
    sample_n = min(n, 1000)
    for name in table.columns:
        col = table.column(name)
        if not col:
            continue
        step = max(len(col) // sample_n, 1)
        picked = col[::step][:sample_n]
        total += int(sum(sys.getsizeof(v) for v in picked) / max(len(picked), 1) * len(col)) + 8 * len(col)
    return total, "sys.getsizeof estimate of Python objects"


def profile(data: Any, *, config: ProfileConfig | None = None, columns: Iterable[str] | None = None, **options: Any) -> DataProfile:
    """Profile a DataFrame, records, dict of columns, list of values or CSV/JSON/JSONL/Parquet path.

    ``mode``: ``quick`` (counts, missing, types, basic numeric stats), ``standard`` (default; adds formats, whitespace,
    casing, quantiles, outliers, duplicates, quality score) and ``detailed`` (adds relationships such as duplicate
    columns, functional dependencies, correlations and rare categories). ``sample=N`` profiles a deterministic sample
    and marks the profile approximate.
    """
    if config is not None and options:
        raise ConfigurationError("Pass either config= or individual options, not both.")
    cfg = config or ProfileConfig(**options)
    source = "data"
    if isinstance(data, (str, os.PathLike)):
        path = os.fspath(data)
        if not os.path.exists(path):
            raise FileNotFoundError(f"File not found: {path}")
        detect_format(path)
        table = load_table(path)
        source = os.path.basename(path)
    else:
        from veripattern.inference.discovery import _to_table

        table = _to_table(data)
    total_rows = table.n_rows
    sampled_from = None
    if cfg.sample is not None and total_rows > cfg.sample:
        table = table.sample(cfg.sample, cfg.seed)
        sampled_from = total_rows
    selected = list(columns) if columns is not None else table.columns
    missing_cols = [c for c in selected if not table.has_column(c)]
    if missing_cols:
        raise ConfigurationError(f"Unknown column(s) {missing_cols}. Available: {table.columns}")
    n = table.n_rows
    approximate = sampled_from is not None
    profiles = {name: _profile_column(name, table.column(name), cfg, approximate) for name in selected}
    issues: list[ValidationIssue] = []
    critical: list[str] = []

    if n == 0 or not selected:
        issues.append(_issue("EMPTY_DATASET", Severity.CRITICAL, "The dataset has no rows or no columns."))
        critical.append("EMPTY_DATASET")
    for dup in table.duplicates:
        issues.append(_issue("DUPLICATE_COLUMN_NAME", Severity.CRITICAL, f"The column name {dup!r} appears more than once.", dup))
        critical.append("DUPLICATE_COLUMN_NAME")

    cells = n * len(selected)
    missing_cells = sum(p.missing for p in profiles.values())
    dtype_dist = Counter(p.dtype for p in profiles.values())
    empty_records = 0
    if selected and n:
        cols_data = [table.column(c) for c in selected]
        empty_records = sum(1 for i in range(n) if all(is_missing(cd[i]) or is_empty(cd[i]) for cd in cols_data))
    duplicate_rows: int | None = None
    if cfg.mode != "quick" and selected and n:
        seen: set[Any] = set()
        duplicate_rows = 0
        for i in range(n):
            key = tuple(_hashable(cd[i]) for cd in cols_data)
            if key in seen:
                duplicate_rows += 1
            else:
                seen.add(key)
    memory, method = _approx_memory(table, n) if n else (0, "empty")
    dataset = {
        "rows": n, "columns": len(selected), "memory_bytes_estimate": memory, "memory_method": method, "missing_cells": missing_cells,
        "missing_cell_pct": missing_cells / cells if cells else 0.0, "duplicate_rows": duplicate_rows, "empty_records": empty_records,
        "dtype_distribution": dict(dtype_dist),
    }  # fmt: skip
    if duplicate_rows:
        issues.append(_issue("DUPLICATE_ROWS", Severity.WARNING, f"{duplicate_rows} row(s) exactly duplicate an earlier row.", count=duplicate_rows))
    if empty_records:
        issues.append(_issue("EMPTY_RECORDS", Severity.WARNING, f"{empty_records} record(s) have no value in any column.", count=empty_records))

    for name, p in profiles.items():
        if p.dtype == "empty" and n:
            issues.append(_issue("ALL_MISSING", Severity.ERROR, "The column has no usable values.", name))
        elif p.missing_pct >= cfg.missing_warn:
            issues.append(_issue("HIGH_MISSING", Severity.WARNING, f"{p.missing_pct:.0%} of values are missing.", name, missing_pct=p.missing_pct))
        if p.stats.get("constant") and n > 1:
            issues.append(_issue("CONSTANT_COLUMN", Severity.WARNING, "The column has a single distinct value.", name))
        elif p.stats.get("near_constant"):
            issues.append(_issue("NEAR_CONSTANT", Severity.INFO, f"One value accounts for {p.stats['top_share']:.1%} of the data.", name))
        if p.dtype == "mixed":
            issues.append(_issue("MIXED_TYPES", Severity.WARNING, "The column mixes value types: " + ", ".join(f"{k}={v}" for k, v in p.stats.get("type_counts", {}).items()) + ".", name))
        if p.stats.get("infinite"):
            issues.append(_issue("INFINITE_VALUES", Severity.ERROR, f"{p.stats['infinite']} infinite value(s).", name))
        if p.stats.get("leading_trailing_whitespace"):
            issues.append(_issue("WHITESPACE", Severity.WARNING, f"{p.stats['leading_trailing_whitespace']} value(s) have leading or trailing whitespace.", name))
        if p.stats.get("case_variants"):
            issues.append(_issue("INCONSISTENT_CASE", Severity.WARNING, f"{p.stats['case_variants']} value(s) appear in several capitalisations.", name))
        if p.stats.get("potential_outliers"):
            issues.append(_issue("POTENTIAL_OUTLIERS", Severity.INFO, f"{p.stats['potential_outliers']} potential outlier(s) ({p.stats['outlier_rule']}).", name))
        if len(p.top_formats) > 1 and p.top_formats[0]["share"] < 0.9:
            issues.append(_issue("STRUCTURAL_INCONSISTENCY", Severity.INFO, f"{p.stats.get('distinct_formats', len(p.top_formats))} distinct formats; the most common covers {p.top_formats[0]['share']:.0%}.", name))
        if p.stats.get("leading_zeros"):
            issues.append(_issue("LEADING_ZEROS", Severity.INFO, "Digit strings with leading zeros are kept as text identifiers.", name))

    relationships: dict[str, Any] = {}
    if cfg.mode == "detailed" and n:
        relationships = _relationships(table, selected, profiles, cfg)
        for a, b in relationships.get("duplicate_columns", []):
            issues.append(_issue("DUPLICATE_COLUMNS", Severity.WARNING, f"Columns {a!r} and {b!r} hold identical values.", a, other=b))
        for item in relationships.get("high_correlations", []):
            issues.append(_issue("HIGH_CORRELATION", Severity.INFO, f"{item['a']!r} and {item['b']!r} are strongly correlated (r={item['r']:.3f}); correlation is not causation.", item["a"], other=item["b"]))
    score = _score(profiles, dataset, cfg, critical, issues)
    return DataProfile(n, len(selected), profiles, dataset, sorted(issues, key=lambda i: (-i.severity.rank, i.code, i.column or "")), relationships, score, cfg, source, sampled_from)


def _relationships(table: Table, names: list[str], profiles: dict[str, ColumnProfile], cfg: ProfileConfig) -> dict[str, Any]:
    out: dict[str, Any] = {"duplicate_columns": [], "functional_dependencies": [], "high_correlations": [], "notes": []}
    if len(names) > cfg.max_relationship_columns:
        out["notes"].append(f"Relationship analysis limited to the first {cfg.max_relationship_columns} columns.")
        names = names[: cfg.max_relationship_columns]
    keyed = {c: [_hashable(v) for v in table.column(c)] for c in names}
    for i, a in enumerate(names):
        for b in names[i + 1 :]:
            if keyed[a] == keyed[b]:
                out["duplicate_columns"].append([a, b])
    n = table.n_rows
    for a in names:
        ua = profiles[a].unique
        if ua is None or ua <= 1 or ua >= n:  # constants and keys determine/are determined trivially
            continue
        for b in names:
            if a == b or (profiles[b].unique or 0) <= 1:
                continue
            mapping: dict[Any, Any] = {}
            ok = True
            for va, vb in zip(keyed[a], keyed[b], strict=True):
                if va[1] is None or vb[1] is None:
                    continue
                if mapping.setdefault(va, vb) != vb:
                    ok = False
                    break
            if ok and mapping:
                out["functional_dependencies"].append({"determinant": a, "dependent": b, "note": "holds in the profiled rows only"})
    numeric = [c for c in names if profiles[c].dtype in {"integer", "float"}]
    for i, a in enumerate(numeric):
        for b in numeric[i + 1 :]:
            pairs = [(float(x), float(y)) for x, y in zip(table.column(a), table.column(b), strict=True) if not is_missing(x) and not is_missing(y) and math.isfinite(float(x)) and math.isfinite(float(y))]
            if len(pairs) > 2:
                xs, ys = zip(*pairs, strict=True)
                try:
                    r = statistics.correlation(xs, ys)
                except statistics.StatisticsError:
                    continue
                if abs(r) >= cfg.correlation:
                    out["high_correlations"].append({"a": a, "b": b, "r": r, "n": len(pairs)})
    return out


def _score(profiles: dict[str, ColumnProfile], dataset: dict[str, Any], cfg: ProfileConfig, critical: list[str], issues: list[ValidationIssue]) -> dict[str, Any]:
    """Quality score = sum(weight_i * component_i) / sum(weights).

    completeness = 1 - missing_cells / cells; uniqueness = 1 - duplicate_rows / rows; consistency = mean over text columns of
    the share held by the most common format (1.0 if there are none); type_purity = share of non-empty columns that are not
    mixed-type. Components that cannot be computed in the chosen mode are omitted and the weights renormalised.
    The score never hides critical problems: with any critical issue the score is capped and the status is "critical".
    """
    comps: dict[str, float] = {"completeness": 1.0 - dataset["missing_cell_pct"]}
    if dataset["duplicate_rows"] is not None and dataset["rows"]:
        comps["uniqueness"] = 1.0 - dataset["duplicate_rows"] / dataset["rows"]
    shares = [p.top_formats[0]["share"] for p in profiles.values() if p.top_formats]
    if profiles and any(p.top_formats for p in profiles.values()) or cfg.mode != "quick":
        comps["consistency"] = statistics.fmean(shares) if shares else 1.0
    typed = [p for p in profiles.values() if p.dtype != "empty"]
    comps["type_purity"] = (sum(1 for p in typed if p.dtype != "mixed") / len(typed)) if typed else 1.0
    weights = {k: cfg.weights.get(k, 0.0) for k in comps}
    wsum = sum(weights.values())
    raw = sum(weights[k] * comps[k] for k in comps) / wsum if wsum else 0.0
    worst = max((i.severity for i in issues), key=lambda s: s.rank, default=None)
    score = raw
    if critical:
        score = min(raw, cfg.critical_score_cap)
    status = "critical" if critical else "attention" if worst is not None and worst.rank >= Severity.ERROR.rank else "ok"
    if status == "ok" and any(i.severity is Severity.WARNING for i in issues):
        status = "review"
    return {"score": score, "raw_score": raw, "status": status, "components": comps, "weights": weights, "critical_issues": sorted(set(critical)),
            "formula": "sum(weight_i * component_i) / sum(weight_i); capped at critical_score_cap when any critical issue exists"}  # fmt: skip
