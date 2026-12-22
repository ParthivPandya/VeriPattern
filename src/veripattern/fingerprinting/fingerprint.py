"""Structural and statistical dataset fingerprints. A fingerprint summarises a dataset without retaining raw records.

What is retained, by privacy level (see ``docs/data-quality/drift.md``):

* ``structure`` - schema, types, null/empty rates, cardinality, length distribution, pattern *shapes* (masks such as
  ``A{3}-9{6}``), delimiter statistics, numeric quantiles 5-95. No categories, no literals, no min/max.
* ``standard`` (default) - adds numeric min/max, pattern regexes with literal segments (only for patterns backed by at
  least ``min_count`` rows) and category frequencies (only categories with at least ``min_count`` rows; the rest are
  pooled into ``__other__``).
* ``detailed`` - as standard with up to 200 categories.

No row and no rare category is ever stored. Numeric minima/maxima (``standard``/``detailed``) are individual observed values, so
treat fingerprints of sensitive numeric columns as sensitive, or use ``structure``.
"""

from __future__ import annotations

import json
import math
import os
import re
import statistics
from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from veripattern._version import __version__
from veripattern.core.exceptions import ConfigurationError, UnsupportedInputError
from veripattern.inference.discovery import DiscoveryConfig, _to_table, discover_column
from veripattern.profiling.profile import _quantile, mask
from veripattern.quality.jsonable import to_jsonable
from veripattern.quality.table import Table, detect_format, load_table
from veripattern.quality.values import is_empty, is_missing

FORMAT = "veripattern.fingerprint"
FORMAT_VERSION = "1.0"
PRIVACY_LEVELS = ("structure", "standard", "detailed")
Q_GRID = tuple(range(0, 101, 5))
OTHER = "__other__"


@dataclass(frozen=True)
class FingerprintConfig:
    privacy: str = "standard"
    min_count: int = 5  # k-anonymity style floor for categories and literal patterns
    max_categories: int = 50
    sample: int | None = None
    seed: int = 0
    max_patterns: int = 5
    max_correlation_columns: int = 20

    def __post_init__(self) -> None:
        if self.privacy not in PRIVACY_LEVELS:
            raise ConfigurationError(f"privacy must be one of {PRIVACY_LEVELS}, got {self.privacy!r}.")
        if self.min_count < 1:
            raise ConfigurationError("min_count must be at least 1.")

    def to_dict(self) -> dict[str, Any]:
        return {"privacy": self.privacy, "min_count": self.min_count, "max_categories": self.max_categories, "sample": self.sample,
                "seed": self.seed, "max_patterns": self.max_patterns}  # fmt: skip


@dataclass
class ColumnFingerprint:
    name: str
    dtype: str
    n: int
    null_rate: float
    empty_rate: float
    distinct: int
    semantic_type: str | None = None
    stored_as_text: bool = False
    length: dict[str, Any] | None = None
    patterns: list[dict[str, Any]] = field(default_factory=list)
    shapes: list[dict[str, Any]] = field(default_factory=list)
    delimiters: dict[str, float] = field(default_factory=dict)
    numeric: dict[str, Any] | None = None
    categories: dict[str, float] | None = None
    category_count: int | None = None
    common_prefix: str | None = None
    common_suffix: str | None = None

    def to_dict(self) -> dict[str, Any]:
        out = {k: v for k, v in self.__dict__.items() if v not in (None, {}, [])}
        out["name"], out["dtype"], out["n"] = self.name, self.dtype, self.n
        return to_jsonable(out)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ColumnFingerprint:
        known = set(cls.__dataclass_fields__)
        return cls(**{k: v for k, v in data.items() if k in known})


@dataclass
class Fingerprint:
    """Versioned summary of a dataset. Compare with ``fingerprint.compare(new_data)``."""

    columns: dict[str, ColumnFingerprint]
    n_rows: int
    config: FingerprintConfig
    label: str = ""
    correlations: list[dict[str, Any]] = field(default_factory=list)
    sampled_from: int | None = None
    format_version: str = FORMAT_VERSION
    library_version: str = __version__

    # serialisation ---------------------------------------------------------------------------------------------------
    def to_dict(self) -> dict[str, Any]:
        return {
            "format": FORMAT, "format_version": self.format_version, "library_version": self.library_version, "label": self.label,
            "n_rows": self.n_rows, "sampled_from": self.sampled_from, "config": self.config.to_dict(),
            "schema": [c for c in self.columns], "columns": {n: c.to_dict() for n, c in self.columns.items()},
            "correlations": self.correlations,
        }  # fmt: skip

    def to_json(self, *, indent: int | None = 2) -> str:
        return json.dumps(to_jsonable(self.to_dict()), indent=indent, ensure_ascii=False, allow_nan=False, sort_keys=False)

    def save(self, path: str | os.PathLike[str]) -> None:
        """Write the fingerprint (JSON text, conventionally ``.vpf``). The file contains no executable content."""
        Path(path).write_text(self.to_json() + "\n", encoding="utf-8")

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Fingerprint:
        if not isinstance(data, dict) or data.get("format") != FORMAT:
            raise UnsupportedInputError(f"Not a VeriPattern fingerprint (expected format={FORMAT!r}).")
        version = str(data.get("format_version", ""))
        major = version.split(".")[0]
        if major != FORMAT_VERSION.split(".")[0]:
            raise UnsupportedInputError(
                f"Fingerprint format version {version!r} is not supported by this library (supports {FORMAT_VERSION.split('.')[0]}.x). "
                "Re-create the fingerprint with a compatible VeriPattern version."
            )
        raw_cfg = data.get("config", {})
        cfg = FingerprintConfig(**{k: v for k, v in raw_cfg.items() if k in FingerprintConfig.__dataclass_fields__})
        cols = {n: ColumnFingerprint.from_dict(c) for n, c in data.get("columns", {}).items()}
        return cls(cols, int(data.get("n_rows", 0)), cfg, data.get("label", ""), list(data.get("correlations", [])), data.get("sampled_from"), version, data.get("library_version", ""))

    @property
    def size_bytes(self) -> int:
        return len(self.to_json(indent=None).encode("utf-8"))

    def describe(self) -> str:
        lines = [f"Fingerprint{' ' + self.label if self.label else ''}: {self.n_rows} rows, {len(self.columns)} columns, privacy={self.config.privacy}, format {self.format_version}"]
        for c in self.columns.values():
            top = f"; top shape {c.shapes[0]['mask']} ({c.shapes[0]['share']:.0%})" if c.shapes else ""
            lines.append(f"  {c.name}: {c.dtype}{' (' + c.semantic_type + ')' if c.semantic_type else ''}, null={c.null_rate:.1%}, distinct={c.distinct}{top}")
        return "\n".join(lines)

    def show(self) -> None:
        print(self.describe())

    # comparison ------------------------------------------------------------------------------------------------------
    def compare(self, current: Any, **options: Any) -> Any:
        """Compare against new data (any supported input) or another fingerprint. Returns a ``DriftReport``."""
        from veripattern.monitoring.drift import compare as _compare

        return _compare(self, current, **options)


# construction ----------------------------------------------------------------------------------------------------------------
def _common_affix(values: list[str], *, suffix: bool, min_len: int = 1) -> str | None:
    if not values:
        return None
    first = min(values) if not suffix else min(values, key=lambda s: s[::-1])
    last = max(values) if not suffix else max(values, key=lambda s: s[::-1])
    n = 0
    a, b = (first[::-1], last[::-1]) if suffix else (first, last)
    while n < min(len(a), len(b)) and a[n] == b[n]:
        n += 1
    text = a[:n]
    text = text[::-1] if suffix else text
    return text if len(text) >= min_len and n < len(first) + 1 else None


def _column(name: str, values: list[Any], cfg: FingerprintConfig, disc_cfg: DiscoveryConfig) -> ColumnFingerprint:
    n = len(values)
    present = [v for v in values if not is_missing(v)]
    nonempty = [v for v in present if not is_empty(v)]
    disc = discover_column(name, values, disc_cfg)
    distinct = disc.n_distinct
    fp = ColumnFingerprint(name, disc.inferred_type, n, round((n - len(present)) / n, 6) if n else 0.0, round((len(present) - len(nonempty)) / n, 6) if n else 0.0, distinct, stored_as_text=disc.stored_as_text)
    if disc.semantic_candidates:
        fp.semantic_type = disc.semantic_candidates[0]["pattern"]
    texts = [v if isinstance(v, str) else str(v) for v in nonempty]
    k = cfg.min_count
    if disc.inferred_type in {"integer", "float"} or (disc.stored_as_text and disc.inferred_type in {"integer", "float"}):
        nums = sorted(float(v) for v in nonempty if math.isfinite(float(v)))
        if nums:
            grid = Q_GRID if cfg.privacy != "structure" else tuple(q for q in Q_GRID if 0 < q < 100)
            fp.numeric = {"quantiles": {str(q): round(_quantile(nums, q / 100), 9) for q in grid}, "mean": round(statistics.fmean(nums), 9),
                          "std": round(statistics.stdev(nums), 9) if len(nums) > 1 else 0.0, "n": len(nums)}  # fmt: skip
            if cfg.privacy != "structure":
                fp.numeric.update(min=nums[0], max=nums[-1])
            infinite = len([v for v in nonempty if not math.isfinite(float(v))])
            if infinite:
                fp.numeric["infinite"] = infinite
    if texts and disc.inferred_type not in {"float"}:
        lengths = Counter(len(t) for t in texts)
        total = len(texts)
        lv = sorted(len(t) for t in texts)
        fp.length = {"min": lv[0], "max": lv[-1], "mean": round(statistics.fmean(lv), 6), "hist": {str(length): round(c / total, 6) for length, c in sorted(lengths.items())[:40]}}
        masks = Counter(mask(t) for t in texts)
        fp.shapes = [{"mask": m, "share": round(c / total, 6)} for m, c in sorted(masks.items(), key=lambda kv: (-kv[1], kv[0]))[: cfg.max_patterns]]
        if cfg.privacy != "structure":
            fp.patterns = [
                {"regex": p.regex, "share": round(p.support / total, 6)} if p.support >= k
                else {"regex": None, "share": round(p.support / total, 6), "suppressed": f"fewer than min_count={k} rows"}
                for p in disc.patterns[: cfg.max_patterns]
            ]  # fmt: skip
        delim: Counter[str] = Counter()
        for t in texts:
            for ch in t:
                if not ch.isalnum() and not ch.isspace():
                    delim[ch] += 1
        fp.delimiters = {ch: round(c / total, 6) for ch, c in sorted(delim.items(), key=lambda kv: (-kv[1], kv[0]))[:10]}
        if cfg.privacy != "structure" and total >= k and distinct > 1:
            prefix = _common_affix(texts, suffix=False)
            suffix = _common_affix(texts, suffix=True)
            prefix = re.match(r"\D*", prefix).group() if prefix else None  # digits after the fixed part are data, not structure
            suffix = re.sub(r"^\d+", "", suffix) if suffix else None
            if prefix and len(prefix) <= 12:
                fp.common_prefix = prefix
            if suffix and len(suffix) <= 12:
                fp.common_suffix = suffix
    if cfg.privacy != "structure" and nonempty and disc.inferred_type in {"string", "boolean", "mixed", "integer"} and not (disc.inferred_type == "integer" and not disc.stored_as_text):
        counts = Counter(str(v) for v in nonempty)
        limit = cfg.max_categories if cfg.privacy == "standard" else 200
        if len(counts) <= min(limit, max(2, int(0.5 * len(nonempty)))):
            kept = {c: cnt for c, cnt in counts.items() if cnt >= k}
            if kept:
                total = len(nonempty)
                other = total - sum(kept.values())
                cats = {c: round(cnt / total, 6) for c, cnt in sorted(kept.items(), key=lambda kv: (-kv[1], kv[0]))}
                if other:
                    cats[OTHER] = round(other / total, 6)
                fp.categories, fp.category_count = cats, len(counts)
    return fp


def _correlations(table: Table, cols: dict[str, ColumnFingerprint], cfg: FingerprintConfig) -> list[dict[str, Any]]:
    numeric = [n for n, c in cols.items() if c.numeric is not None and c.dtype in {"integer", "float"}][: cfg.max_correlation_columns]
    out: list[dict[str, Any]] = []
    for i, a in enumerate(numeric):
        for b in numeric[i + 1 :]:
            xs, ys = [], []
            for x, y in zip(table.column(a), table.column(b), strict=True):
                if not is_missing(x) and not is_missing(y):
                    fx, fy = float(x), float(y)
                    if math.isfinite(fx) and math.isfinite(fy):
                        xs.append(fx)
                        ys.append(fy)
            if len(xs) > 2:
                try:
                    r = statistics.correlation(xs, ys)
                except statistics.StatisticsError:
                    continue
                if abs(r) >= 0.5:
                    out.append({"a": a, "b": b, "pearson_r": round(r, 4), "n": len(xs)})
    return out


def fingerprint(data: Any, *, label: str = "", columns: Iterable[str] | None = None, config: FingerprintConfig | None = None, **options: Any) -> Fingerprint:
    """Create a :class:`Fingerprint` from any supported dataset (DataFrame, records, columns, CSV/JSON/JSONL/Parquet path)."""
    if config is not None and options:
        raise ConfigurationError("Pass either config= or individual options, not both.")
    cfg = config or FingerprintConfig(**options)
    if isinstance(data, Fingerprint):
        return data
    if isinstance(data, (str, os.PathLike)):
        path = os.fspath(data)
        if not os.path.exists(path):
            raise FileNotFoundError(f"File not found: {path}")
        detect_format(path)
        table = load_table(path)
        label = label or os.path.basename(path)
    else:
        table = _to_table(data)
    total = table.n_rows
    sampled_from = None
    if cfg.sample is not None and total > cfg.sample:
        table = table.sample(cfg.sample, cfg.seed)
        sampled_from = total
    names = list(columns) if columns is not None else table.columns
    unknown = [c for c in names if not table.has_column(c)]
    if unknown:
        raise ConfigurationError(f"Unknown column(s) {unknown}. Available: {table.columns}")
    disc_cfg = DiscoveryConfig(alternatives=False, sample=None, max_patterns=cfg.max_patterns, semantic=True, noise_floor=None)  # a fingerprint records every observed format, rare ones suppressed
    cols = {name: _column(name, table.column(name), cfg, disc_cfg) for name in names}
    corr = _correlations(table, cols, cfg) if cfg.privacy != "structure" else []
    return Fingerprint(cols, table.n_rows, cfg, label, corr, sampled_from)


def learn(data: Any, **options: Any) -> Fingerprint:
    """Learn a baseline from training/reference data. Equivalent to :func:`fingerprint`; compare new data with
    ``baseline.compare(new_data)``."""
    return fingerprint(data, **options)


def load_fingerprint(path: str | os.PathLike[str]) -> Fingerprint:
    """Load a ``.vpf`` fingerprint. The file is parsed as JSON data only; nothing in it is ever executed."""
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Fingerprint file not found: {p}")
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise UnsupportedInputError(f"{p.name} is not a valid fingerprint file (JSON error at line {exc.lineno}: {exc.msg}).") from exc
    return Fingerprint.from_dict(data)
