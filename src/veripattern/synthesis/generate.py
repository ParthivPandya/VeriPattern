"""F16 - synthetic data from a discovery profile.

``profile = vp.discover(df); synthetic = profile.generate(rows=10_000, seed=42)``

What it does: every column is generated independently from what discovery retained about it: its null rate, its discovered
formats (weighted by support) and, for native numbers, dates and booleans, its observed range. Output is deterministic for a
given profile, ``rows`` and ``seed``.

What it does not do, and what to expect:

* **It is not a privacy guarantee.** Formats and literal segments (``CUS-``, a country prefix) come from the real data, and
  values are not anonymised or differentially private. A format shared by only a few real values may reveal them.
* **Fidelity is structural, not statistical.** Category vocabularies, value frequencies, text meaning and relationships
  between columns are not retained by discovery, so they are not reproduced (the discovered formats are). Floats are uniform
  in the observed range, booleans are 50/50, ids stay unique when the original column looked unique.
* **Copy check.** Pass ``reference=`` (the original data) to check generated values and rows against it. Generated rows that
  equal an original row are regenerated, and unique-looking columns never reuse an original value. Without a reference no
  such check is possible, and the report says so. A low-entropy column (two plans, ages 20-70) will repeat original values
  by construction; that is reported per column and is not treated as a defect.
* Columns whose values had no describable format (free text) are not generated: they come out empty, with a warning.
"""

from __future__ import annotations

import datetime as _dt
import random
from dataclasses import dataclass, field
from typing import Any

from veripattern.core.exceptions import ConfigurationError
from veripattern.quality.jsonable import to_jsonable
from veripattern.synthesis.regex_sampler import UnsupportedPatternError, sample_regex

PRIVACY_NOTE = (
    "Synthetic data generated from discovered formats is not a privacy guarantee: formats and literal segments come from the real data, "
    "and the copy check only detects exact matches against the reference you supplied."
)
_MAX_ATTEMPTS = 25
_DATE_RANGE = (_dt.date(2000, 1, 1), _dt.date(2030, 12, 31))


def _canon(value: Any) -> Any:
    from veripattern.diffing.diff import _canon as canon

    return canon(value)


@dataclass
class SyntheticReport:
    rows: int
    seed: int
    generated_columns: list[str]
    skipped_columns: dict[str, str]
    reference_checked: bool
    row_copies: int  # generated rows equal to an original row, after avoidance
    regenerated_rows: int
    value_overlap: dict[str, float]  # share of generated non-missing values that also occur in the original column
    assumptions: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    privacy_note: str = PRIVACY_NOTE

    def to_dict(self) -> dict[str, Any]:
        return to_jsonable({
            "rows": self.rows, "seed": self.seed, "generated_columns": self.generated_columns, "skipped_columns": self.skipped_columns,
            "reference_checked": self.reference_checked, "row_copies": self.row_copies, "regenerated_rows": self.regenerated_rows,
            "value_overlap": self.value_overlap, "assumptions": self.assumptions, "warnings": self.warnings, "privacy_note": self.privacy_note,
        })  # fmt: skip

    def format(self) -> str:
        lines = [f"Generated {self.rows:,} row(s), seed={self.seed}, columns: {', '.join(self.generated_columns) or '(none)'}"]
        if self.reference_checked:
            lines.append(f"Copy check against the reference: {self.row_copies} generated row(s) equal an original row; {self.regenerated_rows} row(s) were regenerated to avoid copies.")
            overlap = {c: s for c, s in self.value_overlap.items() if s > 0}
            if overlap:
                lines.append("Value overlap with the original (exact matches): " + ", ".join(f"{c} {s:.1%}" for c, s in overlap.items()))
        else:
            lines.append("No reference data was supplied, so generated values were NOT checked against the original data.")
        lines.extend(f"Skipped {c}: {why}" for c, why in self.skipped_columns.items())
        lines.extend(f"Assumption: {a}" for a in self.assumptions)
        lines.extend(f"! {w}" for w in self.warnings)
        lines.append(self.privacy_note)
        return "\n".join(lines)


@dataclass
class SyntheticData:
    """Generated columns plus the report. Iterate for records, or use ``to_pandas`` / ``to_csv``."""

    columns: dict[str, list[Any]]
    report: SyntheticReport

    def __len__(self) -> int:
        return self.report.rows

    def records(self) -> list[dict[str, Any]]:
        names = list(self.columns)
        return [{n: self.columns[n][i] for n in names} for i in range(len(self))]

    def __iter__(self) -> Any:
        return iter(self.records())

    def to_dict(self) -> dict[str, list[Any]]:
        return {k: list(v) for k, v in self.columns.items()}

    def to_pandas(self) -> Any:
        import pandas as pd

        return pd.DataFrame(self.columns)

    def to_csv(self, path: str) -> None:
        import csv

        names = list(self.columns)
        with open(path, "w", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle)
            writer.writerow(names)
            for i in range(len(self)):
                writer.writerow(["" if self.columns[n][i] is None else self.columns[n][i] for n in names])

    def __repr__(self) -> str:
        return f"SyntheticData(rows={len(self)}, columns={list(self.columns)})"


# --------------------------------------------------------------------------------------------------------------------------
class _ColumnGenerator:
    """Draws values for one column; ``None`` from ``make`` is used when a column cannot be generated."""

    def __init__(self, name: str, col: Any, rng: random.Random, unique: bool, forbidden: set[Any] | None) -> None:
        self.name, self.col, self.rng, self.unique = name, col, rng, unique
        self.forbidden = forbidden or set()
        self.seen: set[Any] = set()
        self.exhausted = False
        self.null_rate = col.n_missing / col.n_rows if col.n_rows else 0.0
        self.reason: str | None = None
        self.assumption: str | None = None
        self._draw = self._build()

    def _build(self) -> Any:
        col, rng = self.col, self.rng
        if col.inferred_type == "empty":
            self.reason = "the column had no values"
            return None
        num = col.numeric
        if col.inferred_type in {"integer", "float"} and num and num.get("min") is not None and not col.patterns:
            lo, hi = float(num["min"]), float(num["max"])
            if col.inferred_type == "integer":
                return lambda: rng.randint(int(lo), int(hi))
            self.assumption = f"{self.name}: floats are drawn uniformly between the observed minimum and maximum, rounded to 4 decimals."
            return lambda: round(rng.uniform(lo, hi), 4)
        if col.inferred_type == "integer" and num and num.get("min") is not None and col.patterns and not col.stored_as_text:
            lo, hi = int(num["min"]), int(num["max"])
            return lambda: rng.randint(lo, hi)
        if col.inferred_type == "boolean" and not col.patterns:
            self.assumption = f"{self.name}: booleans are drawn 50/50 because discovery does not retain their share."
            return lambda: rng.random() < 0.5
        if col.inferred_type in {"date", "datetime"} and num and not col.patterns and not col.stored_as_text:
            lo_d, hi_d = _dt.datetime.fromisoformat(str(num["min"])), _dt.datetime.fromisoformat(str(num["max"]))
            span = max(int((hi_d - lo_d).total_seconds()), 0)
            if col.inferred_type == "date":
                return lambda: (lo_d + _dt.timedelta(seconds=rng.randint(0, span))).date()
            return lambda: lo_d + _dt.timedelta(seconds=rng.randint(0, span))
        if col.inferred_type in {"date", "datetime"} and col.stored_as_text:
            self.assumption = f"{self.name}: the date range is not retained, so ISO dates are drawn between {_DATE_RANGE[0]} and {_DATE_RANGE[1]}."
            span_days = (_DATE_RANGE[1] - _DATE_RANGE[0]).days
            if col.inferred_type == "date":
                return lambda: (_DATE_RANGE[0] + _dt.timedelta(days=rng.randint(0, span_days))).isoformat()
            return lambda: (_dt.datetime.combine(_DATE_RANGE[0], _dt.time()) + _dt.timedelta(seconds=rng.randint(0, span_days * 86400))).isoformat(timespec="seconds")
        if not col.patterns:
            self.reason = "no describable format was discovered (for example free text), so there is nothing to generate from"
            return None
        regexes = [p.regex for p in col.patterns]
        weights = [max(p.support, 1) for p in col.patterns]
        try:
            for r in regexes:  # fail early, not on the first row
                sample_regex(r, random.Random(0))  # nosec B311
        except UnsupportedPatternError as exc:
            self.reason = f"a discovered format cannot be sampled ({exc})"
            return None
        return lambda: sample_regex(rng.choices(regexes, weights)[0], rng)

    @property
    def usable(self) -> bool:
        return self._draw is not None

    def make(self) -> Any:
        if self.rng.random() < self.null_rate:
            return None
        if self.exhausted:
            return self._draw()
        for _ in range(_MAX_ATTEMPTS):
            value = self._draw()
            key = _canon(value)
            if self.unique and (key in self.seen or key in self.forbidden):
                continue
            self.seen.add(key)
            return value
        self.exhausted = True  # the value space is used up: later rows may repeat, and the report says so
        return self._draw()


def generate_from_profile(
    profile: Any,
    rows: int,
    *,
    seed: int = 0,
    reference: Any = None,
    avoid_originals: bool = True,
    columns: list[str] | None = None,
) -> SyntheticData:
    """Generate ``rows`` synthetic records from a :class:`~veripattern.inference.DiscoveryProfile` (see the module notes)."""
    if isinstance(rows, bool) or not isinstance(rows, int) or rows < 0:
        raise ConfigurationError("rows must be a non-negative integer.")
    names = list(profile.columns) if columns is None else list(columns)
    unknown = [n for n in names if n not in profile.columns]
    if unknown:
        raise ConfigurationError(f"columns {unknown} are not in the profile. Available: {list(profile.columns)}")
    rng = random.Random(seed)  # nosec B311
    ref_columns: dict[str, list[Any]] = {}
    if reference is not None:
        from veripattern.diffing.diff import _as_table

        table = _as_table(reference)
        ref_columns = {n: table.column(n) for n in names if n in table.columns}
    ref_values = {n: {_canon(v) for v in vals if _canon(v) is not None} for n, vals in ref_columns.items()}
    generators: dict[str, _ColumnGenerator] = {}
    skipped: dict[str, str] = {}
    for n in names:
        col = profile.columns[n]
        present = col.n_rows - col.n_missing - col.n_empty
        unique = present > 1 and col.n_distinct >= 0.99 * present
        gen = _ColumnGenerator(n, col, random.Random(rng.random()), unique, ref_values.get(n) if avoid_originals else None)  # nosec B311
        if gen.usable:
            generators[n] = gen
        else:
            skipped[n] = gen.reason or "not generated"
    generated = list(generators)
    out: dict[str, list[Any]] = {n: [] for n in names}
    ref_rows: set[tuple[Any, ...]] = set()
    check_rows = bool(ref_columns) and bool(generated) and all(n in ref_columns for n in generated)
    if check_rows:
        ref_rows = {tuple(_canon(ref_columns[n][i]) for n in generated) for i in range(len(ref_columns[generated[0]]))}
    regenerated = copies = 0
    for _ in range(rows):
        for attempt in range(_MAX_ATTEMPTS):
            row = {n: g.make() for n, g in generators.items()}
            if not (check_rows and avoid_originals) or tuple(_canon(row[n]) for n in generated) not in ref_rows:
                break
            regenerated += 1
        if check_rows and tuple(_canon(row[n]) for n in generated) in ref_rows:
            copies += 1
        for n in names:
            out[n].append(row.get(n))
    overlap: dict[str, float] = {}
    for n in generated:
        if n in ref_values:
            present_values = [v for v in out[n] if v is not None]
            overlap[n] = sum(1 for v in present_values if _canon(v) in ref_values[n]) / len(present_values) if present_values else 0.0
    warnings = [f"{n} was not generated: {why}." for n, why in skipped.items()]
    for n, g in generators.items():
        if g.unique and len({_canon(v) for v in out[n] if v is not None}) < sum(1 for v in out[n] if v is not None):
            warnings.append(f"{n} looked unique in the original but its format has too few possible values for {rows:,} unique rows; some repeat.")
    if reference is not None and not check_rows and generated:
        warnings.append("The row-copy check was skipped because the reference lacks some generated columns.")
    if copies:
        warnings.append(f"{copies} generated row(s) still equal an original row after {_MAX_ATTEMPTS} attempts; the value space of these columns is too small to avoid copies.")
    report = SyntheticReport(rows, seed, generated, skipped, bool(ref_columns), copies, regenerated, overlap,
                             [g.assumption for g in generators.values() if g.assumption], warnings)  # fmt: skip
    return SyntheticData(out, report)
