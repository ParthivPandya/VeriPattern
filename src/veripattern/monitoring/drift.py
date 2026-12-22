"""Input-data drift between a baseline fingerprint and new data (or another fingerprint).

This reports *data* drift only. A drift finding is not evidence of concept drift or of degraded model quality; it says
the incoming data differs from the baseline in a measurable way. Severity is driven by effect sizes and affected-record
shares (heuristic thresholds, configurable); significance tests only decide whether a small difference can be
distinguished from sampling noise, with Benjamini-Hochberg control across all tests in a report.
"""

from __future__ import annotations

import json
import os
import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from enum import Enum
from typing import Any

from veripattern.core.exceptions import ConfigurationError
from veripattern.fingerprinting.fingerprint import (
    OTHER,
    ColumnFingerprint,
    Fingerprint,
    FingerprintConfig,
    fingerprint,
    load_fingerprint,
)
from veripattern.monitoring import stats
from veripattern.quality.jsonable import to_jsonable
from veripattern.quality.table import Table
from veripattern.quality.values import is_empty, is_missing

_NUMERIC = {"integer", "float"}


class DriftSeverity(str, Enum):
    INFO = "info"
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    CRITICAL = "critical"

    @property
    def rank(self) -> int:
        return ["info", "low", "medium", "high", "critical"].index(self.value)


def _sev(value: float, bands: tuple[float, float, float, float]) -> DriftSeverity:
    """Map ``value`` onto LOW/MEDIUM/HIGH/CRITICAL using ascending band starts; below the first band is INFO."""
    out = DriftSeverity.INFO
    for band, sev in zip(bands, (DriftSeverity.LOW, DriftSeverity.MEDIUM, DriftSeverity.HIGH, DriftSeverity.CRITICAL), strict=True):
        if value >= band:
            out = sev
    return out


@dataclass(frozen=True)
class DriftConfig:
    alpha: float = 0.01  # FDR level for "distinguishable from sampling noise"
    min_rows: int = 30  # below this on either side no statistical conclusions are drawn
    rate_bands: tuple[float, float, float, float] = (0.02, 0.05, 0.15, 0.40)  # absolute change in a share/rate
    js_bands: tuple[float, float, float, float] = (0.03, 0.10, 0.20, 0.50)  # Jensen-Shannon divergence (bits)
    psi_bands: tuple[float, float, float, float] = (0.10, 0.25, 0.50, 1.00)  # PSI; 0.1/0.25 are the conventional cut-offs
    shift_bands: tuple[float, float, float, float] = (0.10, 0.20, 0.50, 0.80)  # Wasserstein/std (Cohen-style magnitudes)
    pattern_bands: tuple[float, float, float, float] = (0.01, 0.05, 0.20, 0.50)  # share of rows in unseen formats
    check_order: bool = False
    report_info: bool = False  # keep INFO findings that are neither statistically real nor structural
    similarity_weights: dict[str, float] = field(default_factory=lambda: {"schema": 0.20, "types": 0.15, "nulls": 0.15, "patterns": 0.25, "distributions": 0.25})


@dataclass
class DriftFinding:
    column: str | None
    kind: str
    severity: DriftSeverity
    explanation: str
    baseline: Any = None
    current: Any = None
    absolute_change: float | None = None
    relative_change: float | None = None
    affected_pct: float | None = None
    evidence: dict[str, Any] = field(default_factory=dict)
    recommendations: list[str] = field(default_factory=list)
    accepted: bool = False

    def to_dict(self) -> dict[str, Any]:
        return to_jsonable({
            "column": self.column, "kind": self.kind, "severity": self.severity.value, "explanation": self.explanation,
            "baseline": self.baseline, "current": self.current, "absolute_change": self.absolute_change, "relative_change": self.relative_change,
            "affected_pct": self.affected_pct, "evidence": self.evidence, "recommendations": self.recommendations, "accepted": self.accepted,
        })  # fmt: skip


_RECS = {
    "column_missing": ["Confirm whether the producer dropped or renamed the column.", "Update the schema/contract if the removal is intended."],
    "column_added": ["Decide whether the new column should be added to the contract or ignored."],
    "dtype_change": ["Check the upstream type cast or export settings.", "Pin the schema at the ingestion boundary."],
    "null_rate_change": ["Investigate upstream joins, optional fields and default handling."],
    "nullability_change": ["Check whether a previously mandatory field is now optional upstream."],
    "new_categories": ["Review the new categories with the data owner; extend the allowed values if legitimate."],
    "removed_categories": ["Confirm the categories were retired rather than lost in extraction."],
    "category_distribution": ["Check for a population or sampling change; compare with business expectations."],
    "numeric_distribution": ["Check units, scaling and filtering upstream; confirm the population has not changed."],
    "range_expansion": ["Confirm that values outside the baseline range are plausible (units, sensors, currencies)."],
    "length_distribution": ["Check truncation, padding or encoding changes."],
    "pattern_drift": ["Compare sample records in the new format with the producer's documentation.", "Add the new format to the contract if it is valid."],
    "pattern_disappeared": ["Confirm whether the old format was deprecated or whether records are missing."],
    "shape_distribution": ["Inspect a sample of the new shapes; the format mix has changed."],
    "prefix_change": ["Check identifier-generation rules for a renamed prefix."],
    "suffix_change": ["Check identifier-generation rules for a renamed suffix."],
    "semantic_type_change": ["Verify the column's meaning has not changed."],
    "insufficient_data": ["Collect more rows before drawing conclusions."],
}


class DriftReport:
    """Findings, similarity components and a summary. Severity levels: info, low, medium, high, critical."""

    def __init__(self, findings: list[DriftFinding], similarity: dict[str, Any], baseline: Fingerprint, current: Fingerprint, config: DriftConfig, notes: list[str]) -> None:
        self.findings = sorted(findings, key=lambda f: (-f.severity.rank, f.column or "", f.kind))
        self.similarity = similarity
        self.baseline = baseline
        self.current = current
        self.config = config
        self.notes = notes

    @property
    def max_severity(self) -> DriftSeverity:
        active = [f for f in self.findings if not f.accepted]
        return max((f.severity for f in active), key=lambda s: s.rank, default=DriftSeverity.INFO)

    @property
    def drifted(self) -> bool:
        return any(f.severity.rank >= DriftSeverity.LOW.rank and not f.accepted for f in self.findings)

    def by_severity(self, minimum: DriftSeverity | str = DriftSeverity.INFO) -> list[DriftFinding]:
        floor = DriftSeverity(minimum) if isinstance(minimum, str) else minimum
        return [f for f in self.findings if f.severity.rank >= floor.rank]

    @property
    def summary(self) -> dict[str, Any]:
        counts = {s.value: 0 for s in DriftSeverity}
        for f in self.findings:
            counts[f.severity.value] += 1
        return {
            "drifted": self.drifted, "max_severity": self.max_severity.value, "findings": len(self.findings), "by_severity": counts,
            "accepted": sum(f.accepted for f in self.findings), "similarity": round(self.similarity["score"], 4) if self.similarity["score"] is not None else None,
            "baseline_rows": self.baseline.n_rows, "current_rows": self.current.n_rows,
        }  # fmt: skip

    def format(self, *, limit: int = 30) -> str:
        sim = self.similarity["score"]
        lines = [f"Structural similarity: {'n/a' if sim is None else f'{sim:.0%}'}  (a descriptive score from stored summaries, not statistical certainty)",
                 f"Rows: baseline {self.baseline.n_rows}, current {self.current.n_rows}. Max severity: {self.max_severity.value}.", "",
                 "Changes detected:"]  # fmt: skip
        if not self.findings:
            lines.append("  (none)")
        for f in self.findings[:limit]:
            where = f"Column: {f.column}\n    " if f.column else ""
            aff = f"  Affected records: {f.affected_pct:.1%}" if f.affected_pct is not None else ""
            tag = " [accepted]" if f.accepted else ""
            lines.append(f"  [{f.severity.value}] {where}{f.kind}{tag}: {f.explanation}{aff}")
        if len(self.findings) > limit:
            lines.append(f"  ... {len(self.findings) - limit} more")
        lines += ["", *[f"Note: {n}" for n in self.notes], "Input drift is not, by itself, evidence of concept drift or model degradation."]
        return "\n".join(lines)

    def show(self) -> None:
        print(self.format())

    def to_dict(self) -> dict[str, Any]:
        return {"summary": self.summary, "similarity": self.similarity, "findings": [f.to_dict() for f in self.findings], "notes": self.notes,
                "disclaimer": "Input data drift only; not evidence of concept drift or model degradation."}  # fmt: skip

    def to_json(self, path: str | None = None, *, indent: int = 2) -> str:
        text = json.dumps(to_jsonable(self.to_dict()), indent=indent, ensure_ascii=False, allow_nan=False)
        if path is not None:
            with open(path, "w", encoding="utf-8") as handle:
                handle.write(text)
        return text

    def to_markdown(self) -> str:
        from veripattern.reporting.html import table_md

        rows = [(f.severity.value, f.column, f.kind, f.explanation, "" if f.affected_pct is None else f"{f.affected_pct:.1%}", "yes" if f.accepted else "") for f in self.findings]
        sim = self.similarity["score"]
        return "\n".join(["# Drift report", "", f"- Similarity: {'n/a' if sim is None else f'{sim:.0%}'}", f"- Max severity: **{self.max_severity.value}**", "",
                          table_md(["severity", "column", "kind", "explanation", "affected", "accepted"], rows) if rows else "_no changes detected_"])  # fmt: skip

    def to_html(self, path: str | None = None) -> str:
        from veripattern.reporting.html import drift_to_html

        html = drift_to_html(self)
        if path is not None:
            with open(path, "w", encoding="utf-8") as handle:
                handle.write(html)
        return html

    def _repr_html_(self) -> str:
        return self.to_html()


# comparison -----------------------------------------------------------------------------------------------------------------
def _quantile_map(col: ColumnFingerprint) -> dict[float, float]:
    q = (col.numeric or {}).get("quantiles", {})
    return {float(k) / 100: float(v) for k, v in q.items()}


def _align_categories(b: Mapping[str, float], c: Mapping[str, float]) -> tuple[dict[str, float], dict[str, float]]:
    """Pool categories unseen on one side into ``__other__`` when that side already pools rare categories."""
    nb, nc = dict(b), dict(c)
    if OTHER in b:
        extra = [k for k in c if k not in b and k != OTHER]
        nc[OTHER] = nc.get(OTHER, 0.0) + sum(nc.pop(k) for k in extra)
    if OTHER in c:
        extra = [k for k in b if k not in c and k != OTHER]
        nb[OTHER] = nb.get(OTHER, 0.0) + sum(nb.pop(k) for k in extra)
    return nb, nc


class _Tests:
    def __init__(self) -> None:
        self.entries: list[tuple[DriftFinding, float]] = []

    def add(self, finding: DriftFinding, p: float | None) -> None:
        if p is not None:
            self.entries.append((finding, p))

    def apply(self, alpha: float) -> None:
        adjusted = stats.bh_adjust([p for _, p in self.entries])
        for (finding, p), adj in zip(self.entries, adjusted, strict=True):
            finding.evidence.update(p_value=round(p, 8), p_adjusted=None if adj is None else round(adj, 8), alpha=alpha, significant=bool(adj is not None and adj < alpha))
            if adj is not None and adj >= alpha and finding.severity.rank > DriftSeverity.INFO.rank:
                finding.evidence["downgraded"] = "difference not distinguishable from sampling noise at this sample size"
                finding.severity = DriftSeverity.INFO


def _looks_numeric(text: str) -> bool:
    try:
        float(text)
    except ValueError:
        return False
    return True


def _effective_n(col: ColumnFingerprint, n_rows: int) -> float:
    """Rows that actually carry a value: shares and quantile sketches describe non-missing, non-empty values only."""
    return max(n_rows * (1.0 - col.null_rate - col.empty_rate), 0.0)


def _compare_column(name: str, b: ColumnFingerprint, c: ColumnFingerprint, cfg: DriftConfig, tests: _Tests, base_n: int, cur_n: int, table: Table | None) -> list[DriftFinding]:
    out: list[DriftFinding] = []
    enough = base_n >= cfg.min_rows and cur_n >= cfg.min_rows

    def add(kind: str, severity: DriftSeverity, text: str, **kw: Any) -> DriftFinding:
        f = DriftFinding(name, kind, severity, text, recommendations=list(_RECS.get(kind, [])), **kw)
        out.append(f)
        return f

    # type -----------------------------------------------------------------------------------------------------
    if b.dtype != c.dtype and "empty" not in (b.dtype, c.dtype):
        widening = (b.dtype, c.dtype) == ("integer", "float")
        numeric_flip = (b.dtype in _NUMERIC) != (c.dtype in _NUMERIC)
        sev = DriftSeverity.LOW if widening else DriftSeverity.CRITICAL if numeric_flip else DriftSeverity.HIGH
        affected: float | None = None
        how = "column-level inferred type (the share of affected rows is not known without the raw data)"
        if numeric_flip and b.dtype in _NUMERIC and table is not None and table.has_column(name):
            texts = [v for v in table.column(name) if not is_missing(v) and not is_empty(v)]
            bad = sum(1 for v in texts if isinstance(v, str) and not _looks_numeric(v))
            if texts:
                affected = bad / len(texts)
                how = "exact share of current non-missing values that are not numeric"
                # a handful of stray tokens ("N/A", "94105-1234") flips the inferred type of the whole column
                sev = max(_sev(affected, cfg.rate_bands), DriftSeverity.LOW, key=lambda s: s.rank) if affected < 0.5 else sev
        f = add("dtype_change", sev, f"type changed from {b.dtype} to {c.dtype}" + (" (compatible widening)" if widening else ""), baseline=b.dtype, current=c.dtype, affected_pct=affected if affected is not None else (1.0 if widening else None))
        f.evidence["method"] = how
    if b.semantic_type != c.semantic_type and b.semantic_type:
        add("semantic_type_change", DriftSeverity.MEDIUM, f"semantic type changed from {b.semantic_type} to {c.semantic_type or 'none detected'}", baseline=b.semantic_type, current=c.semantic_type, affected_pct=None)
    # missing values -----------------------------------------------------------------------------------------------
    d_null = c.null_rate - b.null_rate
    if abs(d_null) > 0 and enough:
        x1, x2 = round(b.null_rate * base_n), round(c.null_rate * cur_n)
        _z, p = stats.two_proportion_z(x1, base_n, x2, cur_n)
        sev = _sev(abs(d_null), cfg.rate_bands)
        kind = "nullability_change" if b.null_rate == 0 and c.null_rate > 0 else "null_rate_change"
        if kind == "nullability_change" and sev.rank < DriftSeverity.MEDIUM.rank and c.null_rate >= cfg.rate_bands[0]:
            sev = DriftSeverity.MEDIUM
        f = add(kind, sev, f"missing-value rate changed from {b.null_rate:.1%} to {c.null_rate:.1%}", baseline=b.null_rate, current=c.null_rate, absolute_change=d_null,
                relative_change=(d_null / b.null_rate if b.null_rate else None), affected_pct=abs(d_null), evidence={"method": "pooled two-proportion z-test", "effect_size_cohens_h": round(stats.cohens_h(c.null_rate, b.null_rate), 4)})  # fmt: skip
        tests.add(f, p)
    # categories --------------------------------------------------------------------------------------------------
    if b.categories and c.categories and enough:
        bc, cc = _align_categories(b.categories, c.categories)
        jsd = stats.js_divergence(bc, cc)
        new = {k: v for k, v in cc.items() if k not in bc and k != OTHER}
        gone = {k: v for k, v in bc.items() if k not in cc and k != OTHER}
        if new:
            share = sum(new.values())
            add("new_categories", max(_sev(share, cfg.rate_bands), DriftSeverity.LOW), f"{len(new)} new categor{'y' if len(new) == 1 else 'ies'} covering {share:.1%} of current rows", baseline=sorted(bc)[:20], current=sorted(new)[:20], affected_pct=share, evidence={"count": len(new)})  # fmt: skip
        if gone:
            share = sum(gone.values())
            add("removed_categories", max(_sev(share, cfg.rate_bands), DriftSeverity.LOW), f"{len(gone)} categor{'y' if len(gone) == 1 else 'ies'} present in the baseline ({share:.1%} of baseline rows) no longer appear", baseline=sorted(gone)[:20], current=None, affected_pct=share, evidence={"count": len(gone)})  # fmt: skip
        f = DriftFinding(name, "category_distribution", _sev(jsd, cfg.js_bands), f"category frequencies shifted (Jensen-Shannon divergence {jsd:.3f} bits)", evidence={"method": "Jensen-Shannon divergence", "js_divergence": round(jsd, 6)}, recommendations=list(_RECS["category_distribution"]))  # fmt: skip
        counts_b = {k: v * _effective_n(b, base_n) for k, v in bc.items()}
        counts_c = {k: v * _effective_n(c, cur_n) for k, v in cc.items()}
        chi = stats.chi_square_homogeneity(counts_b, counts_c)
        if chi is not None:
            f.evidence.update(chi_square=round(chi[0], 4), dof=chi[1])
        else:
            f.evidence["chi_square"] = "not valid (expected counts below 5)"
        if chi is not None:
            # JS divergence in bits stays small for few-category columns even when shares move a lot; the largest
            # share shift (total variation distance) is only trusted once the chi-square test is valid.
            tv = 0.5 * sum(abs(bc.get(k, 0.0) / (sum(bc.values()) or 1.0) - cc.get(k, 0.0) / (sum(cc.values()) or 1.0)) for k in set(bc) | set(cc))
            f.evidence["total_variation"] = round(tv, 6)
            f.severity = max(f.severity, _sev(tv, cfg.rate_bands), key=lambda s: s.rank)
        if f.severity.rank > DriftSeverity.INFO.rank or jsd > 0:
            out.append(f)
            tests.add(f, chi[2] if chi else None)
            if chi is None and f.severity.rank >= DriftSeverity.LOW.rank:
                f.evidence["note"] = "no significance test (small expected counts); severity reflects effect size only"
    # numeric ----------------------------------------------------------------------------------------------------
    numeric_n = min(int((b.numeric or {}).get("n") or 0), int((c.numeric or {}).get("n") or 0))
    if b.numeric and c.numeric and b.dtype in _NUMERIC and c.dtype in _NUMERIC and enough and numeric_n >= cfg.min_rows:
        qb, qc = _quantile_map(b), _quantile_map(c)
        std = float(b.numeric.get("std") or 0.0)
        w1 = stats.wasserstein_from_sketches(qb, qc)
        psi_val = stats.psi_from_sketches(qb, qc)
        ks = stats.ks_from_sketches(qb, qc)
        if w1 is not None and (psi_val is not None or std == 0):
            scale = std if std > 0 else (abs(float(b.numeric.get("quantiles", {}).get("50", 0))) or 1.0)
            w1n = w1 / scale
            sev = max(_sev(psi_val or 0.0, cfg.psi_bands), _sev(w1n, cfg.shift_bands), key=lambda s: s.rank)
            f = DriftFinding(name, "numeric_distribution", sev, f"numeric distribution shifted (PSI {psi_val if psi_val is not None else float('nan'):.3f}, normalised Wasserstein {w1n:.3f})",
                             baseline={"median": qb.get(0.5), "mean": b.numeric.get("mean")}, current={"median": qc.get(0.5), "mean": c.numeric.get("mean")},
                             absolute_change=(qc.get(0.5, 0) - qb.get(0.5, 0)), relative_change=((qc.get(0.5, 0) - qb[0.5]) / qb[0.5] if qb.get(0.5) else None),
                             evidence={"method": "quantile-sketch approximations (stored 5% quantile grid)", "psi": None if psi_val is None else round(psi_val, 6),
                                       "wasserstein_normalised": round(w1n, 6), "ks_approx": None if ks is None else round(ks, 6)},
                             recommendations=list(_RECS["numeric_distribution"]))  # fmt: skip
            if sev.rank > DriftSeverity.INFO.rank or (psi_val or 0) > 0.02:
                out.append(f)
                tests.add(f, stats.ks_pvalue(ks, int(b.numeric.get("n") or base_n), int(c.numeric.get("n") or cur_n)) if ks is not None else None)
        bmin, bmax = b.numeric.get("min"), b.numeric.get("max")
        cmin, cmax = c.numeric.get("min"), c.numeric.get("max")
        if None not in (bmin, bmax, cmin, cmax) and (cmin < bmin or cmax > bmax):
            if table is not None and table.has_column(name):
                vals = [float(v) for v in table.column(name) if not is_missing(v) and not is_empty(v)]
                share = sum(1 for v in vals if v < bmin or v > bmax) / len(vals) if vals else 0.0
                how = "exact share of current rows outside the baseline range"
            else:
                share = stats.cdf_from_quantiles(qc, bmin - 1e-12 * (abs(bmin) + 1)) + (1.0 - stats.cdf_from_quantiles(qc, bmax))
                how = "approximate share outside the baseline range, from the current quantile sketch"
            span = (bmax - bmin) or abs(bmax) or 1.0
            growth = (max(bmin - cmin, 0) + max(cmax - bmax, 0)) / span
            # For iid data each new value lies outside the baseline range with probability about 2/(n_base+1), so small
            # baselines produce spurious "expansion" unless the floor is the expected share plus three binomial deviations.
            n_base, n_cur = int(b.numeric.get("n") or base_n), int(c.numeric.get("n") or cur_n)
            p0 = 2.0 / (n_base + 1)
            floor = max(0.005, p0 + 3.0 * (p0 * (1 - p0) / max(n_cur, 1)) ** 0.5)
            if share >= floor:  # isolated new extremes are expected sampling behaviour, not drift
                add("range_expansion", _sev(share, cfg.rate_bands), f"{share:.1%} of current values fall outside the baseline range [{bmin:g}, {bmax:g}] (current range [{cmin:g}, {cmax:g}])", baseline=[bmin, bmax], current=[cmin, cmax], affected_pct=share, evidence={"range_growth_vs_baseline_span": round(growth, 4), "method": how})  # fmt: skip
    # strings: length, patterns, affixes ----------------------------------------------------------------------------------
    if b.length and c.length and enough:
        hb, hc = b.length["hist"], c.length["hist"]
        jsd = stats.js_divergence(hb, hc)
        sev = _sev(jsd, cfg.js_bands)
        if sev.rank >= DriftSeverity.LOW.rank:
            add("length_distribution", sev, f"value-length distribution shifted (JS {jsd:.3f}; mean {b.length['mean']:.1f} -> {c.length['mean']:.1f})", baseline=b.length["mean"], current=c.length["mean"], absolute_change=c.length["mean"] - b.length["mean"], evidence={"js_divergence": round(jsd, 6)})  # fmt: skip
    out.extend(_compare_patterns(name, b, c, cfg, table, enough))
    for affix, label in (("prefix", "prefix"), ("suffix", "suffix")):
        base_affix = getattr(b, f"common_{affix}")
        cur_affix = getattr(c, f"common_{affix}")
        if not base_affix or not enough or base_affix == cur_affix:
            continue
        if table is not None and table.has_column(name):
            texts = [v for v in table.column(name) if isinstance(v, str) and v.strip()]
            test = str.startswith if affix == "prefix" else str.endswith
            share = sum(1 for t in texts if not test(t, base_affix)) / len(texts) if texts else 0.0
            if share >= 0.01:
                add(f"{affix}_change", _sev(share, cfg.pattern_bands), f"all baseline values shared the {label} {base_affix!r}; {share:.1%} of current values no longer do", baseline=base_affix, current=cur_affix, affected_pct=share, evidence={"method": "exact share of current values without the baseline " + label})  # fmt: skip
        elif cur_affix:
            add(f"{affix}_change", DriftSeverity.MEDIUM, f"all baseline values shared the {label} {base_affix!r}; current {label}: {cur_affix!r}", baseline=base_affix, current=cur_affix)
    return out


def _compare_patterns(name: str, b: ColumnFingerprint, c: ColumnFingerprint, cfg: DriftConfig, table: Table | None, enough: bool) -> list[DriftFinding]:
    out: list[DriftFinding] = []
    if not enough:
        return out
    if b.dtype in _NUMERIC and c.dtype in _NUMERIC and not b.stored_as_text and not c.stored_as_text:
        return out  # native numbers have no text format; 1 vs 1.0 after int -> float widening is not a format change
    b_re = {p["regex"]: p["share"] for p in b.patterns if p.get("regex")}
    if b_re and all(p.get("regex") for p in b.patterns) and not _all_suppressed(b):
        c_re = {p["regex"]: p["share"] for p in c.patterns if p.get("regex")}
        if table is not None and table.has_column(name):
            texts = [v if isinstance(v, str) else str(v) for v in table.column(name) if not is_missing(v) and not is_empty(v)]
            compiled = [re.compile(r) for r in b_re]
            unseen = [t for t in texts if not any(rx.fullmatch(t) for rx in compiled)]
            share = len(unseen) / len(texts) if texts else 0.0
            method = "exact: share of current rows matching none of the baseline patterns"
        else:
            share = sum(s for r, s in c_re.items() if r not in b_re)
            method = "from pattern shares in the two fingerprints"
        if share > 0:
            sev = _sev(share, cfg.pattern_bands)
            if sev.rank >= DriftSeverity.LOW.rank:
                new_examples = [r for r in c_re if r not in b_re][:3]
                top_b = max(b_re, key=b_re.get)  # type: ignore[arg-type]
                out.append(DriftFinding(name, "pattern_drift", sev, f"{share:.1%} of current rows are in structural formats not seen in the baseline (baseline main pattern {top_b})",
                                        baseline=sorted(b_re, key=lambda r: -b_re[r])[:3], current=new_examples or None, affected_pct=share, evidence={"method": method},
                                        recommendations=list(_RECS["pattern_drift"])))  # fmt: skip
        gone = [r for r, s in b_re.items() if s >= 0.05 and r not in c_re and table is None]
        if gone:
            out.append(DriftFinding(name, "pattern_disappeared", DriftSeverity.MEDIUM, f"{len(gone)} baseline format(s) with >=5% share no longer appear", baseline=gone[:3], current=None, evidence={"method": "pattern lists"},
                                    recommendations=list(_RECS["pattern_disappeared"])))  # fmt: skip
        return out
    if b.shapes and c.shapes:
        jsd = stats.js_divergence({s["mask"]: s["share"] for s in b.shapes}, {s["mask"]: s["share"] for s in c.shapes})
        sev = _sev(jsd, cfg.js_bands)
        if sev.rank >= DriftSeverity.LOW.rank:
            out.append(DriftFinding(name, "shape_distribution", sev, f"format shapes shifted (JS {jsd:.3f}); top shape {b.shapes[0]['mask']} -> {c.shapes[0]['mask']}", baseline=b.shapes[0]["mask"], current=c.shapes[0]["mask"],
                                    evidence={"js_divergence": round(jsd, 6), "method": "shape masks (privacy level has no literal patterns)"}, recommendations=list(_RECS["shape_distribution"])))  # fmt: skip
    return out


def _all_suppressed(col: ColumnFingerprint) -> bool:
    return all(not p.get("regex") for p in col.patterns)


def _similarity(base: Fingerprint, cur: Fingerprint, findings: list[DriftFinding], cfg: DriftConfig) -> dict[str, Any]:
    bcols, ccols = set(base.columns), set(cur.columns)
    common = [c for c in base.columns if c in ccols]
    comps: dict[str, float] = {}
    union = bcols | ccols
    comps["schema"] = len(bcols & ccols) / len(union) if union else 1.0
    if common:
        comps["types"] = sum(base.columns[c].dtype == cur.columns[c].dtype for c in common) / len(common)
        comps["nulls"] = sum(1 - min(abs(base.columns[c].null_rate - cur.columns[c].null_rate), 1.0) for c in common) / len(common)
        pat: list[float] = []
        dist: list[float] = []
        for c in common:
            bp, cp = base.columns[c], cur.columns[c]
            if bp.shapes and cp.shapes:
                bm, cm = {s["mask"]: s["share"] for s in bp.shapes}, {s["mask"]: s["share"] for s in cp.shapes}
                pat.append(sum(min(bm.get(k, 0.0), cm.get(k, 0.0)) for k in set(bm) | set(cm)))
            if bp.categories and cp.categories:
                a, b2 = _align_categories(bp.categories, cp.categories)
                dist.append(1 - stats.js_divergence(a, b2))
            elif bp.numeric and cp.numeric:
                qb, qc = _quantile_map(bp), _quantile_map(cp)
                w1 = stats.wasserstein_from_sketches(qb, qc)
                std = float(bp.numeric.get("std") or 0.0) or abs(qb.get(0.5, 1.0)) or 1.0
                if w1 is not None:
                    dist.append(max(0.0, 1 - min(w1 / std, 1.0)))
        if pat:
            comps["patterns"] = sum(pat) / len(pat)
        if dist:
            comps["distributions"] = sum(dist) / len(dist)
    weights = {k: cfg.similarity_weights.get(k, 0.0) for k in comps}
    total = sum(weights.values())
    score = sum(weights[k] * comps[k] for k in comps) / total if total else None
    return {"score": score, "components": {k: round(v, 6) for k, v in comps.items()}, "weights": weights,
            "formula": "weighted mean of components: schema = Jaccard of column sets; types = share of shared columns with equal type; nulls = mean(1-|null-rate change|); "
                       "patterns = mean overlap (sum of min shares) of format shapes; distributions = mean(1-JS) for categorical or mean(1-min(W1/std,1)) for numeric columns. "
                       "Missing components are omitted and weights renormalised."}  # fmt: skip


def _accepts(accept: Iterable[Any] | None) -> list[tuple[str, str]]:
    rules: list[tuple[str, str]] = []
    for item in accept or []:
        if isinstance(item, str) and ":" in item:
            col, kind = item.split(":", 1)
        elif isinstance(item, (tuple, list)) and len(item) == 2:
            col, kind = item
        elif isinstance(item, Mapping) and "kind" in item:
            col, kind = item.get("column", "*"), item["kind"]
        else:
            raise ConfigurationError(f"Invalid accepted-change entry {item!r}; use 'column:kind', ('column', 'kind') or {{'column':..., 'kind':...}} ('*' matches any).")
        rules.append((str(col), str(kind)))
    return rules


def compare(baseline: Fingerprint | Any, current: Any, *, config: DriftConfig | None = None, accept: Iterable[Any] | None = None, **fp_options: Any) -> DriftReport:
    """Compare ``current`` (data, file path or :class:`Fingerprint`) with a baseline fingerprint (or data/path)."""
    cfg = config or DriftConfig()
    if not isinstance(baseline, Fingerprint):
        baseline = load_fingerprint(baseline) if _is_vpf(baseline) else fingerprint(baseline, **fp_options)
    table: Table | None = None
    if isinstance(current, Fingerprint):
        cur_fp = current
    elif isinstance(current, (str, os.PathLike)) and _is_vpf(current):
        cur_fp = load_fingerprint(current)
    else:
        fp_cfg = FingerprintConfig(**{**baseline.config.__dict__, "sample": None})
        cur_fp = fingerprint(current, config=fp_cfg)
        from veripattern.inference.discovery import _to_table
        from veripattern.quality.table import load_table

        table = load_table(current) if isinstance(current, (str, os.PathLike)) else _to_table(current)
    findings: list[DriftFinding] = []
    notes: list[str] = []
    if baseline.config.privacy != cur_fp.config.privacy:
        notes.append(f"Fingerprints use different privacy levels ({baseline.config.privacy} vs {cur_fp.config.privacy}); only commonly available features were compared.")
    if baseline.n_rows < cfg.min_rows or cur_fp.n_rows < cfg.min_rows:
        findings.append(DriftFinding(None, "insufficient_data", DriftSeverity.INFO, f"fewer than {cfg.min_rows} rows (baseline {baseline.n_rows}, current {cur_fp.n_rows}); statistical comparisons were skipped", recommendations=list(_RECS["insufficient_data"])))
    if baseline.sampled_from or cur_fp.sampled_from:
        notes.append("At least one fingerprint was computed from a sample; shares are approximate.")
    tests = _Tests()
    for name, bcol in baseline.columns.items():
        if name not in cur_fp.columns:
            sev = DriftSeverity.CRITICAL if bcol.null_rate == 0 else DriftSeverity.HIGH
            findings.append(DriftFinding(name, "column_missing", sev, f"column {name!r} is in the baseline but missing from the current data", baseline=bcol.dtype, current=None, affected_pct=1.0, recommendations=list(_RECS["column_missing"])))
            continue
        findings.extend(_compare_column(name, bcol, cur_fp.columns[name], cfg, tests, baseline.n_rows, cur_fp.n_rows, table))
    for name, ccol in cur_fp.columns.items():
        if name not in baseline.columns:
            sev = DriftSeverity.INFO if ccol.null_rate >= 0.999 else DriftSeverity.LOW
            findings.append(DriftFinding(name, "column_added", sev, f"new column {name!r} ({ccol.dtype}) is not in the baseline", baseline=None, current=ccol.dtype, recommendations=list(_RECS["column_added"])))
    if cfg.check_order:
        shared = [c for c in baseline.columns if c in cur_fp.columns]
        if shared != [c for c in cur_fp.columns if c in baseline.columns]:
            findings.append(DriftFinding(None, "column_order", DriftSeverity.INFO, "column order differs from the baseline", baseline=shared, current=[c for c in cur_fp.columns if c in baseline.columns]))
    tests.apply(cfg.alpha)
    if not cfg.report_info:
        keep_always = {"insufficient_data", "column_order", "column_added", "column_missing", "dtype_change"}
        findings = [f for f in findings if f.severity.rank > DriftSeverity.INFO.rank or f.kind in keep_always or f.evidence.get("significant") is True]
    for rule_col, rule_kind in _accepts(accept):
        for f in findings:
            if rule_kind in (f.kind, "*") and rule_col in ((f.column or ""), "*"):
                f.accepted = True
    similarity = _similarity(baseline, cur_fp, findings, cfg)
    return DriftReport(findings, similarity, baseline, cur_fp, cfg, notes)


def _is_vpf(obj: Any) -> bool:
    return isinstance(obj, (str, os.PathLike)) and os.fspath(obj).lower().endswith(".vpf")
