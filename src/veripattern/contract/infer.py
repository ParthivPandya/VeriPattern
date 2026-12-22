"""Infer contract *proposals* from data. Everything inferred is an unapproved observation until ``approve()`` is called."""

from __future__ import annotations

import math
import os
from collections import Counter
from collections.abc import Iterable
from typing import Any

from veripattern.contract.model import ColumnContract, Contract
from veripattern.inference.discovery import ColumnDiscovery, DiscoveryConfig, DiscoveryProfile, discover
from veripattern.quality.table import Table
from veripattern.quality.values import is_empty, is_missing

_TYPE_MAP = {"integer": "integer", "float": "number", "boolean": "boolean", "date": "date", "datetime": "datetime", "string": "string"}


def _numeric_range(values: list[Any]) -> tuple[float | int | None, float | int | None]:
    nums = []
    for v in values:
        if is_missing(v) or is_empty(v) or isinstance(v, bool):
            continue
        try:
            f = float(v)
        except (TypeError, ValueError):
            continue
        if math.isfinite(f):
            nums.append(v if isinstance(v, (int, float)) else (int(f) if f.is_integer() and isinstance(v, str) and "." not in v else f))
    if not nums:
        return None, None
    lo, hi = min(nums), max(nums)
    return lo, hi


def column_contract(disc: ColumnDiscovery, values: list[Any] | None, *, include_candidates: bool = True, include_allowed: bool = True, min_count: int = 5) -> ColumnContract:
    inferred: dict[str, Any] = {}
    notes: list[str] = []
    col_type = _TYPE_MAP.get(disc.inferred_type)
    if col_type:
        inferred["type"] = col_type
        if disc.stored_as_text:
            notes.append(f"values are stored as text but look like {disc.inferred_type}; the default permissive validation accepts them, strict mode does not")
    elif disc.inferred_type == "mixed":
        notes.append("mixed value types: no type constraint proposed")
    if disc.n_rows and disc.n_missing == 0 and disc.n_empty == 0 and disc.inferred_type != "empty":
        inferred["nullable"] = False
        notes.append(f"no missing values in {disc.n_rows} observed row(s); future missing values may still be legitimate")
    elif disc.n_missing:
        notes.append(f"{disc.null_pct:.1%} missing in the observed data; left nullable")
    present = disc.n_present
    if values is not None and present >= 20 and disc.inferred_type in {"string", "integer"}:
        keyed = [v for v in values if not is_missing(v) and not is_empty(v)]
        if len(set(map(repr, keyed))) == len(keyed):
            inferred["unique"] = True
            notes.append("all observed values are distinct; this does not prove future values must be unique")
    if include_candidates and disc.inferred_type in {"string", "mixed"} and disc.patterns:
        top = disc.patterns[0]
        if top.coverage >= 0.9:
            inferred["pattern"] = top.regex
            notes.append(f"pattern covers {top.coverage:.1%} of observed values ({top.support}/{top.total}); other observed formats exist" if top.coverage < 1 else f"pattern covers all {top.total} observed values")
        else:
            running, chosen = 0.0, []
            for p in disc.patterns[:3]:
                running += p.coverage
                chosen.append(p.regex)
                if running >= 0.97:
                    break
            if running >= 0.97 and len(chosen) > 1:
                inferred["patterns"] = chosen
                notes.append(f"{len(chosen)} formats together cover {running:.1%} of observed values")
            else:
                notes.append("no dominant format: no pattern proposed")
        if disc.semantic_candidates and disc.semantic_candidates[0]["coverage"] >= 0.95:
            from veripattern.patterns import get_registry

            top_sem = disc.semantic_candidates[0]["pattern"]
            if get_registry().get(top_sem).specificity <= 4:  # generic shapes (slug, integer, ...) say little about meaning
                inferred["semantic_type"] = top_sem
    if disc.inferred_type in {"integer", "float"} or (disc.stored_as_text and disc.inferred_type in {"integer", "float"}):
        lo, hi = (disc.numeric or {}).get("min"), (disc.numeric or {}).get("max")
        if values is not None:
            lo, hi = _numeric_range(values)
        if lo is not None and hi is not None:
            if disc.inferred_type == "integer":
                lo, hi = int(lo), int(hi)
            inferred["min"], inferred["max"] = lo, hi
            notes.append("min/max are the observed extremes, not business limits; widen or remove them before approving")
    elif disc.inferred_type in {"date", "datetime"} and disc.numeric:
        inferred["min"], inferred["max"] = disc.numeric["min"], disc.numeric["max"]
        notes.append("min/max are the observed extremes, not business limits")
    if values is not None and disc.inferred_type in {"string", "mixed"}:
        keyed_text = [str(v) for v in values if not is_missing(v) and not is_empty(v)]
        if keyed_text:
            lengths = [len(t) for t in keyed_text]
            inferred["min_length"], inferred["max_length"] = min(lengths), max(lengths)
        if include_allowed and present >= 50 and 1 < disc.n_distinct <= 20:
            counts = Counter(keyed_text)
            if all(c >= min_count for c in counts.values()):
                inferred["allowed"] = sorted(counts)
                notes.append("allowed lists the observed categories; unseen categories would be rejected after approval")
    observed = {"rows": disc.n_rows, "missing": disc.n_missing, "distinct": disc.n_distinct, "notes": notes}
    return ColumnContract(disc.name, {}, inferred, observed=observed)


def contract_from_discovery(profile: DiscoveryProfile, *, dataset: str = "dataset", include_candidates: bool = True) -> Contract:
    cols = {name: column_contract(d, None, include_candidates=include_candidates) for name, d in profile.columns.items()}
    return Contract(dataset, 1, cols, metadata={"inferred_by": "veripattern discovery", "status": "inferred observations; none are enforced until approved"})


def infer(data: Any, *, dataset: str | None = None, columns: Iterable[str] | None = None, level: str = "balanced", include_allowed: bool = True, min_count: int = 5) -> Contract:
    """Propose a contract from ``data``. The result enforces nothing until you ``approve`` constraints.

    Observed minimum/maximum, uniqueness, allowed values and formats are proposals: an observed maximum age of 67 does not
    make 68 invalid, and unique sample identifiers do not prove future identifiers must be unique.
    """
    cfg = DiscoveryConfig(level=level, sample=None, alternatives=False)
    prof = discover(data, columns=columns, config=cfg)
    from veripattern.inference.discovery import _to_table
    from veripattern.quality.table import load_table

    table: Table = load_table(data) if isinstance(data, (str, os.PathLike)) else _to_table(data)
    cols = {n: column_contract(d, table.column(n), include_allowed=include_allowed, min_count=min_count) for n, d in prof.columns.items()}
    name = dataset or (os.path.splitext(os.path.basename(os.fspath(data)))[0] if isinstance(data, (str, os.PathLike)) else "dataset")
    return Contract(name, 1, cols, metadata={"inferred_by": "veripattern", "status": "inferred observations; none are enforced until approved", "rows_observed": table.n_rows})
